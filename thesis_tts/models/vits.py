"""VITS (Mục 2.10, 3.5) có tích hợp embedding cảm xúc (Mục 3.7, Hình 3.8).

Luồng xử lý khi `emotion.enabled = true`:
    phoneme -> Text Encoder -> h_text (192)  ┐
    wav -> Wav2Vec2 (1024) -> Emotion Projection (192) ┴-> Fusion MLP -> h_fused (192)
    h_fused -> projection (mu_θ, σ_θ) và Stochastic Duration Predictor
    e (192) -> điều kiện toàn cục của Flow-based Decoder (các coupling layer)
Posterior Encoder, Decoder HiFi-GAN và Discriminator giữ nguyên như VITS gốc.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import attentions, commons, modules, monotonic_align
from .emotion import EmotionFusion, EmotionProjection
from .hifigan import Generator, MultiPeriodDiscriminator


class StochasticDurationPredictor(nn.Module):
    """(2.39): log p(d|c) >= E_q[log p(d-u, ν|c) / q(u, ν|d, c)]."""

    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, n_flows=4, gin_channels=0):
        super().__init__()
        filter_channels = in_channels
        self.log_flow = modules.Log()
        self.flows = nn.ModuleList([modules.ElementwiseAffine(2)])
        for _ in range(n_flows):
            self.flows.append(modules.ConvFlow(2, filter_channels, kernel_size, n_layers=3))
            self.flows.append(modules.Flip())
        self.post_pre = nn.Conv1d(1, filter_channels, 1)
        self.post_proj = nn.Conv1d(filter_channels, filter_channels, 1)
        self.post_convs = modules.DDSConv(filter_channels, kernel_size, n_layers=3, p_dropout=p_dropout)
        self.post_flows = nn.ModuleList([modules.ElementwiseAffine(2)])
        for _ in range(4):
            self.post_flows.append(modules.ConvFlow(2, filter_channels, kernel_size, n_layers=3))
            self.post_flows.append(modules.Flip())
        self.pre = nn.Conv1d(in_channels, filter_channels, 1)
        self.proj = nn.Conv1d(filter_channels, filter_channels, 1)
        self.convs = modules.DDSConv(filter_channels, kernel_size, n_layers=3, p_dropout=p_dropout)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, filter_channels, 1)

    def forward(self, x, x_mask, w=None, g=None, reverse=False, noise_scale=1.0):
        x = torch.detach(x)
        x = self.pre(x)
        if g is not None:
            x = x + self.cond(torch.detach(g))
        x = self.convs(x, x_mask)
        x = self.proj(x) * x_mask

        if not reverse:
            flows = self.flows
            assert w is not None
            logdet_tot_q = 0
            h_w = self.post_proj(self.post_convs(self.post_pre(w), x_mask))
            e_q = torch.randn(w.size(0), 2, w.size(2), device=x.device, dtype=x.dtype) * x_mask
            z_q = e_q
            for flow in self.post_flows:
                z_q, logdet_q = flow(z_q, x_mask, g=(x + h_w))
                logdet_tot_q = logdet_tot_q + logdet_q
            z_u, z1 = torch.split(z_q, [1, 1], 1)
            u = torch.sigmoid(z_u) * x_mask
            z0 = (w - u) * x_mask
            logdet_tot_q = logdet_tot_q + torch.sum((F.logsigmoid(z_u) + F.logsigmoid(-z_u)) * x_mask, [1, 2])
            logq = torch.sum(-0.5 * (math.log(2 * math.pi) + (e_q ** 2)) * x_mask, [1, 2]) - logdet_tot_q

            logdet_tot = 0
            z0, logdet = self.log_flow(z0, x_mask)
            logdet_tot = logdet_tot + logdet
            z = torch.cat([z0, z1], 1)
            for flow in flows:
                z, logdet = flow(z, x_mask, g=x, reverse=reverse)
                logdet_tot = logdet_tot + logdet
            nll = torch.sum(0.5 * (math.log(2 * math.pi) + (z ** 2)) * x_mask, [1, 2]) - logdet_tot
            return nll + logq  # [b]

        flows = list(reversed(self.flows))
        flows = flows[:-2] + [flows[-1]]  # bỏ một flow không dùng
        z = torch.randn(x.size(0), 2, x.size(2), device=x.device, dtype=x.dtype) * noise_scale
        for flow in flows:
            z = flow(z, x_mask, g=x, reverse=reverse)
        z0, _ = torch.split(z, [1, 1], 1)
        return z0  # logw


class DurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, gin_channels=0):
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = modules.LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = modules.LayerNorm(filter_channels)
        self.proj = nn.Conv1d(filter_channels, 1, 1)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)

    def forward(self, x, x_mask, g=None):
        x = torch.detach(x)
        if g is not None:
            x = x + self.cond(torch.detach(g))
        x = self.drop(self.norm_1(torch.relu(self.conv_1(x * x_mask))))
        x = self.drop(self.norm_2(torch.relu(self.conv_2(x * x_mask))))
        return self.proj(x * x_mask) * x_mask


class TextEncoder(nn.Module):
    """Text Encoder + (tùy chọn) hợp nhất cảm xúc + projection ra (mu_θ, log σ_θ)."""

    def __init__(self, n_vocab, out_channels, hidden_channels, filter_channels, n_heads, n_layers,
                 kernel_size, p_dropout, emotion_cfg=None):
        super().__init__()
        self.hidden_channels, self.out_channels = hidden_channels, out_channels
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)
        self.encoder = attentions.Encoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size,
                                          p_dropout)
        self.use_emotion = bool(emotion_cfg and emotion_cfg.get("enabled", False))
        if self.use_emotion:
            self.emo_proj = EmotionProjection(emotion_cfg.input_dim, emotion_cfg.proj_dim)
            assert emotion_cfg.proj_dim == hidden_channels, "proj_dim phải bằng hidden_channels (192)"
            self.fusion = EmotionFusion(hidden_channels, emotion_cfg.fusion_hidden, emotion_cfg.fusion_layers,
                                        emotion_cfg.dropout)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, emotion=None):
        """Trả về (h, mu_θ, log σ_θ, mask, g); g là embedding cảm xúc (B, 192, 1) hoặc None."""
        x = self.emb(x) * math.sqrt(self.hidden_channels)  # [b, t, h]
        x = x.transpose(1, -1)
        x_mask = commons.sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        g = None
        if self.use_emotion:
            if emotion is None:
                raise ValueError("Mô hình cảm xúc cần vector embedding cảm xúc (B, 1024)")
            e = self.emo_proj(emotion)                 # (B, 192)
            x = self.fusion(x, e, x_mask)
            g = e.unsqueeze(-1)                        # (B, 192, 1): điều kiện cho Flow-based Decoder
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return x, m, logs, x_mask, g


class ResidualCouplingBlock(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, dilation_rate, n_layers, n_flows=4,
                 gin_channels=0):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(modules.ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate,
                                                            n_layers, gin_channels=gin_channels, mean_only=True))
            self.flows.append(modules.Flip())

    def forward(self, x, x_mask, g=None, reverse=False):
        if not reverse:
            for flow in self.flows:
                x, _ = flow(x, x_mask, g=g, reverse=reverse)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=reverse)
        return x


class PosteriorEncoder(nn.Module):
    """q_φ(z|x) = N(μ_φ(x), σ²_φ(x)) — (2.34)."""

    def __init__(self, in_channels, out_channels, hidden_channels, kernel_size, dilation_rate, n_layers,
                 gin_channels=0):
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = modules.WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, g=None):
        x_mask = commons.sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.enc(self.pre(x) * x_mask, x_mask, g=g)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask


class SynthesizerTrn(nn.Module):
    """Generator của VITS (dùng cho cả huấn luyện và suy luận)."""

    def __init__(self, n_vocab, spec_channels, segment_size, m):
        super().__init__()
        self.segment_size = segment_size
        self.use_sdp = m.use_sdp
        self.enc_p = TextEncoder(n_vocab, m.inter_channels, m.hidden_channels, m.filter_channels, m.n_heads,
                                 m.n_layers, m.kernel_size, m.p_dropout, emotion_cfg=m.get("emotion"))
        self.dec = Generator(m.inter_channels, m.resblock, m.resblock_kernel_sizes, m.resblock_dilation_sizes,
                             m.upsample_rates, m.upsample_initial_channel, m.upsample_kernel_sizes)
        self.enc_q = PosteriorEncoder(spec_channels, m.inter_channels, m.hidden_channels, 5, 1, 16)
        gin = m.hidden_channels if self.enc_p.use_emotion else 0
        self.flow = ResidualCouplingBlock(m.inter_channels, m.hidden_channels, 5, 1, 4, gin_channels=gin)
        if m.use_sdp:
            self.dp = StochasticDurationPredictor(m.hidden_channels, 192, 3, 0.5, 4)
        else:
            self.dp = DurationPredictor(m.hidden_channels, 256, 3, 0.5)

    def forward(self, x, x_lengths, y, y_lengths, emotion=None):
        x, m_p, logs_p, x_mask, g = self.enc_p(x, x_lengths, emotion)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths)
        z_p = self.flow(z, y_mask, g=g)

        with torch.no_grad():
            # Monotonic Alignment Search giữa f_θ(z) và (mu_θ, σ_θ)
            s_p_sq_r = torch.exp(-2 * logs_p)
            neg_cent1 = torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
            neg_cent2 = torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s_p_sq_r)
            neg_cent3 = torch.matmul(z_p.transpose(1, 2), (m_p * s_p_sq_r))
            neg_cent4 = torch.sum(-0.5 * (m_p ** 2) * s_p_sq_r, [1], keepdim=True)
            neg_cent = neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4
            attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
            attn = monotonic_align.maximum_path(neg_cent, attn_mask.squeeze(1)).unsqueeze(1).detach()

        w = attn.sum(2)
        if self.use_sdp:
            l_length = self.dp(x, x_mask, w) / torch.sum(x_mask)
        else:
            logw_ = torch.log(w + 1e-6) * x_mask
            logw = self.dp(x, x_mask)
            l_length = torch.sum((logw - logw_) ** 2, [1, 2]) / torch.sum(x_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        z_slice, ids_slice = commons.rand_slice_segments(z, y_lengths, self.segment_size)
        o = self.dec(z_slice)
        return o, l_length, attn, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)

    @torch.no_grad()
    def infer(self, x, x_lengths, emotion=None, noise_scale=0.667, length_scale=1.0, noise_scale_w=0.8,
              max_len=None):
        x, m_p, logs_p, x_mask, g = self.enc_p(x, x_lengths, emotion)
        if self.use_sdp:
            logw = self.dp(x, x_mask, reverse=True, noise_scale=noise_scale_w)
        else:
            logw = self.dp(x, x_mask)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = commons.sequence_mask(y_lengths, None).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
        attn = commons.generate_path(w_ceil, attn_mask)
        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)
        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        z = self.flow(z_p, y_mask, g=g, reverse=True)
        o = self.dec((z * y_mask)[:, :, :max_len])
        return o, attn, y_mask


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    """L_KL (2.36): z_p, logs_q: [b, h, t_t]; m_p, logs_p: [b, h, t_t]."""
    z_p, logs_q, m_p, logs_p = z_p.float(), logs_q.float(), m_p.float(), logs_p.float()
    z_mask = z_mask.float()
    kl = logs_p - logs_q - 0.5
    kl = kl + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    return torch.sum(kl * z_mask) / torch.sum(z_mask)


def build_vits(cfg, n_vocab: int):
    a, m = cfg.audio, cfg.model
    spec_channels = a.n_mels if m.posterior_input == "mel" else a.n_fft // 2 + 1
    seg = cfg.train.segment_frames * a.hop_length
    net_g = SynthesizerTrn(n_vocab, spec_channels, cfg.train.segment_frames, m)
    net_d = MultiPeriodDiscriminator(use_spectral_norm=m.use_spectral_norm)
    return net_g, net_d, seg
