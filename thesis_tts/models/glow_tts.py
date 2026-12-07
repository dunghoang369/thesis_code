"""Glow-TTS (Mục 2.8, 3.4, Hình 2.16): Text Encoder (Transformer 6 tầng) + Duration Predictor +
Monotonic Alignment Search + Flow-based Decoder (ActNorm, Invertible 1x1 conv, Affine coupling)."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from . import attentions, commons, modules, monotonic_align
from .vits import DurationPredictor


class TextEncoder(nn.Module):
    def __init__(self, n_vocab, out_channels, hidden_channels, filter_channels, filter_channels_dp, n_heads,
                 n_layers, kernel_size, p_dropout, mean_only=True):
        super().__init__()
        self.hidden_channels, self.mean_only = hidden_channels, mean_only
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)
        self.encoder = attentions.Encoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size,
                                          p_dropout)
        self.proj_m = nn.Conv1d(hidden_channels, out_channels, 1)
        if not mean_only:
            self.proj_s = nn.Conv1d(hidden_channels, out_channels, 1)
        self.proj_w = DurationPredictor(hidden_channels, filter_channels_dp, kernel_size, p_dropout)

    def forward(self, x, x_lengths):
        x = self.emb(x) * math.sqrt(self.hidden_channels)
        x = x.transpose(1, -1)
        x_mask = commons.sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x, x_mask)
        x_m = self.proj_m(x) * x_mask
        x_logs = torch.zeros_like(x_m) if self.mean_only else self.proj_s(x) * x_mask
        logw = self.proj_w(x, x_mask)
        return x_m, x_logs, logw, x_mask


class ActNorm(nn.Module):
    def __init__(self, channels, ddi=True):
        super().__init__()
        self.logs = nn.Parameter(torch.zeros(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))
        self.register_buffer("initialized", torch.tensor(not ddi))

    def forward(self, x, x_mask, reverse=False):
        x_len = torch.sum(x_mask, [1, 2])
        if not bool(self.initialized):
            self._ddi(x, x_mask)
        if not reverse:
            z = (self.bias + torch.exp(self.logs) * x) * x_mask
            return z, torch.sum(self.logs) * x_len
        return (x - self.bias) * torch.exp(-self.logs) * x_mask, None

    @torch.no_grad()
    def _ddi(self, x, x_mask):
        denom = torch.sum(x_mask, [0, 2])
        m = torch.sum(x * x_mask, [0, 2]) / denom
        v = torch.sum(x * x * x_mask, [0, 2]) / denom - m ** 2
        logs = 0.5 * torch.log(torch.clamp_min(v, 1e-6))
        self.bias.data.copy_((-m * torch.exp(-logs)).view_as(self.bias))
        self.logs.data.copy_((-logs).view_as(self.logs))
        self.initialized.fill_(True)


class InvConvNear(nn.Module):
    def __init__(self, channels, n_split=4):
        super().__init__()
        assert n_split % 2 == 0
        self.channels, self.n_split = channels, n_split
        w_init = torch.linalg.qr(torch.randn(n_split, n_split))[0]
        if torch.det(w_init) < 0:
            w_init[:, 0] = -w_init[:, 0]
        self.weight = nn.Parameter(w_init)

    def forward(self, x, x_mask, reverse=False):
        b, c, t = x.size()
        ns = self.n_split
        x_len = torch.sum(x_mask, [1, 2])
        x = x.view(b, 2, c // ns, ns // 2, t).permute(0, 1, 3, 2, 4).contiguous().view(b, ns, c // ns, t)
        # logdet/inverse tính trên CPU (MPS chưa hỗ trợ đầy đủ các op này)
        w_cpu = self.weight.cpu()
        if reverse:
            weight = torch.inverse(w_cpu.float()).to(self.weight)
            logdet = None
        else:
            weight = self.weight
            logdet = torch.logdet(w_cpu).to(x.device) * (c / ns) * x_len
        z = F.conv2d(x, weight.view(ns, ns, 1, 1))
        z = z.view(b, 2, ns // 2, c // ns, t).permute(0, 1, 3, 2, 4).contiguous().view(b, c, t) * x_mask
        return z, logdet


class CouplingBlock(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=0,
                 sigmoid_scale=False):
        super().__init__()
        self.sigmoid_scale = sigmoid_scale
        self.start = weight_norm(nn.Conv1d(in_channels // 2, hidden_channels, 1))
        self.end = nn.Conv1d(hidden_channels, in_channels, 1)
        self.end.weight.data.zero_()
        self.end.bias.data.zero_()
        self.wn = modules.WN(hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=p_dropout)

    def forward(self, x, x_mask, reverse=False):
        half = x.size(1) // 2
        x_0, x_1 = x[:, :half], x[:, half:]
        out = self.end(self.wn(self.start(x_0) * x_mask, x_mask))
        m, logs = out[:, :half], out[:, half:]
        if self.sigmoid_scale:
            logs = torch.log(1e-6 + torch.sigmoid(logs + 2))
        if reverse:
            z_1 = (x_1 - m) * torch.exp(-logs) * x_mask
            logdet = None
        else:
            z_1 = (m + torch.exp(logs) * x_1) * x_mask
            logdet = torch.sum(logs * x_mask, [1, 2])
        return torch.cat([x_0, z_1], 1), logdet


def squeeze(x, x_mask, n_sqz=2):
    b, c, t = x.size()
    t = (t // n_sqz) * n_sqz
    x = x[:, :, :t]
    x_sqz = x.view(b, c, t // n_sqz, n_sqz).permute(0, 3, 1, 2).contiguous().view(b, c * n_sqz, t // n_sqz)
    x_mask = x_mask[:, :, n_sqz - 1::n_sqz]
    return x_sqz * x_mask, x_mask


def unsqueeze(x, x_mask, n_sqz=2):
    b, c, t = x.size()
    x_unsqz = x.view(b, n_sqz, c // n_sqz, t).permute(0, 2, 3, 1).contiguous().view(b, c // n_sqz, t * n_sqz)
    x_mask = x_mask.unsqueeze(-1).repeat(1, 1, 1, n_sqz).view(b, 1, t * n_sqz)
    return x_unsqz * x_mask, x_mask


class FlowSpecDecoder(nn.Module):
    """Flow-based Decoder: ánh xạ mel <-> N(0, I) qua chuỗi biến đổi khả nghịch (2.21)."""

    def __init__(self, in_channels, hidden_channels, kernel_size, dilation_rate, n_blocks, n_layers,
                 p_dropout=0.0, n_split=4, n_sqz=2, sigmoid_scale=False):
        super().__init__()
        self.n_sqz = n_sqz
        self.flows = nn.ModuleList()
        for _ in range(n_blocks):
            self.flows.append(ActNorm(in_channels * n_sqz))
            self.flows.append(InvConvNear(in_channels * n_sqz, n_split=n_split))
            self.flows.append(CouplingBlock(in_channels * n_sqz, hidden_channels, kernel_size, dilation_rate,
                                            n_layers, p_dropout, sigmoid_scale))

    def forward(self, x, x_mask, reverse=False):
        flows = self.flows if not reverse else reversed(self.flows)
        logdet_tot = 0
        if self.n_sqz > 1:
            x, x_mask = squeeze(x, x_mask, self.n_sqz)
        for f in flows:
            x, logdet = f(x, x_mask, reverse=reverse)
            if not reverse:
                logdet_tot = logdet_tot + logdet
        if self.n_sqz > 1:
            x, x_mask = unsqueeze(x, x_mask, self.n_sqz)
        return x, logdet_tot


class GlowTTS(nn.Module):
    def __init__(self, n_vocab, n_mels, m):
        super().__init__()
        self.n_sqz = m.n_sqz
        self.noise_scale = m.noise_scale
        self.encoder = TextEncoder(n_vocab, n_mels, m.hidden_channels, m.filter_channels, m.filter_channels_dp,
                                   m.n_heads, m.n_layers_enc, m.kernel_size, m.p_dropout, m.mean_only)
        self.decoder = FlowSpecDecoder(n_mels, m.hidden_channels_dec, m.kernel_size_dec, m.dilation_rate,
                                       m.n_blocks_dec, m.n_block_layers, m.p_dropout_dec, m.n_split, m.n_sqz,
                                       m.sigmoid_scale)

    def _trim(self, y, y_lengths):
        t = (y.size(2) // self.n_sqz) * self.n_sqz
        return y[:, :, :t], (y_lengths // self.n_sqz) * self.n_sqz

    def forward(self, x, x_lengths, y, y_lengths):
        """Trả về (loss_mle, loss_dur, attn)."""
        x_m, x_logs, logw, x_mask = self.encoder(x, x_lengths)
        y, y_lengths = self._trim(y, y_lengths)
        z_mask = commons.sequence_mask(y_lengths, y.size(2)).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(2) * z_mask.unsqueeze(-1)  # [b,1,t_y,t_x]
        z, logdet = self.decoder(y, z_mask, reverse=False)
        with torch.no_grad():
            x_s_sq_r = torch.exp(-2 * x_logs)
            logp1 = torch.sum(-0.5 * math.log(2 * math.pi) - x_logs, [1], keepdim=True)  # [b,1,t_x]
            logp2 = torch.matmul(-0.5 * (z ** 2).transpose(1, 2), x_s_sq_r)           # [b,t_y,t_x]
            logp3 = torch.matmul(z.transpose(1, 2), x_m * x_s_sq_r)
            logp4 = torch.sum(-0.5 * (x_m ** 2) * x_s_sq_r, [1], keepdim=True)
            logp = logp1 + logp2 + logp3 + logp4
            attn = monotonic_align.maximum_path(logp, attn_mask.squeeze(1)).unsqueeze(1).detach()
        z_m = torch.matmul(attn.squeeze(1), x_m.transpose(1, 2)).transpose(1, 2)
        z_logs = torch.matmul(attn.squeeze(1), x_logs.transpose(1, 2)).transpose(1, 2)
        logw_ = torch.log(1e-8 + torch.sum(attn, 2)) * x_mask  # [b,1,t_x]
        # (2.21), (2.25) — Maximum Likelihood
        l_mle = torch.sum(z_logs) + 0.5 * torch.sum(torch.exp(-2 * z_logs) * (z - z_m) ** 2) - torch.sum(logdet)
        l_mle = l_mle / torch.sum(torch.ones_like(z) * z_mask) + 0.5 * math.log(2 * math.pi)
        l_dur = torch.sum((logw - logw_) ** 2) / torch.sum(x_lengths)
        return l_mle, l_dur, attn

    @torch.no_grad()
    def infer(self, x, x_lengths, noise_scale=None, length_scale=1.0):
        noise_scale = self.noise_scale if noise_scale is None else noise_scale
        x_m, x_logs, logw, x_mask = self.encoder(x, x_lengths)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), self.n_sqz).long()
        y_lengths = (y_lengths // self.n_sqz) * self.n_sqz
        z_mask = commons.sequence_mask(y_lengths, None).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(2) * z_mask.unsqueeze(-1)
        attn = commons.generate_path(w_ceil, attn_mask)
        z_m = torch.matmul(attn.squeeze(1), x_m.transpose(1, 2)).transpose(1, 2)
        z_logs = torch.matmul(attn.squeeze(1), x_logs.transpose(1, 2)).transpose(1, 2)
        z = (z_m + torch.exp(z_logs) * torch.randn_like(z_m) * noise_scale) * z_mask
        y, _ = self.decoder(z, z_mask, reverse=True)
        return y, y_lengths
