"""Bộ chuyển đổi âm sắc và tái tạo sóng âm (vocoder) cho Tacotron 2 pretrained."""

from __future__ import annotations

import json
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

from ..models.vits import PosteriorEncoder, ResidualCouplingBlock


class _ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=d,
                        padding=(kernel_size * d - d) // 2,
                    )
                )
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=1,
                        padding=(kernel_size - 1) // 2,
                    )
                )
                for _ in dilation
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for c in self.convs1:
            remove_weight_norm(c)
        for c in self.convs2:
            remove_weight_norm(c)


class _Generator(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int = 256,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(_ResBlock1(ch, k, tuple(d)))
        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1) if gin_channels else None

    def forward(self, x: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        x = self.conv_pre(x)
        if g is not None and self.cond is not None:
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, 0.1)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                xs = rb if xs is None else xs + rb
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for up in self.ups:
            remove_weight_norm(up)
        for rb in self.resblocks:
            rb.remove_weight_norm()


class _ReferenceEncoder(nn.Module):
    def __init__(self, spec_channels: int = 513, gin_channels: int = 256):
        super().__init__()
        self.spec_channels = spec_channels
        filters = [1, 32, 32, 64, 64, 128, 128]
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(filters[i], filters[i + 1], kernel_size=3, stride=2, padding=1))
                for i in range(len(filters) - 1)
            ]
        )
        out_channels = spec_channels
        for _ in range(len(filters) - 1):
            out_channels = (out_channels + 1) // 2
        self.gru = nn.GRU(
            input_size=filters[-1] * out_channels,
            hidden_size=128,
            batch_first=True,
        )
        self.proj = nn.Linear(128, gin_channels)
        self.layernorm = nn.LayerNorm(spec_channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: [B, T, spec_channels]
        out = self.layernorm(inputs)
        out = out.unsqueeze(1)  # [B, 1, T, C]
        for conv in self.convs:
            out = F.relu(conv(out))
        out = out.transpose(1, 2)  # [B, T', C', F']
        b, t = out.size(0), out.size(1)
        out = out.contiguous().view(b, t, -1)
        self.gru.flatten_parameters()
        _, hidden = self.gru(out)
        return self.proj(hidden.squeeze(0))


class VocoderConverter(nn.Module):
    """Mô hình vocoder chuyển đổi âm sắc nạp từ converter/config.json + checkpoint.pth."""

    def __init__(self, config_path: str, checkpoint_path: str, device: str | torch.device = "cpu"):
        super().__init__()
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        self.cfg = cfg
        data_cfg = cfg["data"]
        model_cfg = cfg["model"]
        self.sample_rate = int(data_cfg["sampling_rate"])
        self.filter_length = int(data_cfg["filter_length"])
        self.hop_length = int(data_cfg["hop_length"])
        self.win_length = int(data_cfg["win_length"])
        spec_channels = self.filter_length // 2 + 1
        inter_channels = int(model_cfg["inter_channels"])
        hidden_channels = int(model_cfg["hidden_channels"])
        gin_channels = int(model_cfg["gin_channels"])
        self.zero_g = bool(model_cfg.get("zero_g", True))

        self.enc_q = PosteriorEncoder(
            spec_channels,
            inter_channels,
            hidden_channels,
            5,
            1,
            16,
            gin_channels=gin_channels,
        )
        self.flow = ResidualCouplingBlock(
            inter_channels,
            hidden_channels,
            5,
            1,
            4,
            gin_channels=gin_channels,
        )
        self.dec = _Generator(
            inter_channels,
            model_cfg["resblock_kernel_sizes"],
            model_cfg["resblock_dilation_sizes"],
            model_cfg["upsample_rates"],
            model_cfg["upsample_initial_channel"],
            model_cfg["upsample_kernel_sizes"],
            gin_channels=gin_channels,
        )
        self.ref_enc = _ReferenceEncoder(spec_channels=spec_channels, gin_channels=gin_channels)

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        sd = ckpt.get("model", ckpt)
        self.load_state_dict(sd, strict=True)
        self.dec.remove_weight_norm()
        self.to(device).eval()
        self._hann_window: dict[torch.device, torch.Tensor] = {}

    def _spectrogram(self, y: torch.Tensor) -> torch.Tensor:
        # y: [B, T]
        if y.device not in self._hann_window:
            self._hann_window[y.device] = torch.hann_window(self.win_length, device=y.device)
        pad = (self.filter_length - self.hop_length) // 2
        y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec = torch.stft(
            y_pad,
            n_fft=self.filter_length,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self._hann_window[y.device],
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)

    @torch.no_grad()
    def extract_se(self, wav: torch.Tensor) -> torch.Tensor:
        """Trích xuất speaker embedding [1, 256, 1] từ waveform [1, T] ở sample_rate của converter."""
        spec = self._spectrogram(wav)  # [B, 513, T]
        se = self.ref_enc(spec.transpose(1, 2))  # [B, 256]
        return se.unsqueeze(-1)

    @torch.no_grad()
    def convert(
        self,
        src_wav: torch.Tensor,
        src_se: torch.Tensor,
        tgt_se: torch.Tensor,
        tau: float = 0.3,
    ) -> torch.Tensor:
        """Chuyển đổi âm sắc từ `src_wav` ([1, T]) sang `tgt_se`."""
        y = self._spectrogram(src_wav)
        y_len = torch.LongTensor([y.size(-1)]).to(y.device)
        g_src = torch.zeros_like(src_se) if self.zero_g else src_se
        z, _, _, y_mask = self.enc_q(y, y_len, g=g_src)
        z_p = self.flow(z, y_mask, g=src_se)
        z_hat = self.flow(z_p, y_mask, g=tgt_se, reverse=True)
        g_tgt = torch.zeros_like(tgt_se) if self.zero_g else tgt_se
        o_hat = self.dec((z_hat * tau + z * (1.0 - tau)) * y_mask, g=g_tgt)
        return o_hat[0, 0]
