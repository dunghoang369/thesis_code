"""Biểu diễn cảm xúc và tầng hợp nhất (Mục 3.6-3.7, Hình 3.7-3.8).

- `Wav2Vec2EmotionEncoder`: trích xuất vector embedding âm thanh 1024 chiều bằng
  Wav2Vec2-Large-Robust đã tinh chỉnh trên MSP-Podcast (v1.7). Mô hình được đóng băng, chỉ
  dùng để trích xuất đặc trưng.
- `EmotionProjection`: tầng giảm chiều 1024 -> 192 ("Chiếu Cảm Xúc").
- `EmotionFusion`: tầng hợp nhất chuyên biệt (Fusion Module): chuẩn hóa hai embedding về
  cùng chiều d, nối (2d), MLP 2 lớp Linear+ReLU, Output Layer -> vector hợp nhất d chiều.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Wav2Vec2EmotionEncoder(nn.Module):
    def __init__(self, pretrained: str, pooling: str = "mean", tiny_random: bool = False, dim: int = 1024):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

        if tiny_random:
            # Mô hình nhỏ khởi tạo ngẫu nhiên, không tải trọng số (dùng cho scripts/run_demo.sh).
            conf = Wav2Vec2Config(hidden_size=dim, num_hidden_layers=1, num_attention_heads=4,
                                  intermediate_size=256, conv_dim=(64,) * 7, num_feat_extract_layers=7,
                                  do_stable_layer_norm=True, feat_extract_norm="layer")
            self.model = Wav2Vec2Model(conf)
            self.processor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, do_normalize=True,
                                                      return_attention_mask=True)
        else:
            self.processor = Wav2Vec2FeatureExtractor.from_pretrained(pretrained)
            self.model = Wav2Vec2Model.from_pretrained(pretrained)
        self.model.eval().requires_grad_(False)
        self.pooling = pooling

    @torch.no_grad()
    def forward(self, wav_16k: np.ndarray) -> torch.Tensor:
        dev = next(self.model.parameters()).device
        inp = self.processor(wav_16k, sampling_rate=16000, return_tensors="pt")
        x = inp["input_values"].to(dev)
        hidden = self.model(x).last_hidden_state  # (1, T, 1024)
        if self.pooling == "mean":
            return hidden.mean(dim=1).squeeze(0)
        if self.pooling == "max":
            return hidden.max(dim=1).values.squeeze(0)
        raise ValueError(self.pooling)


class EmotionProjection(nn.Module):
    """1024 -> 192."""

    def __init__(self, in_dim: int = 1024, out_dim: int = 192):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.proj(e)


class EmotionFusion(nn.Module):
    """Fusion Module (Hình 3.7).

    text: (B, d, T) — đầu ra Text Encoder của VITS (192 chiều mỗi token)
    emo:  (B, d)    — embedding cảm xúc đã chiếu về d chiều
    out:  (B, d, T) — "Synthesis Embedding" đưa vào projection (mu, sigma) và Stochastic Duration Predictor

    Embedding cảm xúc (một vector cho cả câu) được lặp theo chiều thời gian và hợp nhất với
    embedding của từng token văn bản.
    """

    def __init__(self, dim: int = 192, hidden: int = 384, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm_text = nn.LayerNorm(dim)
        self.norm_emo = nn.LayerNorm(dim)
        layers: list[nn.Module] = []
        in_dim = 2 * dim
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = hidden
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(in_dim, dim)

    def forward(self, text: torch.Tensor, emo: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        t = self.norm_text(text.transpose(1, 2))                        # (B, T, d)
        e = self.norm_emo(emo).unsqueeze(1).expand(-1, t.size(1), -1)   # (B, T, d)
        y = self.out(self.mlp(torch.cat([t, e], dim=-1))).transpose(1, 2)  # (B, d, T)
        if mask is not None:
            y = y * mask
        return y
