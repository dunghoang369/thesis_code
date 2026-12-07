"""Nạp checkpoint và tổng hợp giọng nói cho mọi hệ thống: VITS, VITS + cảm xúc,
Tacotron 2 + HiFi-GAN, Glow-TTS + HiFi-GAN."""
from __future__ import annotations

import os

import numpy as np
import torch

from .config import _to_cfg
from .text.g2p import SYMBOLS, phonemes_to_ids, text_to_phonemes
from .text.normalize import normalize_text
from .utils import get_device, load_checkpoint


def _load(ckpt_path: str):
    st = load_checkpoint(ckpt_path)
    return st, _to_cfg(st["config"])


class Synthesizer:
    """Một hệ thống TTS. acoustic_ckpt: VITS/Glow-TTS/Tacotron 2; vocoder_ckpt: HiFi-GAN (cho 2 giai đoạn)."""

    def __init__(self, acoustic_ckpt: str, vocoder_ckpt: str | None = None, device: str = "auto"):
        self.device = get_device(device)
        st, cfg = _load(acoustic_ckpt)
        self.cfg = cfg
        self.kind = cfg.model.name
        self.add_blank = bool(cfg.text.get("add_blank", False))
        n_vocab = len(SYMBOLS)
        if self.kind == "vits":
            from .models.vits import build_vits
            net_g, _, _ = build_vits(cfg, n_vocab)
            net_g.load_state_dict(st["net_g"])
            self.model = net_g
            self.use_emotion = bool(cfg.model.emotion.enabled)
        elif self.kind == "glowtts":
            from .models.glow_tts import GlowTTS
            self.model = GlowTTS(n_vocab, cfg.audio.n_mels, cfg.model)
            self.model.load_state_dict(st["model"])
            self.use_emotion = False
        elif self.kind == "tacotron2":
            from .models.tacotron2 import Tacotron2
            self.model = Tacotron2(n_vocab, cfg.audio.n_mels, cfg.model)
            self.model.load_state_dict(st["model"])
            self.use_emotion = False
        else:
            raise ValueError(f"Checkpoint không phải mô hình âm học: {self.kind}")
        self.model.to(self.device).eval()
        self.vocoder = None
        if self.kind in ("glowtts", "tacotron2"):
            if not vocoder_ckpt:
                raise ValueError(f"{self.kind} cần --vocoder_ckpt (HiFi-GAN)")
            from .models.hifigan import HiFiGAN
            vst, vcfg = _load(vocoder_ckpt)
            self.vocoder = HiFiGAN(vcfg.audio.n_mels, vcfg.model)
            self.vocoder.load_state_dict(vst["generator"])
            self.vocoder.to(self.device).eval()

    def text_ids(self, text: str, already_normalized_phonemes: str | None = None) -> torch.Tensor:
        phones = already_normalized_phonemes.split(" ") if already_normalized_phonemes else \
            text_to_phonemes(normalize_text(text))
        return torch.LongTensor(phonemes_to_ids(phones, add_blank=self.add_blank)).unsqueeze(0)

    @torch.no_grad()
    def __call__(self, text: str = "", phonemes: str | None = None, emotion: np.ndarray | None = None,
                 noise_scale: float = 0.667, noise_scale_w: float = 0.8, length_scale: float = 1.0) -> np.ndarray:
        x = self.text_ids(text, phonemes).to(self.device)
        x_len = torch.LongTensor([x.size(1)]).to(self.device)
        if self.kind == "vits":
            emo = None
            if self.use_emotion:
                if emotion is None:
                    raise ValueError("VITS cảm xúc cần vector cảm xúc (reference hoặc centroid)")
                emo = torch.from_numpy(np.asarray(emotion, dtype=np.float32)).unsqueeze(0).to(self.device)
            y, _, _ = self.model.infer(x, x_len, emotion=emo, noise_scale=noise_scale,
                                       noise_scale_w=noise_scale_w, length_scale=length_scale)
            return y[0, 0].float().cpu().numpy()
        if self.kind == "glowtts":
            mel, _ = self.model.infer(x, x_len, noise_scale=noise_scale, length_scale=length_scale)
        else:
            mel, _ = self.model.infer(x, x_len)
        return self.vocoder(mel)[0, 0].float().cpu().numpy()


def load_emotion_vectors(processed_dir: str):
    """Trả về (hàm lấy embedding reference theo id, dict centroid theo nhãn cảm xúc)."""
    emo_dir = os.path.join(processed_dir, "emotion")
    cpath = os.path.join(processed_dir, "emotion_centroids.npz")
    centroids = dict(np.load(cpath)) if os.path.exists(cpath) else {}

    def reference(utt_id: str) -> np.ndarray:
        return np.load(os.path.join(emo_dir, f"{utt_id}.npy"))

    return reference, centroids
