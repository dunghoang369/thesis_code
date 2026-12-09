"""Nạp và suy luận các mô hình baseline (Glow-TTS / Tacotron2) từ HuggingFace Hub."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
import torch
import torchaudio
import transformers
from transformers import AutoModelForTextToSpectrogram, AutoModelForTextToWaveform, AutoTokenizer
import yaml

from .vocoder_converter import VocoderConverter

DEFAULT_EMOTIONS = ("neutral", "happy", "sad", "angry", "surprise")


def _chunk_text(text: str, max_chars: int = 160) -> list[str]:
    chunks: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[;:,.!?])\s+", text.strip()):
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks or [text.strip()]


def _load_audio_mono(path: str, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav


def _resample_np(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or wav.size == 0:
        return wav.astype(np.float32)
    t = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)
    return torchaudio.functional.resample(t, src_sr, dst_sr).squeeze(0).numpy().astype(np.float32)


def _normalize_emotion(emotion: str | None, default: str = "neutral") -> str:
    if not emotion:
        return default
    key = emotion.strip().lower()
    return key if key in DEFAULT_EMOTIONS else default


def _load_vocoder_from_dir(vocoder_dir: str, device: torch.device):
    with open(os.path.join(vocoder_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    archs = cfg.get("architectures") or []
    if not archs or not hasattr(transformers, archs[0]):
        raise ValueError(f"Không nhận diện được kiến trúc vocoder trong {vocoder_dir}/config.json")
    return getattr(transformers, archs[0]).from_pretrained(vocoder_dir).to(device).eval()


class PretrainedGlowTts:
    """Bộ tổng hợp Glow-TTS + HiFi-GAN tải trọng số và mẫu cảm xúc từ HuggingFace Hub."""

    def __init__(
        self,
        repo_id: str = "dunghoang300699/Glow-TTS",
        device: str | torch.device = "cpu",
        cache_dir: str | None = None,
        output_sample_rate: int | None = None,
        **_ignored: Any,
    ):
        self.repo_id = repo_id
        self.device = torch.device(device)
        self.cache_dir = cache_dir
        self.local_dir = snapshot_download(repo_id=repo_id, cache_dir=cache_dir)
        with open(os.path.join(self.local_dir, "config.yaml"), encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f) or {}

        self.native_sample_rate = int(self.cfg.get("sample_rate", 16000))
        self.sample_rate = int(output_sample_rate or self.native_sample_rate)
        self.default_emotion = str(self.cfg.get("default_emotion", "neutral"))

        acoustic_dir = os.path.join(self.local_dir, self.cfg.get("acoustic_subdir", "acoustic"))
        vocoder_dir = os.path.join(self.local_dir, self.cfg.get("vocoder_subdir", "vocoder"))
        self.tokenizer = AutoTokenizer.from_pretrained(acoustic_dir)
        self.model = AutoModelForTextToSpectrogram.from_pretrained(acoustic_dir).to(self.device).eval()
        self.vocoder = _load_vocoder_from_dir(vocoder_dir, self.device)

        emb_path = os.path.join(self.local_dir, "emotions", "xvectors.pt")
        if not os.path.exists(emb_path):
            raise FileNotFoundError(f"Thiếu file embedding cảm xúc trong {self.repo_id}")
        self.speaker_embeddings: dict[str, torch.Tensor] = torch.load(
            emb_path, map_location="cpu", weights_only=True
        )

    def _get_speaker_embedding(self, emotion: str | None) -> torch.Tensor:
        key = _normalize_emotion(emotion, self.default_emotion)
        if key not in self.speaker_embeddings:
            raise KeyError(
                f"Không có embedding cảm xúc '{key}' trong {self.repo_id}. Có: {sorted(self.speaker_embeddings)}"
            )
        return self.speaker_embeddings[key].unsqueeze(0).to(self.device)

    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        emotion: str | None = None,
        *,
        seed: int | None = None,
        **_ignored: Any,
    ) -> np.ndarray:
        if seed is not None:
            torch.manual_seed(int(seed))
        spk_emb = self._get_speaker_embedding(emotion)
        waves: list[np.ndarray] = []
        for chunk in _chunk_text(text):
            inputs = self.tokenizer(text=chunk, return_tensors="pt")
            input_ids = inputs["input_ids"].to(self.device)
            speech = self.model.generate_speech(input_ids, spk_emb, vocoder=self.vocoder)
            waves.append(speech.detach().float().cpu().numpy())
        wav = np.concatenate(waves) if len(waves) > 1 else waves[0]
        return _resample_np(wav, self.native_sample_rate, self.sample_rate)

    def __call__(self, text: str, emotion: str | None = None, **kwargs: Any) -> np.ndarray:
        return self.synthesize(text, emotion=emotion, **kwargs)


class PretrainedTacotron2:
    """Bộ tổng hợp Tacotron 2 + HiFi-GAN tải trọng số và mẫu cảm xúc từ HuggingFace Hub."""

    def __init__(
        self,
        repo_id: str = "dunghoang300699/Tacotron2",
        device: str | torch.device = "cpu",
        cache_dir: str | None = None,
        output_sample_rate: int | None = None,
        **_ignored: Any,
    ):
        self.repo_id = repo_id
        self.device = torch.device(device)
        self.cache_dir = cache_dir
        self.local_dir = snapshot_download(repo_id=repo_id, cache_dir=cache_dir)
        with open(os.path.join(self.local_dir, "config.yaml"), encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f) or {}

        self.base_sample_rate = int(self.cfg.get("base_sample_rate", 16000))
        self.native_sample_rate = int(self.cfg.get("sample_rate", 22050))
        self.sample_rate = int(output_sample_rate or self.native_sample_rate)
        self.default_emotion = str(self.cfg.get("default_emotion", "neutral"))
        self.default_tau = float(self.cfg.get("tau", 0.3))

        base_dir = os.path.join(self.local_dir, self.cfg.get("base_tts_subdir", "base_tts"))
        conv_dir = os.path.join(self.local_dir, self.cfg.get("converter_subdir", "converter"))
        self.tokenizer = AutoTokenizer.from_pretrained(base_dir)
        self.base_model = AutoModelForTextToWaveform.from_pretrained(base_dir).to(self.device).eval()
        self.converter = VocoderConverter(
            os.path.join(conv_dir, "config.json"),
            os.path.join(conv_dir, "checkpoint.pth"),
            device=self.device,
        )
        self._se_cache: dict[str, torch.Tensor] = {}

    def _get_target_se(self, emotion: str | None) -> torch.Tensor:
        key = _normalize_emotion(emotion, self.default_emotion)
        if key not in self._se_cache:
            emo_wav = os.path.join(self.local_dir, "emotions", f"{key}.wav")
            wav = _load_audio_mono(emo_wav, self.converter.sample_rate).to(self.device)
            self._se_cache[key] = self.converter.extract_se(wav)
        return self._se_cache[key]

    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        emotion: str | None = None,
        *,
        length_scale: float = 1.0,
        tau: float | None = None,
        seed: int | None = None,
        **_ignored: Any,
    ) -> np.ndarray:
        if seed is not None:
            torch.manual_seed(int(seed))
        tgt_se = self._get_target_se(emotion)
        tau_val = self.default_tau if tau is None else float(tau)
        speaking_rate = 1.0 / max(float(length_scale), 0.1)

        waves: list[np.ndarray] = []
        for chunk in _chunk_text(text):
            inputs = self.tokenizer(chunk, return_tensors="pt").to(self.device)
            self.base_model.speaking_rate = speaking_rate
            out = self.base_model(**inputs).waveform[0]
            if self.base_sample_rate != self.converter.sample_rate:
                src_wav = torchaudio.functional.resample(
                    out.unsqueeze(0), self.base_sample_rate, self.converter.sample_rate
                )
            else:
                src_wav = out.unsqueeze(0)
            src_se = self.converter.extract_se(src_wav)
            converted = self.converter.convert(src_wav, src_se, tgt_se, tau=tau_val)
            waves.append(converted.detach().float().cpu().numpy())

        wav = np.concatenate(waves) if len(waves) > 1 else waves[0]
        return _resample_np(wav, self.native_sample_rate, self.sample_rate)

    def __call__(self, text: str, emotion: str | None = None, **kwargs: Any) -> np.ndarray:
        return self.synthesize(text, emotion=emotion, **kwargs)


def load_pretrained_from_hf(
    repo_id: str,
    variant: str = "300k",
    device: str | torch.device = "cpu",
    cache_dir: str | None = None,
    output_sample_rate: int | None = None,
):
    """Tự động nhận diện loại mô hình từ `config.yaml` trên HuggingFace Hub."""
    cfg: dict[str, Any] = {}
    try:
        cfg_path = hf_hub_download(repo_id=repo_id, filename="config.yaml", cache_dir=cache_dir)
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    model_type = str(cfg.get("model_type", "")).lower()

    if model_type == "glowtts":
        return PretrainedGlowTts(
            repo_id=repo_id,
            device=device,
            cache_dir=cache_dir,
            output_sample_rate=output_sample_rate,
        )
    if model_type == "tacotron2":
        return PretrainedTacotron2(
            repo_id=repo_id,
            device=device,
            cache_dir=cache_dir,
            output_sample_rate=output_sample_rate,
        )

    from .hub_vits import PretrainedEmotionVits

    return PretrainedEmotionVits(
        repo_id=repo_id,
        variant=variant,
        device=device,
        cache_dir=cache_dir,
        output_sample_rate=output_sample_rate,
    )
