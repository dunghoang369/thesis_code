"""Nạp và suy luận mô hình VITS Emotion pretrained từ HuggingFace Hub."""

from __future__ import annotations

import json
import os
import re
import tempfile
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
from pydub import AudioSegment, silence
from safetensors.torch import load_file as load_safetensors
import soundfile as sf
import torch
import torchaudio
from vocos import Vocos
from vocos.feature_extractors import EncodecFeatures
import yaml

from .acoustic import AcousticBackbone
from .flow import FlowDecoder
from .text_utils import get_tokenizer, seed_everything, tokenize_text


def _chunk_text(text: str, max_chars: int = 135) -> list[str]:
    chunks: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[;:,.!?])\s+|(?<=[；：，。！？])", text):
        suffix = " " if sentence and len(sentence[-1].encode("utf-8")) == 1 else ""
        if len(current.encode("utf-8")) + len(sentence.encode("utf-8")) <= max_chars:
            current += sentence + suffix
        else:
            if current:
                chunks.append(current.strip())
            current = sentence + suffix
    if current:
        chunks.append(current.strip())
    return chunks


def _trim_edges(audio: AudioSegment, silence_threshold: float = -42) -> AudioSegment:
    start_idx = silence.detect_leading_silence(audio, silence_threshold=silence_threshold)
    audio = audio[start_idx:]
    end_dur = audio.duration_seconds
    for ms in reversed(audio):
        if ms.dBFS > silence_threshold:
            break
        end_dur -= 0.001
    return audio[: int(end_dur * 1000)]


def _preprocess_ref(ref_audio_path: str, ref_text: str) -> tuple[torch.Tensor, int, str]:
    aseg = AudioSegment.from_file(ref_audio_path)
    segs = silence.split_on_silence(
        aseg, min_silence_len=1000, silence_thresh=-50, keep_silence=1000, seek_step=10
    )
    wave = AudioSegment.silent(duration=0)
    for seg in segs:
        if len(wave) > 6000 and len(wave + seg) > 12000:
            break
        wave += seg
    if len(wave) > 12000:
        segs = silence.split_on_silence(
            aseg, min_silence_len=100, silence_thresh=-40, keep_silence=1000, seek_step=10
        )
        wave = AudioSegment.silent(duration=0)
        for seg in segs:
            if len(wave) > 6000 and len(wave + seg) > 12000:
                break
            wave += seg
    aseg = wave[:12000] if len(wave) > 12000 else wave
    aseg = _trim_edges(aseg) + AudioSegment.silent(duration=50)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        aseg.export(tmp_path, format="wav")
        audio, sr = torchaudio.load(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    clean_ref = ref_text.strip()
    if not clean_ref.endswith(". ") and not clean_ref.endswith("。"):
        clean_ref += " " if clean_ref.endswith(".") else ". "
    return audio, sr, clean_ref


def _cross_fade(waves: list[np.ndarray], sample_rate: int, duration: float) -> np.ndarray:
    if not waves:
        return np.zeros(0, dtype=np.float32)
    if duration <= 0 or len(waves) == 1:
        return np.concatenate(waves) if len(waves) > 1 else waves[0]
    out = waves[0]
    for nxt in waves[1:]:
        n_overlap = min(int(duration * sample_rate), len(out), len(nxt))
        if n_overlap <= 0:
            out = np.concatenate([out, nxt])
            continue
        fade_out = np.linspace(1.0, 0.0, n_overlap)
        fade_in = np.linspace(0.0, 1.0, n_overlap)
        mid = out[-n_overlap:] * fade_out + nxt[:n_overlap] * fade_in
        out = np.concatenate([out[:-n_overlap], mid, nxt[n_overlap:]])
    return out


class PretrainedEmotionVits:
    """Bộ tổng hợp VITS Emotion tải checkpoint và mẫu cảm xúc từ HuggingFace Hub."""

    def __init__(
        self,
        repo_id: str = "dunghoang300699/VITS-emotion",
        variant: str = "300k",
        device: str | torch.device = "cpu",
        cache_dir: str | None = None,
        output_sample_rate: int | None = None,
    ):
        self.repo_id = repo_id
        self.variant = variant
        self.device = str(device)
        self.cache_dir = cache_dir
        self.output_sample_rate = output_sample_rate

        cfg_path = hf_hub_download(repo_id=repo_id, filename="config.yaml", cache_dir=cache_dir)
        with open(cfg_path, encoding="utf-8") as f:
            self.raw_cfg = yaml.safe_load(f)

        variants = self.raw_cfg["hub"]["variants"]
        if variant not in variants:
            raise ValueError(f"Không có biến thể '{variant}'. Hỗ trợ: {sorted(variants)}")

        ckpt_name = variants[variant]["ckpt_file"]
        vocab_name = variants[variant]["vocab_file"]
        ckpt_path = hf_hub_download(repo_id=repo_id, filename=ckpt_name, cache_dir=cache_dir)
        vocab_path = hf_hub_download(repo_id=repo_id, filename=vocab_name, cache_dir=cache_dir)

        mel_cfg = self.raw_cfg["model"]["mel_spec"]
        self.native_sample_rate = int(mel_cfg["target_sample_rate"])
        self.hop_length = int(mel_cfg["hop_length"])
        self.sample_rate = int(output_sample_rate or self.native_sample_rate)
        self.syn_defaults = self.raw_cfg.get("synthesis", {})

        vocab_map, vocab_size = get_tokenizer(vocab_path)
        backbone = AcousticBackbone(
            **self.raw_cfg["model"]["arch"],
            text_num_embeds=vocab_size,
            mel_dim=int(mel_cfg["n_mel_channels"]),
        )
        self.model = FlowDecoder(
            transformer=backbone,
            mel_spec_kwargs=dict(
                n_fft=int(mel_cfg["n_fft"]),
                hop_length=self.hop_length,
                win_length=int(mel_cfg["win_length"]),
                n_mel_channels=int(mel_cfg["n_mel_channels"]),
                target_sample_rate=self.native_sample_rate,
                mel_spec_type=str(mel_cfg["mel_spec_type"]),
            ),
            odeint_kwargs=dict(method=str(self.syn_defaults.get("ode_method", "euler"))),
            vocab_char_map=vocab_map,
        ).to(self.device)
        self._load_weights(ckpt_path, use_ema=bool(self.syn_defaults.get("use_ema", True)))

        vocoder_repo = self.raw_cfg["hub"].get("vocoder_repo_id", "charactr/vocos-mel-24khz")
        v_cfg = hf_hub_download(repo_id=vocoder_repo, filename="config.yaml", cache_dir=cache_dir)
        v_bin = hf_hub_download(repo_id=vocoder_repo, filename="pytorch_model.bin", cache_dir=cache_dir)
        self.vocoder = Vocos.from_hparams(v_cfg)
        v_state = torch.load(v_bin, map_location="cpu", weights_only=True)
        if isinstance(self.vocoder.feature_extractor, EncodecFeatures):
            v_state.update(
                {
                    "feature_extractor.encodec." + k: v
                    for k, v in self.vocoder.feature_extractor.encodec.state_dict().items()
                }
            )
        self.vocoder.load_state_dict(v_state)
        self.vocoder = self.vocoder.eval().to(self.device)

        transcripts_path = hf_hub_download(
            repo_id=repo_id, filename="emotions/transcripts.json", cache_dir=cache_dir
        )
        with open(transcripts_path, encoding="utf-8") as f:
            self.emotion_texts: dict[str, str] = json.load(f)
        self.emotions = list(self.emotion_texts)
        self._ref_cache: dict[str, tuple[torch.Tensor, int, str]] = {}

    def _load_weights(self, ckpt_path: str, use_ema: bool = True) -> None:
        dtype = (
            torch.float16
            if "cuda" in self.device and torch.cuda.get_device_properties(self.device).major >= 6
            else torch.float32
        )
        self.model = self.model.to(dtype)
        if ckpt_path.endswith(".safetensors"):
            raw = load_safetensors(ckpt_path, device="cpu")
            ckpt = {"ema_model_state_dict": raw} if use_ema else {"model_state_dict": raw}
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        if use_ema and "ema_model_state_dict" in ckpt:
            state = {
                k.replace("ema_model.", ""): v
                for k, v in ckpt["ema_model_state_dict"].items()
                if k not in ("initted", "step")
            }
            for k in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
                state.pop(k, None)
        else:
            state = ckpt["model_state_dict"]
        self.model.load_state_dict(state)
        self.model = self.model.to(self.device).eval()

    def _get_ref(self, emotion: str) -> tuple[torch.Tensor, int, str]:
        label = (emotion or self.syn_defaults.get("default_emotion", "neutral")).strip().lower()
        if label not in self.emotion_texts:
            raise ValueError(f"Không có nhãn cảm xúc '{label}'. Hỗ trợ: {self.emotions}")
        if label not in self._ref_cache:
            wav_path = hf_hub_download(
                repo_id=self.repo_id,
                filename=f"emotions/{label}.wav",
                cache_dir=self.cache_dir,
            )
            self._ref_cache[label] = _preprocess_ref(wav_path, self.emotion_texts[label])
        return self._ref_cache[label]

    @torch.inference_mode()
    def __call__(
        self,
        text: str,
        *,
        emotion: str | None = None,
        length_scale: float = 1.0,
        noise_scale: float = 0.667,
        noise_scale_w: float = 0.8,
        speed: float | None = None,
        nfe_step: int | None = None,
        cfg_strength: float | None = None,
        sway_sampling_coef: float | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        clean_text = (text or "").strip().lower()
        if not clean_text:
            raise ValueError("Văn bản đầu vào không được rỗng.")
        if seed is not None:
            seed_everything(int(seed))

        base_speed = float(self.syn_defaults.get("speed", 1.0))
        if speed is not None:
            resolved_speed = float(speed)
        else:
            if length_scale <= 0:
                raise ValueError(f"length_scale phải > 0, nhận {length_scale}")
            resolved_speed = base_speed / float(length_scale)

        steps = int(nfe_step if nfe_step is not None else self.syn_defaults.get("nfe_step", 32))
        cfg = float(cfg_strength if cfg_strength is not None else self.syn_defaults.get("cfg_strength", 2.0))
        sway = float(
            sway_sampling_coef
            if sway_sampling_coef is not None
            else self.syn_defaults.get("sway_sampling_coef", -1.0)
        )
        target_rms = float(self.syn_defaults.get("target_rms", 0.1))
        cross_fade = float(self.syn_defaults.get("cross_fade_duration", 0.15))

        ref_audio, sr, ref_text = self._get_ref(emotion or "neutral")
        if ref_audio.shape[0] > 1:
            ref_audio = torch.mean(ref_audio, dim=0, keepdim=True)
        rms = torch.sqrt(torch.mean(torch.square(ref_audio)))
        if rms > 0 and rms < target_rms:
            ref_audio = ref_audio * target_rms / rms
        if sr != self.native_sample_rate:
            ref_audio = torchaudio.transforms.Resample(sr, self.native_sample_rate)(ref_audio)
        ref_audio = ref_audio.to(self.device)

        ref_dur = max(ref_audio.shape[-1] / self.native_sample_rate, 1e-3)
        max_chars = max(40, int(len(ref_text.encode("utf-8")) / ref_dur * max(22.0 - ref_dur, 4.0)))
        batches = _chunk_text(clean_text, max_chars=max_chars)

        ref_audio_len = ref_audio.shape[-1] // self.hop_length
        ref_text_len = max(len(ref_text.encode("utf-8")), 1)
        waves: list[np.ndarray] = []

        for batch in batches:
            local_speed = 0.3 if len(batch.encode("utf-8")) < 10 else resolved_speed
            tokens = tokenize_text([ref_text + batch])
            dur = ref_audio_len + int(ref_audio_len / ref_text_len * len(batch.encode("utf-8")) / local_speed)
            mel, _ = self.model.sample(
                cond=ref_audio,
                text=tokens,
                duration=dur,
                steps=steps,
                cfg_strength=cfg,
                sway_sampling_coef=sway,
            )
            mel = mel.to(torch.float32)[:, ref_audio_len:, :].permute(0, 2, 1)
            wave = self.vocoder.decode(mel)
            if rms > 0 and rms < target_rms:
                wave = wave * rms / target_rms
            waves.append(wave.squeeze().cpu().numpy())

        out = np.asarray(_cross_fade(waves, self.native_sample_rate, cross_fade), dtype=np.float32)
        if self.output_sample_rate and self.output_sample_rate != self.native_sample_rate:
            out = (
                torchaudio.functional.resample(
                    torch.from_numpy(out).unsqueeze(0),
                    self.native_sample_rate,
                    self.output_sample_rate,
                )
                .squeeze(0)
                .numpy()
            )
        return out
