"""Xử lý âm thanh: đọc/ghi, chuẩn hóa tần số lấy mẫu, cắt khoảng lặng, STFT và mel-spectrogram.

Tham số mặc định (Mục 4.4): sample rate 22050 Hz, FFT = 1024, cửa sổ = 1024 (Hann),
bước nhảy = 256, 80 dải mel. Mel-spectrogram được nén theo log sau khi cắt ngưỡng tối thiểu.
"""
from __future__ import annotations

import functools

import librosa
import numpy as np
import soundfile as sf
import torch


def load_wav(path: str, sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1) if mono else wav.T
    if sr is not None and file_sr != sr:
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
        file_sr = sr
    return wav.astype(np.float32), file_sr


def save_wav(path: str, wav: np.ndarray, sr: int) -> None:
    wav = np.clip(wav, -1.0, 1.0)
    sf.write(path, wav, sr, subtype="PCM_16")


def preprocess_wav(wav: np.ndarray, sr: int, top_db: float | None = 40.0, peak: float = 0.95) -> np.ndarray:
    """Làm sạch tín hiệu (Mục 4.3): cắt khoảng lặng đầu/cuối, bỏ DC offset, chuẩn hóa biên độ đỉnh."""
    if top_db:
        wav, _ = librosa.effects.trim(wav, top_db=top_db, frame_length=1024, hop_length=256)
    wav = wav - wav.mean()
    m = np.abs(wav).max()
    if m > 0:
        wav = wav / m * peak
    return wav.astype(np.float32)


@functools.lru_cache(maxsize=8)
def _mel_basis(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float | None) -> np.ndarray:
    return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)


def _stft_mag(y: torch.Tensor, n_fft: int, hop: int, win: int) -> torch.Tensor:
    """y: (B, T) -> |STFT| (B, n_fft//2+1, frames). Padding 'reflect' như HiFi-GAN/VITS, center=False."""
    pad = (n_fft - hop) // 2
    y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    window = torch.hann_window(win, device=y.device, dtype=y.dtype)
    # STFT trên CPU nếu thiết bị là MPS để tránh thiếu op phức trên một số phiên bản.
    dev = y.device
    if dev.type == "mps":
        y, window = y.cpu(), window.cpu()
    spec = torch.stft(y, n_fft, hop_length=hop, win_length=win, window=window, center=False,
                      pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    return mag.to(dev)


def spectrogram(y: torch.Tensor, a) -> torch.Tensor:
    """Linear spectrogram (B, n_fft//2+1, frames)."""
    return _stft_mag(y, a.n_fft, a.hop_length, a.win_length)


def spec_to_mel(spec: torch.Tensor, a) -> torch.Tensor:
    basis = torch.from_numpy(_mel_basis(a.sample_rate, a.n_fft, a.n_mels, a.fmin, a.fmax)).to(spec)
    mel = torch.matmul(basis, spec)
    return torch.log(torch.clamp(mel, min=a.log_clip))


def mel_spectrogram(y: torch.Tensor, a) -> torch.Tensor:
    """Log-mel (B, n_mels, frames)."""
    return spec_to_mel(spectrogram(y, a), a)
