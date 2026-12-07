"""RMSE khách quan giữa audio tổng hợp và audio gốc (Ground Truth) của cùng một câu.

Chỉ số khách quan bổ sung cho WER/MOS (Mục 4.5). Ba chỉ số, càng thấp càng tốt:

* **F0 RMSE (Hz)**: sai số cao độ trên các khung mà cả hai bên đều hữu thanh. Với tiếng Việt
  (ngôn ngữ có thanh điệu), chỉ số này phản ánh trực tiếp độ chính xác của đường nét thanh điệu.
* **Mel RMSE (dB)**: sai số phổ log-mel 80 dải (cùng tham số mel với Mục 4.4), quy về dB.
* **V/UV error (%)**: tỉ lệ khung bị đoán sai hữu thanh/vô thanh.

Hai âm thanh có độ dài khác nhau (mô hình tự dự đoán thời lượng), nên trước khi so sánh
các khung được căn chỉnh bằng DTW trên MFCC (bỏ c0 để không phụ thuộc âm lượng), cách làm
thông dụng khi tính MCD / F0 RMSE cho TTS. F0 được ước lượng bằng pYIN (librosa).

Cấu hình theo Mục 4.5: DTW trên 13 hệ số MFCC (bỏ c0), F0 bằng pYIN 50-600 Hz, RMSE tính cho
từng câu rồi lấy trung bình trên tập kiểm tra.
"""
from __future__ import annotations

import os

import librosa
import numpy as np

from ..audio import load_wav

DEFAULT_AUDIO = {"sample_rate": 22050, "n_fft": 1024, "hop_length": 256, "win_length": 1024,
                 "n_mels": 80, "fmin": 0, "fmax": 8000}


class FeatureExtractor:
    def __init__(self, audio_cfg: dict | None = None, f0_min: float = 50.0, f0_max: float = 600.0,
                 n_mfcc: int = 13):
        a = {**DEFAULT_AUDIO, **(dict(audio_cfg) if audio_cfg else {})}
        self.sr, self.hop, self.n_fft, self.win = a["sample_rate"], a["hop_length"], a["n_fft"], a["win_length"]
        self.n_mels, self.fmin, self.fmax = a["n_mels"], a["fmin"], a["fmax"]
        self.f0_min, self.f0_max, self.n_mfcc = f0_min, f0_max, n_mfcc

    def __call__(self, path: str) -> dict:
        y, _ = load_wav(path, sr=self.sr)
        y = y.astype(np.float32)
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop,
                                             win_length=self.win, n_mels=self.n_mels, fmin=self.fmin,
                                             fmax=self.fmax, power=2.0)
        mel_db = librosa.power_to_db(mel, ref=1.0, amin=1e-10)               # (n_mels, T)
        mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=self.n_mfcc + 1)[1:]   # bỏ c0
        f0, voiced, _ = librosa.pyin(y, fmin=self.f0_min, fmax=self.f0_max, sr=self.sr,
                                     frame_length=self.n_fft, hop_length=self.hop)
        t = min(mel_db.shape[1], len(f0))
        return {"mel_db": mel_db[:, :t], "mfcc": mfcc[:, :t], "f0": np.nan_to_num(f0[:t]), "voiced": voiced[:t]}


def dtw_path(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Căn chỉnh khung (cột) của a và b bằng DTW, trả về cặp chỉ số theo thứ tự thời gian."""
    _, wp = librosa.sequence.dtw(X=a, Y=b, metric="euclidean")
    wp = wp[::-1]
    return wp[:, 0], wp[:, 1]


def utterance_rmse(ref: dict, syn: dict) -> dict:
    ir, js = dtw_path(ref["mfcc"], syn["mfcc"])
    mel_rmse = float(np.sqrt(np.mean((ref["mel_db"][:, ir] - syn["mel_db"][:, js]) ** 2)))
    vr, vs = ref["voiced"][ir], syn["voiced"][js]
    both = vr & vs
    f0_rmse = float(np.sqrt(np.mean((ref["f0"][ir][both] - syn["f0"][js][both]) ** 2))) if both.any() else None
    return {"f0_rmse": f0_rmse, "mel_rmse": mel_rmse, "vuv_error": float(np.mean(vr != vs) * 100),
            "voiced_frames": int(both.sum())}


def evaluate_pairs(fx: FeatureExtractor, ref_dir: str, syn_dir: str, ids: list[str] | None = None,
                   ref_cache: dict | None = None) -> tuple[list[dict], dict]:
    """So sánh syn_dir/<id>.wav với ref_dir/<id>.wav. ref_cache tránh tính lại đặc trưng Ground Truth."""
    if ids is None:
        ids = sorted(os.path.splitext(f)[0] for f in os.listdir(syn_dir) if f.endswith(".wav"))
    ref_cache = {} if ref_cache is None else ref_cache
    rows = []
    for uid in ids:
        rp, sp = os.path.join(ref_dir, f"{uid}.wav"), os.path.join(syn_dir, f"{uid}.wav")
        if not (os.path.exists(rp) and os.path.exists(sp)):
            continue
        if uid not in ref_cache:
            ref_cache[uid] = fx(rp)
        rows.append({"id": uid, **utterance_rmse(ref_cache[uid], fx(sp))})
    return rows, summarize(rows)


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    f0 = [r["f0_rmse"] for r in rows if r["f0_rmse"] is not None]
    return {
        "n": len(rows),
        "f0_rmse": float(np.mean(f0)) if f0 else None,
        "f0_rmse_std": float(np.std(f0)) if f0 else None,
        "n_f0": len(f0),  # số câu có khung hữu thanh chung (câu không có thì bỏ khỏi F0 RMSE)
        "mel_rmse": float(np.mean([r["mel_rmse"] for r in rows])),
        "mel_rmse_std": float(np.std([r["mel_rmse"] for r in rows])),
        "vuv_error": float(np.mean([r["vuv_error"] for r in rows])),
    }
