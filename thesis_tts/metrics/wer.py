"""Word Error Rate (Mục 4.5): nhận dạng ngược âm thanh tổng hợp bằng ASR rồi so với văn bản gốc.

WER = (S + D + I) / N. "Average WER" trong Bảng 4.2/4.6 = trung bình WER theo từng câu
(WER gộp toàn tập cũng được ghi lại). Mô hình ASR mặc định là Whisper (hỗ trợ tiếng Việt),
có thể thay bằng mô hình ASR tiếng Việt khác qua `asr_model` trong configs/eval.yaml.
"""
from __future__ import annotations

import os

import jiwer
import numpy as np

from ..audio import load_wav
from ..text.normalize import normalize_for_wer


class ASR:
    def __init__(self, model_name: str = "openai/whisper-large-v3-turbo", device: str = "auto",
                 language: str = "vi"):
        import torch
        from transformers import pipeline

        from ..utils import get_device

        dev = get_device(device)
        dtype = torch.float16 if dev.type == "cuda" else torch.float32  # fp16 trên MPS cho kết quả sai
        self.is_whisper = "whisper" in model_name.lower()
        self.pipe = pipeline("automatic-speech-recognition", model=model_name, device=dev, torch_dtype=dtype)
        self.language = language

    def __call__(self, wav_path: str) -> str:
        wav, sr = load_wav(wav_path, sr=16000)
        kwargs = {"generate_kwargs": {"language": self.language, "task": "transcribe"}} if self.is_whisper else {}
        out = self.pipe({"raw": wav, "sampling_rate": sr}, **kwargs)
        return out["text"]


def utterance_wer(ref: str, hyp: str) -> float:
    ref_n, hyp_n = normalize_for_wer(ref), normalize_for_wer(hyp)
    if not ref_n:
        return 0.0 if not hyp_n else 1.0
    return float(jiwer.wer(ref_n, hyp_n))


def evaluate_system(asr: ASR, system_dir: str, items: list[dict]) -> tuple[list[dict], dict]:
    rows = []
    for it in items:
        p = os.path.join(system_dir, f"{it['id']}.wav")
        if not os.path.exists(p):
            continue
        hyp = asr(p)
        rows.append({"id": it["id"], "ref": it["text"], "hyp": hyp, "wer": utterance_wer(it["text"], hyp)})
    if not rows:
        return rows, {"n": 0}
    refs = [normalize_for_wer(r["ref"]) for r in rows]
    hyps = [normalize_for_wer(r["hyp"]) for r in rows]
    summary = {
        "n": len(rows),
        "average_wer": float(np.mean([r["wer"] for r in rows])),
        "corpus_wer": float(jiwer.wer(refs, hyps)),
    }
    return rows, summary
