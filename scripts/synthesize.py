"""Sinh audio cho tập đánh giá: synth/<system>/<utt_id>.wav

Ví dụ:
    # VITS + cảm xúc, dùng centroid cảm xúc theo nhãn của câu (mặc định)
    python scripts/synthesize.py --system vits_emotion --acoustic_ckpt exp/vits_emotion
    # Glow-TTS + HiFi-GAN
    python scripts/synthesize.py --system glowtts_hifigan --acoustic_ckpt exp/glowtts --vocoder_ckpt exp/hifigan
    # Ground Truth (sao chép audio gốc đã tiền xử lý)
    python scripts/synthesize.py --system ground_truth --ground_truth --processed_dir data/processed
    # Câu tùy ý
    python scripts/synthesize.py --system demo --acoustic_ckpt exp/vits_emotion --text "Xin chào" --emotion happy
"""
import argparse
import csv
import os
import shutil
import sys

from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_tts.audio import save_wav  # noqa: E402
from thesis_tts.data.prepare import read_split  # noqa: E402
from thesis_tts.synthesis import Synthesizer, load_emotion_vectors  # noqa: E402
from thesis_tts.utils import get_logger, latest_checkpoint  # noqa: E402


def _ckpt(p):
    if p and os.path.isdir(p):
        c = latest_checkpoint(p)
        if not c:
            raise FileNotFoundError(f"Không có checkpoint trong {p}")
        return c
    return p


def read_items(args, processed_dir):
    if args.text:
        return [{"id": "sample", "text": args.text, "phonemes": None, "emotion": args.emotion or "neutral"}]
    if args.texts:  # file <id>|<văn bản>[|<cảm xúc>]
        items = []
        with open(args.texts, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="|"):
                if row and not row[0].startswith("#"):
                    items.append({"id": row[0], "text": row[1], "phonemes": None,
                                  "emotion": row[2] if len(row) > 2 else "neutral"})
        return items
    return read_split(os.path.join(processed_dir, f"{args.split}.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="tên thư mục đầu ra (tên hệ thống trong eval.yaml)")
    ap.add_argument("--acoustic_ckpt", help="file .pt hoặc thư mục exp (lấy checkpoint mới nhất)")
    ap.add_argument("--vocoder_ckpt", help="HiFi-GAN cho Tacotron 2 / Glow-TTS")
    ap.add_argument("--hf_repo", help="HuggingFace repo chứa trọng số (vd: dunghoang300699/VITS-emotion, dunghoang300699/Glow-TTS, dunghoang300699/Tacotron2)")
    ap.add_argument("--hf_variant", default="300k", help="biến thể trọng số trên HuggingFace (300k | 100k)")
    ap.add_argument("--hf_cache_dir", default=None, help="thư mục cache HuggingFace (tuỳ chọn)")
    ap.add_argument("--sample_rate", type=int, default=None, help="resample đầu ra về sample rate chỉ định (vd: 22050)")
    ap.add_argument("--ground_truth", action="store_true")
    ap.add_argument("--processed_dir", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--texts", help="file <id>|<văn bản>[|<cảm xúc>] thay cho split")
    ap.add_argument("--text", help="tổng hợp một câu")
    ap.add_argument("--emotion", help="ép nhãn cảm xúc cho mọi câu (dùng centroid của nhãn)")
    ap.add_argument("--emotion_source", choices=["centroid", "reference"], default="centroid",
                    help="centroid: trung bình embedding theo nhãn (train); reference: embedding của chính audio gốc")
    ap.add_argument("--out_root", default="synth")
    ap.add_argument("--noise_scale", type=float, default=0.667)
    ap.add_argument("--noise_scale_w", type=float, default=0.8)
    ap.add_argument("--length_scale", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    log = get_logger()
    out_dir = os.path.join(args.out_root, args.system)
    os.makedirs(out_dir, exist_ok=True)

    if args.ground_truth:
        pdir = args.processed_dir or "data/processed"
        items = read_items(args, pdir)
        for it in items:
            shutil.copy(os.path.join(pdir, "wavs", f"{it['id']}.wav"), os.path.join(out_dir, f"{it['id']}.wav"))
        log.info("Đã sao chép %d file ground truth vào %s", len(items), out_dir)
        sys.exit(0)

    use_hf = bool(args.hf_repo or (args.acoustic_ckpt and args.acoustic_ckpt.startswith("hf://")))
    if use_hf:
        synth = Synthesizer(
            hf_repo=args.hf_repo or args.acoustic_ckpt[len("hf://") :],
            hf_variant=args.hf_variant,
            hf_cache_dir=args.hf_cache_dir,
            output_sample_rate=args.sample_rate,
            device=args.device,
        )
        pdir = args.processed_dir or synth.cfg.data.processed_dir
        items = read_items(args, pdir)
        extra_kwargs = {
            k: v
            for k, v in (
                ("speed", args.speed),
                ("seed", args.seed),
            )
            if v is not None
        }
        for it in tqdm(items, desc=args.system):
            label = args.emotion or it["emotion"]
            wav = synth(
                it["text"],
                phonemes=it.get("phonemes"),
                emotion=label,
                noise_scale=args.noise_scale,
                noise_scale_w=args.noise_scale_w,
                length_scale=args.length_scale,
                **extra_kwargs,
            )
            save_wav(os.path.join(out_dir, f"{it['id']}.wav"), wav, synth.cfg.audio.sample_rate)
        log.info("Đã sinh %d file vào %s", len(items), out_dir)
        sys.exit(0)

    synth = Synthesizer(_ckpt(args.acoustic_ckpt), _ckpt(args.vocoder_ckpt), device=args.device)
    pdir = args.processed_dir or synth.cfg.data.processed_dir
    items = read_items(args, pdir)
    reference, centroids = load_emotion_vectors(pdir) if synth.use_emotion else (None, {})
    for it in tqdm(items, desc=args.system):
        emo = None
        if synth.use_emotion:
            label = args.emotion or it["emotion"]
            if args.emotion_source == "reference" and not args.emotion and not args.text and not args.texts:
                emo = reference(it["id"])
            else:
                if label not in centroids:
                    raise KeyError(f"Không có centroid cho cảm xúc '{label}'. Có: {sorted(centroids)}")
                emo = centroids[label]
        wav = synth(it["text"], phonemes=it.get("phonemes"), emotion=emo, noise_scale=args.noise_scale,
                    noise_scale_w=args.noise_scale_w, length_scale=args.length_scale)
        save_wav(os.path.join(out_dir, f"{it['id']}.wav"), wav, synth.cfg.audio.sample_rate)
    log.info("Đã sinh %d file vào %s", len(items), out_dir)
