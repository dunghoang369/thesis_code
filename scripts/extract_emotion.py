"""Trích xuất vector embedding cảm xúc 1024 chiều bằng Wav2Vec2-Large-Robust (Mục 3.7).

Lưu: <processed_dir>/emotion/<id>.npy và <processed_dir>/emotion_centroids.npz
(trung bình embedding theo từng nhãn cảm xúc trên train set — dùng khi suy luận không có audio tham chiếu).

Bộ dữ liệu cảm xúc tự xây (Mục 4.2, khai báo ở `emotion.extra_dirs`) chỉ được dùng ở bước này:
embedding của các nhãn trong `emotion.extra_labels` được gộp vào centroid tương ứng. Bộ này không
được dùng để huấn luyện TTS và không vào tập kiểm tra. Embedding của nó lưu riêng tại
<processed_dir>/emotion_extra/<tên thư mục>/<id>.npy; số mẫu theo nguồn ghi ở emotion_centroids.json.

    python scripts/extract_emotion.py --config configs/vits_emotion.yaml
    # kèm bộ tự xây:
    python scripts/extract_emotion.py --config configs/vits_emotion.yaml -o "emotion.extra_dirs=[data/raw_extra]"
    # chạy thử, không tải mô hình (mô hình nhỏ khởi tạo ngẫu nhiên):
    python scripts/extract_emotion.py --config configs/vits_emotion.yaml --tiny_random
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_tts.audio import load_wav  # noqa: E402
from thesis_tts.config import load_config  # noqa: E402
from thesis_tts.data.prepare import read_raw_metadata, read_split  # noqa: E402
from thesis_tts.models.emotion import Wav2Vec2EmotionEncoder  # noqa: E402
from thesis_tts.utils import dump_json, get_device, get_logger  # noqa: E402


def embed(enc, wav_path: str, npy_path: str, sr: int, overwrite: bool) -> np.ndarray:
    if os.path.exists(npy_path) and not overwrite:
        return np.load(npy_path)
    wav, _ = load_wav(wav_path, sr=sr)
    emb = enc(wav).float().cpu().numpy()
    np.save(npy_path, emb)
    return emb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vits_emotion.yaml")
    ap.add_argument("-o", "--override", action="append", default=[])
    ap.add_argument("--tiny_random", action="store_true", help="chỉ cho chạy thử")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    log = get_logger()
    dev = get_device(cfg.device)
    enc = Wav2Vec2EmotionEncoder(cfg.emotion.pretrained, cfg.emotion.pooling, tiny_random=args.tiny_random,
                                 dim=cfg.emotion.dim).to(dev)
    sr = cfg.emotion.sample_rate
    pdir = cfg.data.processed_dir
    out_dir = os.path.join(pdir, "emotion")
    os.makedirs(out_dir, exist_ok=True)
    by_label = defaultdict(list)
    counts: dict[str, Counter] = {"vlsp_train": Counter()}

    # 1) Dữ liệu chính (VLSP): embedding cho cả train và test (test dùng cho --emotion_source reference);
    #    chỉ train được đưa vào centroid.
    for split in ("train", "test"):
        for it in tqdm(read_split(os.path.join(pdir, f"{split}.csv")), desc=f"emotion[{split}]"):
            emb = embed(enc, os.path.join(pdir, "wavs", f"{it['id']}.wav"),
                        os.path.join(out_dir, f"{it['id']}.npy"), sr, args.overwrite)
            if split == "train":
                by_label[it["emotion"]].append(emb)
                counts["vlsp_train"][it["emotion"]] += 1

    # 2) Bộ dữ liệu tự xây (Mục 4.2): chỉ bổ sung embedding cho các nhãn trong extra_labels.
    extra_labels = set(cfg.emotion.get("extra_labels") or [])
    for raw_dir in cfg.emotion.get("extra_dirs") or []:
        name = os.path.basename(os.path.normpath(raw_dir))
        x_dir = os.path.join(pdir, "emotion_extra", name)
        os.makedirs(x_dir, exist_ok=True)
        c = counts.setdefault(f"extra:{name}", Counter())
        skipped = Counter()
        for fid, _text, emo in tqdm(read_raw_metadata(os.path.join(raw_dir, "metadata.csv")),
                                    desc=f"emotion[extra:{name}]"):
            if emo not in extra_labels:
                skipped["label"] += 1
                continue
            src = os.path.join(raw_dir, "wavs", f"{fid}.wav")
            if not os.path.exists(src):
                skipped["missing_wav"] += 1
                continue
            by_label[emo].append(embed(enc, src, os.path.join(x_dir, f"{fid}.npy"), sr, args.overwrite))
            c[emo] += 1
        if skipped:
            log.info("[extra:%s] bỏ qua: %s", name, dict(skipped))

    centroids = {k: np.mean(v, axis=0) for k, v in by_label.items()}
    np.savez(os.path.join(pdir, "emotion_centroids.npz"), **centroids)
    dump_json({src: dict(c) for src, c in counts.items()}, os.path.join(pdir, "emotion_centroids.json"))
    log.info("Đã lưu embedding (dim=%d) và centroid cho nhãn: %s", cfg.emotion.dim, sorted(centroids))
    log.info("Số mẫu đưa vào centroid theo nguồn: %s", {s: dict(c) for s, c in counts.items()})
