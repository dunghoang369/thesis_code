"""Huấn luyện một mô hình theo file cấu hình.

    python scripts/train.py --config configs/vits_emotion.yaml
    python scripts/train.py --config configs/hifigan.yaml -o train.max_steps=100
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_tts.config import load_config  # noqa: E402
from thesis_tts.trainers import TRAINERS  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("-o", "--override", action="append", default=[], help="ghi đè cấu hình, vd train.batch_size=8")
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    TRAINERS[cfg.model.name](cfg, resume=not args.no_resume).fit()
