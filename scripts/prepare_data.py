"""Tiền xử lý dữ liệu và chia train/test (Mục 4.1, 4.3).

    python scripts/prepare_data.py --config configs/base.yaml [-o data.raw_dir=...]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_tts.config import load_config  # noqa: E402
from thesis_tts.data.prepare import prepare_dataset  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("-o", "--override", action="append", default=[])
    args = ap.parse_args()
    prepare_dataset(load_config(args.config, args.override))
