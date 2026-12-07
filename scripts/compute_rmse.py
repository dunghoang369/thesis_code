"""Tính RMSE giữa hai thư mục audio (giọng gốc vs. giọng tổng hợp), ghép theo tên file.

Ví dụ:
    python scripts/compute_rmse.py --ref_dir synth/ground_truth --syn_dir synth/vits_emotion
    python scripts/compute_rmse.py --ref_dir synth/ground_truth --syn_dir synth/vits synth/glowtts_hifigan \
        --out results/rmse_custom.csv

In ra F0 RMSE (Hz), Mel RMSE (dB), V/UV error (%) — trung bình theo câu ± độ lệch chuẩn.
Chi tiết phương pháp: thesis_tts/metrics/rmse.py.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_tts.metrics.rmse import FeatureExtractor, evaluate_pairs  # noqa: E402


def fmt(v, sd=None):
    if v is None:
        return "-"
    return f"{v:.2f}" if sd is None else f"{v:.2f} ± {sd:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_dir", required=True, help="thư mục audio gốc (<id>.wav)")
    ap.add_argument("--syn_dir", nargs="+", required=True, help="một hoặc nhiều thư mục audio tổng hợp")
    ap.add_argument("--sample_rate", type=int, default=22050)
    ap.add_argument("--f0_min", type=float, default=50.0)
    ap.add_argument("--f0_max", type=float, default=600.0)
    ap.add_argument("--out", default=None, help="CSV kết quả theo từng câu (tùy chọn)")
    a = ap.parse_args()

    fx = FeatureExtractor({"sample_rate": a.sample_rate}, f0_min=a.f0_min, f0_max=a.f0_max)
    cache, all_rows = {}, []
    print(f"{'System':<28} {'N':>4} {'F0 RMSE (Hz)':>18} {'Mel RMSE (dB)':>18} {'V/UV (%)':>9}")
    for d in a.syn_dir:
        rows, s = evaluate_pairs(fx, a.ref_dir, d, ref_cache=cache)
        name = os.path.basename(os.path.normpath(d))
        if not s["n"]:
            print(f"{name:<28} {0:>4}  (không có file trùng tên với {a.ref_dir})")
            continue
        print(f"{name:<28} {s['n']:>4} {fmt(s['f0_rmse'], s['f0_rmse_std']):>18} "
              f"{fmt(s['mel_rmse'], s['mel_rmse_std']):>18} {fmt(s['vuv_error']):>9}")
        all_rows += [{"system": name, **r} for r in rows]
    if a.out and all_rows:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
        print(f"Đã lưu {a.out}")


if __name__ == "__main__":
    main()
