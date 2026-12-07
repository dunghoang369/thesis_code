"""Tính nhanh Average, 95% CI (Student-t), Min/Max, Krippendorff's alpha và Wilcoxon
trực tiếp từ file CSV bảng điểm gộp theo người chấm (cột rater_01..rater_10).

Ví dụ:
    python scripts/compute_listening.py --csv mos_individual_ratings_3_rounds-v3.csv
    python scripts/compute_listening.py --csv robustness_individual_ratings_tables_4_3_and_4_7-v2.csv
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_tts.metrics.listening import ci95  # noqa: E402


def _krippendorff_interval(rows_scores: list[list[float]]) -> float | None:
    vals = [np.asarray(v, dtype=float) for v in rows_scores if len(v) >= 2]
    if not vals:
        return None
    n = sum(len(v) for v in vals)

    def sq_diff_sum(v: np.ndarray) -> float:
        return float(2 * (len(v) * np.sum(v ** 2) - np.sum(v) ** 2))

    d_o = sum(sq_diff_sum(v) / (len(v) - 1) for v in vals) / n
    d_e = sq_diff_sum(np.concatenate(vals)) / (n * (n - 1))
    return None if d_e == 0 else float(1 - d_o / d_e)


def evaluate_csv(path: str, ref: str = "VITS") -> None:
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        raters = [c for c in fields if c.startswith("rater_")]
        group_col = "round" if "round" in fields else ("table" if "table" in fields else fields[0])
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in reader:
            groups[row[group_col]].append(row)

    for gname, rows in groups.items():
        print(f"\n=== {gname} ({len(rows)} rows, {len(raters)} raters) ===")
        by_model: dict[str, list[dict]] = defaultdict(list)
        all_units: list[list[float]] = []
        for r in rows:
            vals = [float(r[c]) for c in raters if (r.get(c) or "").strip()]
            all_units.append(vals)
            by_model[r["model"]].append(r)

        print(f"{'Model':25s} | {'Avg':>6s} | {'95% CI':>7s} | {'Min':>6s} | {'Max':>6s}")
        print("-" * 62)
        utt_avgs: dict[str, dict[str, float]] = {}
        for model, mrows in by_model.items():
            mat = np.array([[float(r[c]) for c in raters] for r in mrows], dtype=float)
            rater_means = mat.mean(axis=0).tolist()
            avg = float(mat.mean())
            ci = ci95(rater_means)
            print(f"{model:25s} | {avg:6.2f} | ±{ci:6.2f} | {min(rater_means):6.2f} | {max(rater_means):6.2f}")
            utt_avgs[model] = {r["utterance_id"]: float(np.mean([float(r[c]) for c in raters])) for r in mrows}

        alpha = _krippendorff_interval(all_units)
        print(f"Krippendorff's alpha (interval): {'-' if alpha is None else f'{alpha:.2f} ({alpha:.4f})'}")

        if ref in utt_avgs:
            for other, omap in utt_avgs.items():
                if other == ref or "ground" in other.lower():
                    continue
                utts = sorted(set(utt_avgs[ref]) & set(omap))
                a = np.array([utt_avgs[ref][u] for u in utts])
                b = np.array([omap[u] for u in utts])
                if len(utts) == 0 or np.allclose(a, b):
                    print(f"Wilcoxon {ref} vs {other}: n={len(utts)}, identical")
                else:
                    res = stats.wilcoxon(a, b)
                    print(f"Wilcoxon {ref} vs {other}: W={res.statistic:.1f}, p={res.pvalue:.4g} (n={len(utts)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Đường dẫn file CSV bảng điểm theo rater_01..rater_10")
    ap.add_argument("--ref", default="VITS", help="Mô hình tham chiếu cho kiểm định Wilcoxon")
    args = ap.parse_args()
    evaluate_csv(args.csv, args.ref)
