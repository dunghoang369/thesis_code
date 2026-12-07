"""Đánh giá và in bảng kết quả theo định dạng Bảng 4.1-4.9 (Mục 4.5-4.8).

Các bước:
    1) WER (khách quan, tự động):
         python scripts/evaluate.py wer     --eval_config configs/eval.yaml
    2) RMSE so với Ground Truth (F0 RMSE, Mel RMSE, V/UV error; DTW căn chỉnh):
         python scripts/evaluate.py rmse    --eval_config configs/eval.yaml
       (chỉ cho thí nghiệm có Ground Truth; muốn so hai thư mục bất kỳ dùng scripts/compute_rmse.py)
    3) Tạo phiếu nghe mù cho MOS / Robustness (10 người chấm):
         python scripts/evaluate.py sheets  --eval_config configs/eval.yaml
       -> người chấm điền results/listening/<thí nghiệm>/ratings_raterXX.csv
    4) Gộp điểm và in bảng:
         python scripts/evaluate.py report  --eval_config configs/eval.yaml
    Kiểm thử pipeline (scripts/run_demo.sh): điền điểm ngẫu nhiên thay cho bước 3, KHÔNG phải kết quả:
         python scripts/evaluate.py simulate --eval_config configs/eval.yaml

Dùng --experiments baseline emotion để chỉ chạy một số thí nghiệm.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_tts.config import load_config  # noqa: E402
from thesis_tts.data.prepare import read_split  # noqa: E402
from thesis_tts.metrics import listening, tables  # noqa: E402
from thesis_tts.utils import dump_json, get_logger  # noqa: E402

log = get_logger()


def read_refs(path):
    if path.endswith("train.csv") or path.endswith("test.csv"):
        return read_split(path)
    items = []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="|"):
            if row and not row[0].startswith("#"):
                items.append({"id": row[0], "text": row[1]})
    return items


def selected(cfg, names):
    exps = [e for e in cfg.experiments if not names or e.name in names]
    if not exps:
        raise SystemExit(f"Không có thí nghiệm nào khớp {names}")
    return exps


def cmd_wer(cfg, args):
    from thesis_tts.metrics.wer import ASR, evaluate_system

    asr = ASR(args.asr_model or cfg.asr_model, device=args.device)
    out_dir = os.path.join(cfg.results_dir, "wer")
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(cfg.results_dir, "wer_summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}
    for exp in selected(cfg, args.experiments):
        if "wer" not in exp.tables:
            continue
        if not os.path.exists(exp.refs):
            log.warning("[%s] thiếu file refs %s — bỏ qua", exp.name, exp.refs)
            continue
        items = read_refs(exp.refs)
        summary.setdefault(exp.name, {})
        for s in exp.systems:
            sdir = os.path.join(cfg.synth_root, s)
            if not os.path.isdir(sdir):
                log.warning("[%s] chưa có audio của hệ thống '%s' (%s) — bỏ qua", exp.name, s, sdir)
                continue
            rows, summ = evaluate_system(asr, sdir, items)
            with open(os.path.join(out_dir, f"{exp.name}__{s}.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["id", "ref", "hyp", "wer"])
                w.writeheader()
                w.writerows(rows)
            summary[exp.name][s] = summ
            log.info("[%s] %s: %s", exp.name, s, summ)
    dump_json(summary, summary_path)


def cmd_rmse(cfg, args):
    from thesis_tts.metrics.rmse import FeatureExtractor, evaluate_pairs

    fx = FeatureExtractor(cfg.get("audio"), f0_min=args.f0_min, f0_max=args.f0_max)
    gt_dir = os.path.join(cfg.synth_root, "ground_truth")
    out_dir = os.path.join(cfg.results_dir, "rmse")
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(cfg.results_dir, "rmse_summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}
    ref_cache = {}
    for exp in selected(cfg, args.experiments):
        if "rmse" not in exp.tables:
            continue
        if not os.path.isdir(gt_dir):
            log.warning("[%s] RMSE cần audio gốc ở %s — bỏ qua", exp.name, gt_dir)
            continue
        ids = [it["id"] for it in read_refs(exp.refs)] if os.path.exists(exp.refs) else None
        summary.setdefault(exp.name, {})
        for s in exp.systems:
            sdir = os.path.join(cfg.synth_root, s)
            if s == "ground_truth":
                continue
            if not os.path.isdir(sdir):
                log.warning("[%s] chưa có audio của hệ thống '%s' (%s) — bỏ qua", exp.name, s, sdir)
                continue
            rows, summ = evaluate_pairs(fx, gt_dir, sdir, ids, ref_cache)
            with open(os.path.join(out_dir, f"{exp.name}__{s}.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["id", "f0_rmse", "mel_rmse", "vuv_error", "voiced_frames"])
                w.writeheader()
                w.writerows(rows)
            summary[exp.name][s] = summ
            log.info("[%s] %s: %s", exp.name, s, summ)
    dump_json(summary, summary_path)


def cmd_sheets(cfg, args):
    for exp in selected(cfg, args.experiments):
        if not os.path.exists(exp.refs):
            log.warning("[%s] thiếu file refs %s — bỏ qua", exp.name, exp.refs)
            continue
        systems = [s for s in exp.systems if os.path.isdir(os.path.join(cfg.synth_root, s))]
        missing = set(exp.systems) - set(systems)
        if missing:
            log.warning("[%s] bỏ qua hệ thống chưa có audio: %s", exp.name, sorted(missing))
        if not systems:
            continue
        refs = read_refs(exp.refs)
        ids = [it["id"] for it in refs]
        # Mục 4.8: vòng cảm xúc ghi cảm xúc mục tiêu lên phiếu và áp dụng quy ước tối đa 3 điểm
        targets = {it["id"]: it.get("emotion", "") for it in refs} if exp.get("emotion_round") else None
        out = os.path.join(cfg.results_dir, "listening", exp.name)
        listening.make_sheets(cfg.synth_root, systems, ids, out, args.raters or cfg.n_raters, args.items, cfg.seed,
                              target_emotions=targets)
        log.info("[%s] Đã tạo phiếu nghe tại %s", exp.name, out)


def cmd_simulate(cfg, args):
    log.warning("SIMULATE: điểm ngẫu nhiên, chỉ để kiểm thử pipeline — KHÔNG phải kết quả thật")
    for exp in selected(cfg, args.experiments):
        out = os.path.join(cfg.results_dir, "listening", exp.name)
        if os.path.exists(os.path.join(out, "key.csv")):
            listening.simulate_ratings(out, seed=cfg.seed)


def _stats_markdown(name, alpha, ref, wil, names, label="MOS") -> str:
    lines = [f"### Thí nghiệm `{name}` — kiểm định thống kê ({label})", ""]
    lines.append(f"- Krippendorff's alpha (thang đo khoảng): {'-' if alpha is None else f'{alpha:.2f}'}")
    for other, t in wil.items():
        if t["W"] is None:
            lines.append(f"- Wilcoxon {names.get(ref, ref)} vs {names.get(other, other)}: không kiểm định được "
                         f"(n = {t['n']}, điểm trùng nhau hoặc không có câu chung)")
        else:
            lines.append(f"- Wilcoxon {names.get(ref, ref)} vs {names.get(other, other)}: "
                         f"W = {t['W']:.1f}, p = {t['p']:.3g} (n = {t['n']} câu)")
    return "\n".join(lines)


def cmd_report(cfg, args):
    wer_path = os.path.join(cfg.results_dir, "wer_summary.json")
    wer_all = json.load(open(wer_path, encoding="utf-8")) if os.path.exists(wer_path) else {}
    rmse_path = os.path.join(cfg.results_dir, "rmse_summary.json")
    rmse_all = json.load(open(rmse_path, encoding="utf-8")) if os.path.exists(rmse_path) else {}
    md, tex, stats_all = [], [], {}
    for exp in selected(cfg, args.experiments):
        ldir = os.path.join(cfg.results_dir, "listening", exp.name)
        has_sheets = os.path.exists(os.path.join(ldir, "key.csv"))
        lst = listening.aggregate(ldir) if has_sheets else None
        # Mục 4.5: Krippendorff's alpha giữa các người chấm và Wilcoxon signed-rank theo cặp (MOS & Robustness)
        alpha = listening.krippendorff_alpha(ldir, "mos") if has_sheets else None
        ref = exp.get("wilcoxon_ref")
        wil = listening.wilcoxon_tests(ldir, ref, "mos") if has_sheets and ref else {}
        has_rob = has_sheets and "robustness" in exp.tables
        alpha_rob = listening.krippendorff_alpha(ldir, "robustness") if has_rob else None
        wil_rob = listening.wilcoxon_tests(ldir, ref, "robustness") if has_rob and ref else {}
        stats_all[exp.name] = {
            "listening": lst, "wer": wer_all.get(exp.name), "rmse": rmse_all.get(exp.name),
            "krippendorff_alpha_mos": alpha, "wilcoxon_mos": {"ref": ref, "tests": wil},
            "krippendorff_alpha_robustness": alpha_rob, "wilcoxon_robustness": {"ref": ref, "tests": wil_rob},
        }
        for metric, tid in sorted(exp.tables.items(), key=lambda kv: kv[1]):
            # RMSE đo so với Ground Truth nên không có dòng Ground Truth
            systems = [s for s in exp.systems if not (metric == "rmse" and s == "ground_truth")]
            rows = tables.build_rows(metric, systems, cfg.display_names, lst, wer_all.get(exp.name),
                                     rmse_all.get(exp.name))
            bold = tables.best_index(metric, rows, systems)
            md.append(f"### Thí nghiệm `{exp.name}` — Bảng {tid}\n\n" + tables.to_markdown(tid, metric, rows, bold))
            tex.append(tables.to_latex(tid, metric, rows, bold))
        if has_sheets:
            md.append(_stats_markdown(exp.name, alpha, ref, wil, cfg.display_names, "MOS"))
        if has_rob:
            md.append(_stats_markdown(exp.name, alpha_rob, ref, wil_rob, cfg.display_names, "Robustness"))
    os.makedirs(cfg.results_dir, exist_ok=True)
    text = "\n\n".join(md)
    with open(os.path.join(cfg.results_dir, "tables.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(cfg.results_dir, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(tex) + "\n")
    dump_json(stats_all, os.path.join(cfg.results_dir, "stats.json"))
    print(text)
    log.info("Đã lưu %s/tables.md, tables.tex, stats.json", cfg.results_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["wer", "rmse", "sheets", "simulate", "report"])
    ap.add_argument("--eval_config", default="configs/eval.yaml")
    ap.add_argument("-o", "--override", action="append", default=[])
    ap.add_argument("--experiments", nargs="*", default=None)
    ap.add_argument("--asr_model", default=None)
    ap.add_argument("--raters", type=int, default=None)
    ap.add_argument("--items", type=int, default=None, help="số đoạn mỗi hệ thống (mặc định: tất cả)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--f0_min", type=float, default=50.0, help="RMSE: cận dưới F0 cho pYIN (Hz)")
    ap.add_argument("--f0_max", type=float, default=600.0, help="RMSE: cận trên F0 cho pYIN (Hz)")
    a = ap.parse_args()
    c = load_config(a.eval_config, a.override)
    {"wer": cmd_wer, "rmse": cmd_rmse, "sheets": cmd_sheets, "simulate": cmd_simulate, "report": cmd_report}[a.command](c, a)
