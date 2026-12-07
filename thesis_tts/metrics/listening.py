"""Đánh giá chủ quan: MOS (Mục 4.5) và Robustness (thang 1-5).

Quy trình (Mục 4.5): chọn ngẫu nhiên các đoạn từ test set, phát theo thứ tự ngẫu nhiên và
KHÔNG hiển thị tên mô hình; mỗi người chấm độc lập cho điểm 1-5 theo các tiêu chí
rõ ràng, tự nhiên, dễ chịu (và biểu cảm ở vòng cảm xúc).

- `make_sheets`: tạo thư mục nghe mù (file wav đổi tên ngẫu nhiên), một phiếu CSV cho mỗi người chấm
  và file khóa `key.csv` (ánh xạ mã -> hệ thống).
- `aggregate`: gộp điểm. Average = trung bình mọi điểm của hệ thống; Min/Max = điểm trung bình
  thấp nhất/cao nhất giữa các người chấm; CI95 = khoảng tin cậy 95% theo phân phối Student-t
  trên điểm trung bình của từng người chấm (n = số người chấm, Mục 4.5).
- `krippendorff_alpha`: hệ số đồng thuận Krippendorff's alpha (thang đo khoảng) giữa các người chấm.
- `wilcoxon_tests`: kiểm định Wilcoxon signed-rank theo cặp trên điểm trung bình từng câu
  (trung bình qua người chấm) giữa hệ thống tham chiếu và từng hệ thống còn lại.
"""
from __future__ import annotations

import csv
import glob
import os
import random
import shutil
from collections import defaultdict

import numpy as np

METRICS = ("mos", "robustness")
SCALE = {
    5: "Rất tốt (Excellent) - không phân biệt được với giọng nói tự nhiên",
    4: "Tốt (Good) - rõ ràng, gần như tự nhiên",
    3: "Trung bình (Fair) - chấp nhận được nhưng không tự nhiên",
    2: "Tệ (Poor) - nghe được nhưng chất lượng kém, không rõ ràng",
    1: "Rất tệ (Bad) - không chấp nhận được",
}


EMOTION_VI = {"neutral": "trung tính", "happy": "vui", "sad": "buồn", "angry": "giận dữ", "surprise": "bất ngờ"}

# Mục 4.8: quy ước chấm MOS ở vòng cảm xúc (giải thích mức 3.00 của các hệ thống thương mại).
EMOTION_RULE = (
    "QUY ƯỚC VÒNG CẢM XÚC: cột 'cam_xuc_muc_tieu' là cảm xúc mà câu cần thể hiện.\n"
    "- Đoạn đọc đúng nội dung, rõ ràng, tự nhiên nhưng KHÔNG thể hiện cảm xúc mục tiêu: tối đa 3 điểm.\n"
    "- Điểm 4 và 5 chỉ dành cho đoạn vừa đọc tốt vừa biểu đạt đúng cảm xúc mục tiêu.\n"
    "- Đoạn đọc kém (méo tiếng, khó nghe, sai nội dung) chấm 1-2 điểm như thang thông thường.\n\n"
)


def make_sheets(synth_root: str, systems: list[str], utt_ids: list[str], out_dir: str, n_raters: int,
                n_items: int | None = None, seed: int = 1234,
                target_emotions: dict[str, str] | None = None) -> None:
    """target_emotions (utt_id -> nhãn): chỉ truyền ở vòng cảm xúc; khi đó phiếu có thêm cột
    cảm xúc mục tiêu và HUONG_DAN.txt ghi quy ước chấm tối đa 3 điểm khi không thể hiện cảm xúc."""
    rng = random.Random(seed)
    utts = [u for u in utt_ids if all(os.path.exists(os.path.join(synth_root, s, f"{u}.wav")) for s in systems)]
    if n_items:
        utts = rng.sample(utts, min(n_items, len(utts)))
    audio_dir = os.path.join(out_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)
    key = []
    for s in systems:
        for u in utts:
            code = f"{rng.getrandbits(40):010x}"
            shutil.copy(os.path.join(synth_root, s, f"{u}.wav"), os.path.join(audio_dir, f"{code}.wav"))
            key.append({"item": code, "system": s, "utt_id": u})
    with open(os.path.join(out_dir, "key.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item", "system", "utt_id"])
        w.writeheader()
        w.writerows(key)
    utt_of = {k["item"]: k["utt_id"] for k in key}
    for r in range(1, n_raters + 1):
        items = [k["item"] for k in key]
        rng.shuffle(items)  # thứ tự nghe ngẫu nhiên cho từng người chấm
        with open(os.path.join(out_dir, f"ratings_rater{r:02d}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if target_emotions:
                w.writerow(["rater", "item", "audio", "cam_xuc_muc_tieu", "mos", "robustness"])
            else:
                w.writerow(["rater", "item", "audio", "mos", "robustness"])
            for it in items:
                if target_emotions:
                    emo = target_emotions.get(utt_of[it], "")
                    w.writerow([f"rater{r:02d}", it, f"audio/{it}.wav", EMOTION_VI.get(emo, emo), "", ""])
                else:
                    w.writerow([f"rater{r:02d}", it, f"audio/{it}.wav", "", ""])
    with open(os.path.join(out_dir, "HUONG_DAN.txt"), "w", encoding="utf-8") as f:
        f.write("Nghe từng file trong cột 'audio' theo đúng thứ tự, điền điểm nguyên 1-5.\n")
        f.write("mos: độ rõ ràng, tự nhiên, dễ chịu (và biểu cảm nếu là vòng cảm xúc).\n")
        f.write("robustness: không lặp từ, không bỏ từ, không nhiễu/tiếng lạch cạch.\n\n")
        if target_emotions:
            f.write(EMOTION_RULE)
        for k in sorted(SCALE, reverse=True):
            f.write(f"{k}: {SCALE[k]}\n")


def simulate_ratings(out_dir: str, means: dict[str, float] | None = None, seed: int = 0) -> None:
    """CHỈ ĐỂ KIỂM THỬ PIPELINE: điền điểm ngẫu nhiên vào các phiếu. Không dùng cho kết quả thật."""
    rng = np.random.default_rng(seed)
    key = {r["item"]: r["system"] for r in csv.DictReader(open(os.path.join(out_dir, "key.csv"), encoding="utf-8"))}
    for path in sorted(glob.glob(os.path.join(out_dir, "ratings_rater*.csv"))):
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames  # giữ nguyên cột (vòng cảm xúc có thêm cam_xuc_muc_tieu)
            rows = list(reader)
        for r in rows:
            mu = (means or {}).get(key[r["item"]], 3.5)
            r["mos"] = int(np.clip(round(rng.normal(mu, 0.6)), 1, 5))
            r["robustness"] = int(np.clip(round(rng.normal(mu, 0.6)), 1, 5))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)


def read_ratings(out_dir: str) -> list[dict]:
    """Mọi điểm đã chấm: [{rater, item, system, utt_id, mos, robustness}] (ô trống -> None)."""
    with open(os.path.join(out_dir, "key.csv"), encoding="utf-8") as f:
        key = {r["item"]: r for r in csv.DictReader(f)}
    out = []
    for path in sorted(glob.glob(os.path.join(out_dir, "ratings_rater*.csv"))):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = key.get(r["item"])
                if k is None:
                    continue
                row = {"rater": r["rater"], "item": r["item"], "system": k["system"], "utt_id": k["utt_id"]}
                for m in METRICS:
                    v = (r.get(m) or "").strip()
                    val = float(v) if v else None
                    if val is not None and not 1 <= val <= 5:
                        raise ValueError(f"Điểm ngoài thang 1-5 trong {path}: {r}")
                    row[m] = val
                out.append(row)
    return out


def ci95(rater_means: list[float]) -> float:
    """Nửa độ rộng khoảng tin cậy 95% (Student-t, n = số người chấm)."""
    from scipy import stats

    n = len(rater_means)
    if n < 2:
        return 0.0
    return float(stats.t.ppf(0.975, n - 1) * np.std(rater_means, ddof=1) / np.sqrt(n))


def aggregate(out_dir: str) -> dict[str, dict[str, dict[str, float]]]:
    """-> {metric: {system: {average, ci95, min, max, n_ratings, n_raters}}}"""
    scores: dict = {m: defaultdict(lambda: defaultdict(list)) for m in METRICS}
    for r in read_ratings(out_dir):
        for m in METRICS:
            if r[m] is not None:
                scores[m][r["system"]][r["rater"]].append(r[m])
    result: dict = {}
    for m in METRICS:
        result[m] = {}
        for sysname, per_rater in scores[m].items():
            allv = [v for vs in per_rater.values() for v in vs]
            rater_means = [float(np.mean(vs)) for vs in per_rater.values()]
            result[m][sysname] = {"average": float(np.mean(allv)), "ci95": ci95(rater_means),
                                  "min": float(np.min(rater_means)), "max": float(np.max(rater_means)),
                                  "n_ratings": len(allv), "n_raters": len(rater_means)}
    return result


def krippendorff_alpha(out_dir: str, metric: str = "mos") -> float | None:
    """Krippendorff's alpha, thang đo khoảng. Đơn vị = một đoạn âm thanh (item), người mã hóa = người chấm."""
    units: dict = defaultdict(list)
    for r in read_ratings(out_dir):
        if r[metric] is not None:
            units[r["item"]].append(r[metric])
    vals = [np.asarray(v, dtype=float) for v in units.values() if len(v) >= 2]  # chỉ đơn vị ghép cặp được
    if not vals:
        return None
    n = sum(len(v) for v in vals)

    def sq_diff_sum(v: np.ndarray) -> float:  # tổng (v_i - v_j)^2 trên mọi cặp có thứ tự i != j
        return float(2 * (len(v) * np.sum(v ** 2) - np.sum(v) ** 2))

    d_o = sum(sq_diff_sum(v) / (len(v) - 1) for v in vals) / n
    d_e = sq_diff_sum(np.concatenate(vals)) / (n * (n - 1))
    return None if d_e == 0 else float(1 - d_o / d_e)


def wilcoxon_tests(out_dir: str, ref: str, metric: str = "mos") -> dict[str, dict[str, float]]:
    """Wilcoxon signed-rank theo cặp: hệ thống `ref` so với từng hệ thống khác, ghép theo câu."""
    from scipy import stats

    per: dict = defaultdict(lambda: defaultdict(list))
    for r in read_ratings(out_dir):
        if r[metric] is not None:
            per[r["system"]][r["utt_id"]].append(r[metric])
    if ref not in per:
        return {}
    out = {}
    for other in per:
        if other == ref:
            continue
        utts = sorted(set(per[ref]) & set(per[other]))
        a = np.array([np.mean(per[ref][u]) for u in utts])
        b = np.array([np.mean(per[other][u]) for u in utts])
        if len(utts) == 0 or np.allclose(a, b):
            out[other] = {"n": len(utts), "W": None, "p": None}
            continue
        res = stats.wilcoxon(a, b)
        out[other] = {"n": len(utts), "W": float(res.statistic), "p": float(res.pvalue)}
    return out
