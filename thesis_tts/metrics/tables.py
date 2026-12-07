"""In bảng kết quả theo đúng định dạng Bảng 4.1-4.9 của luận văn (Markdown + LaTeX)."""
from __future__ import annotations

HEADERS = {
    "mos": ["Model", "Average MOS", "95% CI", "Min MOS", "Max MOS"],
    "robustness": ["Model", "Average Robustness", "95% CI", "Min Robustness", "Max Robustness"],
    "wer": ["Model", "Average WER"],
    "rmse": ["Model", "F0 RMSE (Hz)", "Mel RMSE (dB)", "V/UV Error (%)"],
}
TITLES = {
    "mos": "Bảng đánh giá các mô hình TTS theo chỉ số MOS.",
    "wer": "Bảng đánh giá các mô hình TTS theo chỉ số WER.",
    "robustness": "Bảng đánh giá các mô hình TTS theo chỉ số Robustness.",
    "rmse": "Bảng đánh giá các mô hình TTS theo chỉ số RMSE so với giọng gốc.",
}
LOWER_IS_BETTER = {"wer", "rmse"}


def _fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def build_rows(metric: str, systems: list[str], names: dict[str, str], listening: dict | None,
               wer: dict | None, rmse: dict | None = None) -> list[list[str]]:
    rows = []
    for s in systems:
        name = names.get(s, s)
        if metric == "rmse":
            st = (rmse or {}).get(s, {})
            rows.append([name, _fmt(st.get("f0_rmse")), _fmt(st.get("mel_rmse")), _fmt(st.get("vuv_error"))])
        elif metric == "wer":
            v = (wer or {}).get(s, {}).get("average_wer")
            rows.append([name, _fmt(v)])
        elif metric in ("mos", "robustness"):  # Bảng 4.1, 4.3, 4.5, 4.7, 4.8: kèm khoảng tin cậy 95% (Student-t)
            st = (listening or {}).get(metric, {}).get(s, {})
            ci = st.get("ci95")
            rows.append([name, _fmt(st.get("average")), "-" if ci is None else f"±{ci:.2f}",
                         _fmt(st.get("min")), _fmt(st.get("max"))])
    return rows


def best_index(metric: str, rows: list[list[str]], systems: list[str]) -> int | None:
    """Hệ thống tốt nhất (không tính Ground Truth) được in đậm như Bảng 4.1."""
    cand = [(i, float(r[1])) for i, r in enumerate(rows) if r[1] != "-" and systems[i] != "ground_truth"]
    if not cand:
        return None
    return (min if metric in LOWER_IS_BETTER else max)(cand, key=lambda x: x[1])[0]


def to_markdown(table_id: str, metric: str, rows: list[list[str]], bold: int | None) -> str:
    h = HEADERS[metric]
    lines = ["| " + " | ".join(h) + " |", "|" + "|".join(["---"] + ["---:"] * (len(h) - 1)) + "|"]
    for i, r in enumerate(rows):
        cells = list(r)
        if bold is not None and i == bold:
            cells[1] = f"**{cells[1]}**"
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"Bảng {table_id}: {TITLES[metric]}")
    return "\n".join(lines)


def to_latex(table_id: str, metric: str, rows: list[list[str]], bold: int | None) -> str:
    h = HEADERS[metric]
    cols = "|l|" + "c|" * (len(h) - 1)
    out = ["\\begin{table}[h]", "\\centering", f"\\begin{{tabular}}{{{cols}}}", "\\hline",
           " & ".join(f"\\textbf{{{x}}}" for x in (c.replace("%", "\\%") for c in h)) + " \\\\", "\\hline"]
    for i, r in enumerate(rows):
        cells = [c.replace("±", "$\\pm$").replace("%", "\\%") for c in r]
        if bold is not None and i == bold:
            cells[1] = f"\\textbf{{{cells[1]}}}"
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\hline", "\\end{tabular}", f"\\caption{{{TITLES[metric]}}}", f"\\label{{tab:{table_id}}}",
            "\\end{table}"]
    return "\n".join(out)
