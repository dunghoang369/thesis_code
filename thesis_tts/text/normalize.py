"""Chuẩn hóa văn bản tiếng Việt (Mục 4.3, Hình 4.3 của luận văn).

Các bước: loại bỏ/khai triển từ viết tắt, loại bỏ ký hiệu đặc biệt, chuyển đổi số
thành chữ, chuẩn hóa dấu câu và đồng nhất định dạng (chữ thường, Unicode NFC, khoảng trắng).

Các bảng viết tắt/ký hiệu dưới đây có thể mở rộng theo dữ liệu.
"""
from __future__ import annotations

import re
import unicodedata

# Bảng viết tắt (mở rộng tùy dữ liệu).
ABBREVIATIONS = {
    "tp.": "thành phố",
    "tp": "thành phố",
    "hcm": "hồ chí minh",
    "hn": "hà nội",
    "v.v.": "vân vân",
    "v.v": "vân vân",
    "vv": "vân vân",
    "ko": "không",
    "k": "không",
    "đc": "được",
    "dc": "được",
    "ng": "người",
    "sđt": "số điện thoại",
    "đt": "điện thoại",
    "ubnd": "ủy ban nhân dân",
    "thpt": "trung học phổ thông",
    "gs": "giáo sư",
    "ts": "tiến sĩ",
    "ths": "thạc sĩ",
    "pgs": "phó giáo sư",
    "km": "ki lô mét",
    "kg": "ki lô gam",
    "cm": "xen ti mét",
    "mm": "mi li mét",
}

SYMBOLS = {
    "%": " phần trăm ",
    "&": " và ",
    "+": " cộng ",
    "=": " bằng ",
    "@": " a còng ",
    "$": " đô la ",
    "°c": " độ xê ",
    "°": " độ ",
}

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
SCALES = ["", "nghìn", "triệu", "tỷ"]

PUNCT_KEEP = ",.!?"


def _read_triple(n: int, full: bool) -> str:
    """Đọc số 0..999. `full`=True nghĩa là có nhóm đứng trước (phải đọc "không trăm")."""
    hundreds, rest = divmod(n, 100)
    tens, units = divmod(rest, 10)
    words: list[str] = []
    if hundreds > 0 or full:
        words += [DIGITS[hundreds], "trăm"]
    if tens == 0:
        if units > 0:
            if hundreds > 0 or full:
                words.append("linh")
            words.append(DIGITS[units])
    elif tens == 1:
        words.append("mười")
        if units == 5:
            words.append("lăm")
        elif units > 0:
            words.append(DIGITS[units])
    else:
        words += [DIGITS[tens], "mươi"]
        if units == 1:
            words.append("mốt")
        elif units == 4:
            words.append("tư")
        elif units == 5:
            words.append("lăm")
        elif units > 0:
            words.append(DIGITS[units])
    return " ".join(words)


def number_to_words(n: int) -> str:
    if n == 0:
        return "không"
    if n < 0:
        return "âm " + number_to_words(-n)
    groups = []
    while n > 0:
        n, r = divmod(n, 1000)
        groups.append(r)
    if len(groups) > len(SCALES):  # số quá lớn: đọc từng chữ số
        return " ".join(DIGITS[int(d)] for d in str(sum(g * 1000**i for i, g in enumerate(groups))))
    words = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        has_higher = i < len(groups) - 1
        words.append(_read_triple(g, full=has_higher))
        if SCALES[i]:
            words.append(SCALES[i])
    return " ".join(words)


def _expand_number_token(m: re.Match) -> str:
    tok = m.group(0)
    # Số thập phân kiểu Việt Nam: 3,5 -> ba phẩy năm ; số có dấu chấm phân cách nghìn: 1.000.000
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", tok):
        return " " + number_to_words(int(tok.replace(".", ""))) + " "
    if "," in tok:
        a, b = tok.split(",", 1)
        return " " + number_to_words(int(a)) + " phẩy " + " ".join(DIGITS[int(d)] for d in b) + " "
    if len(tok) > 12 or (len(tok) > 1 and tok.startswith("0")):  # số điện thoại, mã số...
        return " " + " ".join(DIGITS[int(d)] for d in tok) + " "
    return " " + number_to_words(int(tok)) + " "


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower().strip()
    # Ngày tháng dd/mm/yyyy
    text = re.sub(
        r"(?:ngày\s+)?\b(\d{1,2})/(\d{1,2})/(\d{4})\b",
        lambda m: f" ngày {number_to_words(int(m.group(1)))} tháng {number_to_words(int(m.group(2)))} năm {number_to_words(int(m.group(3)))} ",
        text,
    )
    for sym, rep in SYMBOLS.items():
        text = text.replace(sym, rep)
    text = re.sub(r"\d+(?:[.,]\d+)*", _expand_number_token, text)
    # Viết tắt (so khớp theo từ)
    tokens = []
    for tok in re.split(r"(\s+)", text):
        key = tok.strip()
        if key in ABBREVIATIONS:
            tok = ABBREVIATIONS[key]
        elif key and key.rstrip(",.!?;:") in ABBREVIATIONS:
            stripped = key.rstrip(",.!?;:")
            tok = ABBREVIATIONS[stripped] + key[len(stripped):]
        tokens.append(tok)
    text = "".join(tokens)
    # Chuẩn hóa dấu câu
    text = re.sub(r"[;:]", ",", text)
    text = re.sub(r"[…]+|\.{2,}", ".", text)
    text = re.sub(r"[\"'“”‘’()\[\]{}<>«»*#~^_|\\/]", " ", text)
    text = re.sub(r"\s*-\s*", " ", text)
    # Loại ký hiệu không phải chữ cái/dấu câu giữ lại
    text = "".join(ch for ch in text if ch.isalpha() or ch.isspace() or ch in PUNCT_KEEP)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"([,.!?])(?=[^\s,.!?])", r"\1 ", text)
    text = re.sub(r"([,.!?])[,.!?]+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_for_wer(text: str) -> str:
    """Chuẩn hóa cho tính WER: như trên nhưng bỏ toàn bộ dấu câu."""
    text = normalize_text(text)
    text = re.sub(r"[,.!?]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
