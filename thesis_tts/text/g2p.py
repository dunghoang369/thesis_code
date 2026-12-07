"""Chuyển văn bản tiếng Việt thành phiên âm ngữ âm (Mục 4.3, Hình 4.4).

Mỗi âm tiết được tách thành: phụ âm đầu + nguyên âm + âm cuối + thanh điệu,
đúng theo các thành phần trong Hình 4.4, bằng một bộ quy tắc ngữ âm tất định với ký hiệu
gần IPA (Mục 4.3: "bộ quy tắc ngữ âm được định nghĩa sẵn"). Ranh giới từ là token "#".

Ví dụ:  "tiếng việt" -> t iə ŋ T5 # v iə t T6
"""
from __future__ import annotations

import unicodedata

# Dấu thanh dạng combining (NFD) -> số thanh: 1 ngang, 2 huyền, 3 ngã, 4 hỏi, 5 sắc, 6 nặng
TONE_MARKS = {"̀": 2, "̃": 3, "̉": 4, "́": 5, "̣": 6}

# Phụ âm đầu (ưu tiên khớp dài nhất) -> ký hiệu ngữ âm
ONSETS = {
    "ngh": "ŋ", "ng": "ŋ", "gh": "ɣ", "nh": "ɲ", "ch": "c", "tr": "ʈ", "th": "tʰ",
    "ph": "f", "kh": "x", "gi": "z", "qu": "kw", "b": "ɓ", "c": "k", "k": "k",
    "d": "z", "đ": "ɗ", "g": "ɣ", "h": "h", "l": "l", "m": "m", "n": "n", "p": "p",
    "r": "r", "s": "s", "t": "t", "v": "v", "x": "s",
}
ONSET_KEYS = sorted(ONSETS, key=len, reverse=True)

# Âm cuối (phụ âm)
CODAS = {"ng": "ŋ", "nh": "ɲ", "ch": "k", "c": "k", "m": "m", "n": "n", "p": "p", "t": "t"}
CODA_KEYS = sorted(CODAS, key=len, reverse=True)

# Nhóm nguyên âm (khớp dài nhất) -> ký hiệu
NUCLEI = {
    "uyê": "wiə", "ươ": "ɯə", "ưa": "ɯə", "iê": "iə", "yê": "iə", "ia": "iə", "ya": "iə",
    "uô": "uə", "ua": "uə", "oo": "ɔː", "ôô": "oː",
    "oa": "wa", "oă": "wă", "oe": "wɛ", "uê": "we", "uy": "wi", "uâ": "wə̆",
    "ai": "aj", "ay": "ăj", "ây": "ə̆j", "ao": "aw", "au": "ăw", "âu": "ə̆w", "eo": "ɛw",
    "êu": "ew", "iu": "iw", "oi": "ɔj", "ôi": "oj", "ơi": "əj", "ui": "uj", "ưi": "ɯj",
    "ưu": "ɯw", "ươi": "ɯəj", "ươu": "ɯəw", "iêu": "iəw", "yêu": "iəw", "uôi": "uəj",
    "oai": "waj", "oay": "wăj", "uây": "wə̆j", "oeo": "wɛw", "uya": "wiə",
    "a": "a", "ă": "ă", "â": "ə̆", "e": "ɛ", "ê": "e", "i": "i", "y": "i", "o": "ɔ",
    "ô": "o", "ơ": "ə", "u": "u", "ư": "ɯ",
}
NUCLEUS_KEYS = sorted(NUCLEI, key=len, reverse=True)

PUNCT = [",", ".", "!", "?"]
SPECIALS = ["_", "#", "^"]  # pad, ranh giới từ, ký hiệu chưa biết
TONES = [f"T{i}" for i in range(1, 7)]
LATIN = list("abcdefghijklmnopqrstuvwxyz")


def _build_symbols() -> list[str]:
    syms = list(SPECIALS) + PUNCT + TONES
    for v in list(ONSETS.values()) + list(CODAS.values()) + list(NUCLEI.values()):
        if v not in syms:
            syms.append(v)
    for ch in LATIN:
        tok = f"<{ch}>"
        syms.append(tok)
    return syms


SYMBOLS = _build_symbols()
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
PAD_ID = SYMBOL_TO_ID["_"]


def _split_tone(syllable: str) -> tuple[str, int]:
    tone = 1
    out = []
    for ch in unicodedata.normalize("NFD", syllable):
        if ch in TONE_MARKS:
            tone = TONE_MARKS[ch]
        else:
            out.append(ch)
    return unicodedata.normalize("NFC", "".join(out)), tone


def syllable_to_phonemes(syllable: str) -> list[str]:
    base, tone = _split_tone(syllable)
    if not base:
        return []
    rest = base
    onset = None
    for k in ONSET_KEYS:
        if rest.startswith(k):
            # "gi" + không nguyên âm (vd "gì") -> phụ âm z + nguyên âm i
            if k == "gi" and (len(rest) == 2 or rest[2] not in "aăâeêioôơuưy"):
                onset, rest = "z", rest[1:]
            # "qu" phải đi kèm nguyên âm
            elif k == "qu" and len(rest) == 2:
                continue
            else:
                onset, rest = ONSETS[k], rest[len(k):]
            break
    coda = None
    for k in CODA_KEYS:
        if rest.endswith(k) and len(rest) > len(k):
            coda, rest = CODAS[k], rest[: -len(k)]
            break
    phones: list[str] = []
    if onset:
        phones.append(onset)
    i = 0
    while i < len(rest):
        for k in NUCLEUS_KEYS:
            if rest.startswith(k, i):
                phones.append(NUCLEI[k])
                i += len(k)
                break
        else:
            ch = rest[i]
            phones.append(f"<{ch}>" if f"<{ch}>" in SYMBOL_TO_ID else "^")
            i += 1
    if coda:
        phones.append(coda)
    phones.append(f"T{tone}")
    return phones


def text_to_phonemes(normalized_text: str) -> list[str]:
    """Văn bản đã chuẩn hóa -> danh sách token ngữ âm."""
    tokens: list[str] = []
    for word in normalized_text.split():
        punct = []
        while word and word[-1] in PUNCT:
            punct.insert(0, word[-1])
            word = word[:-1]
        if word:
            if tokens:
                tokens.append("#")
            tokens.extend(syllable_to_phonemes(word))
        tokens.extend(punct)
    return tokens


def phonemes_to_ids(phonemes: list[str], add_blank: bool = False) -> list[int]:
    ids = [SYMBOL_TO_ID.get(p, SYMBOL_TO_ID["^"]) for p in phonemes]
    if add_blank:  # VITS chèn blank token (pad) giữa các phoneme
        out = [PAD_ID] * (len(ids) * 2 + 1)
        out[1::2] = ids
        return out
    return ids
