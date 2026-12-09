"""Minimal tokenizer and tensor helpers for pretrained HuggingFace VITS inference."""

from __future__ import annotations

import os
import random

import jieba
from pypinyin import Style, lazy_pinyin
import torch
from torch.nn.utils.rnn import pad_sequence


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def exists(v) -> bool:
    return v is not None


def default(v, d):
    return v if exists(v) else d


def lens_to_mask(t: torch.Tensor, length: int | None = None) -> torch.Tensor:
    if not exists(length):
        length = int(t.amax().item())
    seq = torch.arange(length, device=t.device)
    return seq[None, :] < t[:, None]


def mask_from_start_end_indices(seq_len: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    max_seq_len = int(seq_len.max().item())
    seq = torch.arange(max_seq_len, device=start.device).long()
    return (seq[None, :] >= start[:, None]) & (seq[None, :] < end[:, None])


def mask_from_frac_lengths(seq_len: torch.Tensor, frac_lengths: torch.Tensor) -> torch.Tensor:
    lengths = (frac_lengths * seq_len).long()
    max_start = seq_len - lengths
    rand = torch.rand_like(frac_lengths)
    start = (max_start * rand).long().clamp(min=0)
    end = start + lengths
    return mask_from_start_end_indices(seq_len, start, end)


def list_str_to_tensor(text: list[str], padding_value: int = -1) -> torch.Tensor:
    list_tensors = [torch.tensor([*bytes(t, "UTF-8")]) for t in text]
    return pad_sequence(list_tensors, padding_value=padding_value, batch_first=True)


def list_str_to_idx(
    text: list[str] | list[list[str]],
    vocab_char_map: dict[str, int],
    padding_value: int = -1,
) -> torch.Tensor:
    list_idx_tensors = [torch.tensor([vocab_char_map.get(c, 0) for c in t]) for t in text]
    return pad_sequence(list_idx_tensors, padding_value=padding_value, batch_first=True)


def get_tokenizer(vocab_path: str) -> tuple[dict[str, int], int]:
    with open(vocab_path, encoding="utf-8") as f:
        vocab_char_map = {line.rstrip("\r\n"): i for i, line in enumerate(f)}
    return vocab_char_map, len(vocab_char_map)


def tokenize_text(text_list: list[str], polyphone: bool = True) -> list[list[str]]:
    if jieba.dt.initialized is False:
        jieba.default_logger.setLevel(50)
        jieba.initialize()

    final_text_list: list[list[str]] = []
    custom_trans = str.maketrans({";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"})

    def _is_cjk(c: str) -> bool:
        return "\u3100" <= c <= "\u9fff"

    for text in text_list:
        char_list: list[str] = []
        text = text.translate(custom_trans)
        for seg in jieba.cut(text):
            seg_byte_len = len(bytes(seg, "UTF-8"))
            if seg_byte_len == len(seg):
                if char_list and seg_byte_len > 1 and char_list[-1] not in " :'\"":
                    char_list.append(" ")
                char_list.extend(seg)
            elif polyphone and seg_byte_len == 3 * len(seg):
                seg_ = lazy_pinyin(seg, style=Style.TONE3, tone_sandhi=True)
                for i, c in enumerate(seg):
                    if _is_cjk(c):
                        char_list.append(" ")
                    char_list.append(seg_[i])
            else:
                for c in seg:
                    if ord(c) < 256:
                        char_list.extend(c)
                    elif _is_cjk(c):
                        char_list.append(" ")
                        char_list.extend(lazy_pinyin(c, style=Style.TONE3, tone_sandhi=True))
                    else:
                        char_list.append(c)
        final_text_list.append(char_list)

    return final_text_list
