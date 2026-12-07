"""Tạo bộ dữ liệu NHỎ để chạy thử (không phải dữ liệu luận văn).

Trên macOS dùng giọng tiếng Việt "Linh" của lệnh `say`; mỗi "cảm xúc" chỉ được mô phỏng bằng
tốc độ đọc khác nhau. Nếu không có `say`, sinh tín hiệu tổng hợp (sóng sin + nhiễu).
Định dạng đầu ra giống hệt định dạng dữ liệu thật mà pipeline yêu cầu:
    <out>/wavs/<id>.wav, <out>/metadata.csv (<id>|<văn bản>|<cảm xúc>)
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

SENTENCES = [
    "Xin chào, hôm nay trời rất đẹp.",
    "Tôi đang học tổng hợp giọng nói tiếng Việt.",
    "Bạn có khỏe không?",
    "Chúng ta sẽ gặp nhau lúc 9 giờ sáng mai.",
    "Giá vé đã tăng 15% so với năm 2023.",
    "Thật bất ngờ, anh ấy đã trở về!",
    "Tôi rất buồn khi nghe tin đó.",
    "Đừng làm như vậy nữa, tôi không chịu nổi!",
    "Hà Nội là thủ đô của Việt Nam.",
    "Mô hình học sâu cần nhiều dữ liệu để huấn luyện.",
    "Cảm ơn bạn đã lắng nghe.",
    "Hôm qua tôi đi chợ mua rau và cá.",
    "Tiếng Việt có sáu thanh điệu khác nhau.",
    "Trời ơi, sao lại thế này?",
    "Con mèo đang ngủ trên ghế sofa.",
    "Chúc mừng sinh nhật, chúc bạn luôn vui vẻ!",
    "Xe buýt số 32 sắp đến bến.",
    "Tôi không đồng ý với ý kiến của anh.",
    "Mùa thu ở Hà Nội thật lãng mạn.",
    "Vui lòng giữ trật tự trong phòng học.",
    "Ngày 12/3/2024 là một ngày đáng nhớ.",
    "Cô ấy cười rất tươi khi nhận quà.",
    "Mọi người hãy cẩn thận khi qua đường.",
    "Bài toán này khó hơn tôi nghĩ.",
    "Tôi thật sự giận dữ vì sự chậm trễ này!",
    "Bầu trời đêm nay đầy sao.",
    "Anh ấy đã hoàn thành luận văn thạc sĩ.",
    "Âm thanh được lấy mẫu ở tần số 22050 hertz.",
    "Đây là một câu thử nghiệm ngắn.",
    "Chúng tôi sẽ đánh giá bằng chỉ số MOS.",
    "Thời tiết hôm nay khá oi bức.",
    "Hẹn gặp lại bạn vào tuần sau nhé.",
]
EMOTIONS = ["neutral", "happy", "sad", "angry", "surprise"]
RATE = {"neutral": 175, "happy": 200, "sad": 140, "angry": 230, "surprise": 210}

COMMERCIAL_TEXTS = [
    "Hôm nay là thứ hai.",
    "Tôi thích đọc sách vào buổi tối.",
    "Cửa hàng mở cửa từ 8 giờ.",
    "Bạn muốn uống trà hay cà phê?",
]


def has_linh() -> bool:
    if shutil.which("say") is None:
        return False
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    return any(line.startswith("Linh") for line in out.splitlines())


def synth_say(text: str, rate: int, path: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        aiff = os.path.join(td, "x.aiff")
        subprocess.run(["say", "-v", "Linh", "-r", str(rate), "-o", aiff, text], check=True)
        wav, sr = sf.read(aiff, dtype="float32")
        sf.write(path, wav, sr, subtype="PCM_16")


def synth_fake(text: str, rate: int, path: str, sr: int = 22050) -> None:
    rng = np.random.default_rng(abs(hash(text)) % 2**32)
    dur = max(1.0, len(text) / 12 * 175 / rate)
    t = np.arange(int(dur * sr)) / sr
    f0 = 120 + 40 * np.sin(2 * np.pi * 0.7 * t)
    wav = 0.3 * np.sin(2 * np.pi * np.cumsum(f0) / sr) + 0.02 * rng.standard_normal(len(t))
    sf.write(path, wav.astype(np.float32), sr, subtype="PCM_16")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_demo/raw")
    ap.add_argument("--n", type=int, default=len(SENTENCES))
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "wavs"), exist_ok=True)
    use_say = has_linh()
    fn = synth_say if use_say else synth_fake
    print(f"Nguồn âm thanh: {'macOS say -v Linh' if use_say else 'tín hiệu tổng hợp'}", file=sys.stderr)
    with open(os.path.join(args.out, "metadata.csv"), "w", encoding="utf-8") as f:
        for i, text in enumerate(SENTENCES[: args.n]):
            emo = EMOTIONS[i % len(EMOTIONS)]
            fid = f"utt{i:04d}"
            fn(text, RATE[emo], os.path.join(args.out, "wavs", f"{fid}.wav"))
            f.write(f"{fid}|{text}|{emo}\n")
    # văn bản cho thí nghiệm so sánh hệ thống thương mại (Mục 4.7)
    with open(os.path.join(os.path.dirname(args.out.rstrip("/")), "commercial_texts.csv"), "w",
              encoding="utf-8") as f:
        for i, t in enumerate(COMMERCIAL_TEXTS):
            f.write(f"c{i:03d}|{t}\n")
    print(f"Đã tạo {min(args.n, len(SENTENCES))} mẫu tại {args.out}", file=sys.stderr)
