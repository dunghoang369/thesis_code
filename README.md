# Mã nguồn luận văn: Tổng hợp giọng nói tiếng Việt có cảm xúc với VITS

Mã nguồn hiện thực phương pháp trong luận văn Thạc sĩ của Hoàng Chí Dũng:
huấn luyện và so sánh **Tacotron 2 + HiFi-GAN**, **Glow-TTS + HiFi-GAN**, **VITS** trên dữ liệu tiếng Việt,
và mô hình đề xuất **VITS tích hợp vector embedding cảm xúc** trích xuất bằng Wav2Vec2-Large-Robust
(tinh chỉnh trên MSP-Podcast) qua một tầng hợp nhất (Fusion Module, MLP).

Toàn bộ mô hình được viết lại bằng PyTorch thuần, chạy được trên
CUDA, Apple Silicon (MPS) và CPU.

## Cấu trúc thư mục

```
thesis-code/
├── configs/
│   ├── base.yaml            # tham số âm thanh, dữ liệu, mô hình cảm xúc (Chương 4)
│   ├── vits_emotion.yaml    # VITS + cảm xúc (mô hình đề xuất, Mục 3.7)
│   ├── vits.yaml            # VITS không cảm xúc (Mục 3.5)
│   ├── glowtts.yaml         # Glow-TTS (Mục 3.4)
│   ├── tacotron2.yaml       # Tacotron 2 (Mục 3.3, 4.4)
│   ├── hifigan.yaml         # HiFi-GAN vocoder (Mục 3.3, 3.4)
│   ├── eval.yaml            # thí nghiệm -> hệ thống -> Bảng 4.1-4.9
│   └── demo/eval_demo.yaml
├── thesis_tts/
│   ├── text/normalize.py    # chuẩn hóa văn bản: viết tắt, ký hiệu, số -> chữ, dấu câu
│   ├── text/g2p.py          # chuyển văn bản -> phiên âm (phụ âm đầu, nguyên âm, âm cuối, thanh điệu)
│   ├── audio.py             # đọc/ghi, resample 22050 Hz, cắt lặng, STFT, mel-spectrogram
│   ├── data/prepare.py      # tiền xử lý, lọc, chia train/test (100 mẫu test)
│   ├── data/dataset.py      # Dataset/collate dùng chung
│   ├── models/
│   │   ├── emotion.py       # Wav2Vec2EmotionEncoder, EmotionProjection (1024->192), EmotionFusion (MLP)
│   │   ├── vits.py          # VITS: Text Encoder(+fusion), Posterior Encoder, Flow (+cảm xúc), SDP, Decoder, KL loss
│   │   ├── hifigan.py       # Generator (MRF), Multi-Period & Multi-Scale Discriminators, GAN/FM loss
│   │   ├── glow_tts.py      # Glow-TTS: Text Encoder, Duration Predictor, MAS, Flow decoder
│   │   ├── tacotron2.py     # Tacotron 2: encoder (conv + GRU), location-sensitive attention, decoder, post-net
│   │   ├── attentions.py    # Transformer encoder (relative position attention)
│   │   ├── modules.py       # WaveNet, ResBlock, coupling/spline flows
│   │   ├── monotonic_align.py # Monotonic Alignment Search (numba)
│   │   └── commons.py
│   ├── trainers.py          # vòng lặp huấn luyện cho 4 loại mô hình
│   ├── synthesis.py         # nạp checkpoint cục bộ hoặc HuggingFace & tổng hợp
│   ├── pretrained/          # nạp trọng số pretrained (VITS, Glow-TTS, Tacotron 2) từ HuggingFace Hub
│   └── metrics/
│       ├── wer.py           # WER bằng ASR (mặc định Whisper)
│       ├── rmse.py          # F0 RMSE / Mel RMSE / V/UV error so với giọng gốc (DTW)
│       ├── listening.py     # phiếu nghe mù MOS/Robustness, gộp điểm Average/Min/Max
│       └── tables.py        # in bảng theo định dạng Bảng 4.1-4.9 (Markdown + LaTeX)
├── scripts/
│   ├── make_demo_data.py   # tạo dữ liệu nhỏ cho chạy thử (giọng "Linh" của macOS)
│   ├── prepare_data.py      # bước 1: tiền xử lý
│   ├── extract_emotion.py   # bước 2: trích xuất embedding cảm xúc
│   ├── train.py             # bước 3: huấn luyện
│   ├── synthesize.py        # bước 4: sinh audio cho tập đánh giá
│   ├── evaluate.py          # bước 5: WER, RMSE, phiếu MOS, bảng kết quả
│   ├── compute_rmse.py      # tính RMSE nhanh giữa hai thư mục audio bất kỳ
│   └── run_demo.sh          # chạy toàn bộ pipeline trên dữ liệu nhỏ
├── requirements.txt / pyproject.toml
└── README.md
```

## Cài đặt môi trường

Yêu cầu Python 3.11 (đã kiểm thử với torch 2.8.0 trên macOS 15, Apple Silicon/MPS).

```bash
cd thesis-code
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Trên Mac, nên đặt `export PYTORCH_ENABLE_MPS_FALLBACK=1` (các script đã tự đặt) để op nào MPS chưa hỗ trợ
sẽ chạy trên CPU. Thiết bị chọn tự động theo thứ tự CUDA → MPS → CPU, hoặc đặt `device: cpu` trong config.

## Dữ liệu

Luận văn dùng **Emotional Speech Dataset** (8351 đoạn, một người nói, 5 nhãn cảm xúc) do VLSP cung cấp
theo yêu cầu qua email. Bộ dữ liệu này **không công khai**, nên code không tự tải được. Hãy đặt dữ liệu theo định dạng:

```
data/raw/
├── wavs/
│   ├── 000001.wav           # wav bất kỳ sample rate, mono hoặc stereo
│   └── ...
└── metadata.csv             # mỗi dòng: <file_id>|<văn bản gốc>|<nhãn cảm xúc>
```

Ví dụ `metadata.csv`:

```
000001|Hôm nay trời đẹp quá!|happy
000002|Tôi không muốn nghe thêm nữa.|angry
```

Nhãn hợp lệ: `neutral, happy, sad, angry, surprise` (đổi trong `configs/base.yaml` → `data.emotions`).

**Bộ dữ liệu cảm xúc tự xây** (khoảng 2.5 giờ, nhãn neutral/angry, nhiều người nói, thu thập từ YouTube,
phim và TikTok — Mục 4.2) **không** đặt vào `data/raw/`. Bộ này không dùng để huấn luyện TTS và không vào
tập kiểm tra; nó chỉ được dùng để bổ sung embedding cảm xúc khi tính centroid cho nhãn neutral/angry.
Đặt nó ở thư mục riêng cùng định dạng (`wavs/` + `metadata.csv`), ví dụ `data/raw_extra/`, rồi khai báo ở
`configs/base.yaml` → `emotion.extra_dirs` (nhãn được gộp: `emotion.extra_labels`, mặc định `[neutral, angry]`).
Các nội dung gốc thuộc bản quyền của chủ sở hữu; chỉ dùng cho nghiên cứu phi thương mại, không phân phối lại.

Mô hình pretrained công khai được tải tự động từ HuggingFace khi chạy:
- `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (~661 MB): Wav2Vec2-Large-Robust tinh chỉnh trên MSP-Podcast v1.7.
  **Giấy phép CC BY-NC-SA 4.0** (chỉ dùng phi thương mại).
- `openai/whisper-large-v3-turbo` (~1.6 GB): ASR để tính WER.

## Chạy toàn bộ pipeline

```bash
# 1. Tiền xử lý: chuẩn hóa văn bản, phiên âm, resample 22050 Hz, cắt lặng, chia 100 mẫu test
.venv/bin/python scripts/prepare_data.py --config configs/base.yaml

# 2. Trích xuất embedding cảm xúc 1024 chiều (+ centroid theo nhãn)
.venv/bin/python scripts/extract_emotion.py --config configs/vits_emotion.yaml \
    -o "emotion.extra_dirs=[data/raw_extra]"   # bỏ dòng này nếu không dùng bộ dữ liệu tự xây
# -> data/processed/emotion_centroids.npz (+ emotion_centroids.json: số mẫu mỗi nhãn theo từng nguồn)

# 3. Huấn luyện (mỗi lệnh độc lập, tự tiếp tục từ checkpoint mới nhất trong exp_dir)
.venv/bin/python scripts/train.py --config configs/vits_emotion.yaml
.venv/bin/python scripts/train.py --config configs/vits.yaml
.venv/bin/python scripts/train.py --config configs/hifigan.yaml
.venv/bin/python scripts/train.py --config configs/glowtts.yaml
.venv/bin/python scripts/train.py --config configs/tacotron2.yaml
```

Ghi đè tham số bất kỳ bằng `-o`, ví dụ `-o train.batch_size=8 -o train.max_steps=1000 -o device=cpu`.
Checkpoint lưu ở `exp/<mô hình>/ckpt_XXXXXXXX.pt`, log ở `exp/<mô hình>/train.log`, mẫu audio ở `exp/<mô hình>/samples/`.

```bash
# 4. Sinh audio cho tập test
.venv/bin/python scripts/synthesize.py --system ground_truth --ground_truth
.venv/bin/python scripts/synthesize.py --system vits --acoustic_ckpt exp/vits
.venv/bin/python scripts/synthesize.py --system vits_emotion --acoustic_ckpt exp/vits_emotion
.venv/bin/python scripts/synthesize.py --system glowtts_hifigan --acoustic_ckpt exp/glowtts --vocoder_ckpt exp/hifigan
.venv/bin/python scripts/synthesize.py --system tacotron2_hifigan --acoustic_ckpt exp/tacotron2 --vocoder_ckpt exp/hifigan
# Mục 4.7: 100 câu văn bản ngắn tự xây dựng, file data/commercial_texts.csv dạng <id>|<văn bản>
.venv/bin/python scripts/synthesize.py --system vits --acoustic_ckpt exp/vits --texts data/commercial_texts.csv
# Câu tùy ý với cảm xúc chỉ định
.venv/bin/python scripts/synthesize.py --system demo --acoustic_ckpt exp/vits_emotion --text "Tôi rất vui!" --emotion happy
```

### Chạy bằng trọng số pretrained trên HuggingFace

Nếu không huấn luyện lại từ đầu, người dùng chỉ cần cài đặt môi trường của repo này (`uv pip install --python .venv/bin/python -r requirements.txt`) rồi chạy trực tiếp `scripts/synthesize.py` với các repo trọng số công khai trên HuggingFace (mỗi repo đã kèm sẵn 5 mẫu cảm xúc `neutral`, `happy`, `sad`, `angry`, `surprise`):

- **VITS Emotion**: `dunghoang300699/VITS-emotion` (`vits_emotion_300k.pt`, `vits_emotion_100k.pt`)
- **Glow-TTS + HiFi-GAN**: `dunghoang300699/Glow-TTS`
- **Tacotron 2 + HiFi-GAN**: `dunghoang300699/Tacotron2`

```bash
# 1. Tổng hợp một câu với VITS Emotion (mặc định variant 300k)
.venv/bin/python scripts/synthesize.py \
  --system demo_vits \
  --hf_repo dunghoang300699/VITS-emotion \
  --text "Tôi rất vui hôm nay!" \
  --emotion happy
# -> Kết quả lưu tại: synth/demo_vits/sample.wav

# 2. Tổng hợp với hai mô hình cơ sở Glow-TTS và Tacotron 2
.venv/bin/python scripts/synthesize.py \
  --system demo_glowtts \
  --hf_repo dunghoang300699/Glow-TTS \
  --text "Hôm nay trời đẹp quá." \
  --emotion neutral \
  --sample_rate 22050

.venv/bin/python scripts/synthesize.py \
  --system demo_tacotron2 \
  --hf_repo dunghoang300699/Tacotron2 \
  --text "Hôm nay trời đẹp quá." \
  --emotion neutral \
  --sample_rate 22050

# 3. Tổng hợp danh sách câu từ file CSV (<id>|<văn bản>|<cảm xúc>)
.venv/bin/python scripts/synthesize.py \
  --system vits_emotion \
  --hf_repo dunghoang300699/VITS-emotion \
  --texts data/commercial_texts.csv \
  --sample_rate 22050

# 4. Dùng biến thể 100k của VITS Emotion hoặc chỉnh tốc độ đọc
.venv/bin/python scripts/synthesize.py \
  --system demo_vits_100k \
  --hf_repo dunghoang300699/VITS-emotion \
  --hf_variant 100k \
  --text "Hôm nay trời đẹp quá." \
  --emotion neutral \
  --length_scale 1.0
```

Hoặc gọi trực tiếp từ Python qua `Synthesizer` (tự nhận diện mô hình theo `hf_repo`):

```python
from thesis_tts.audio import save_wav
from thesis_tts.synthesis import Synthesizer

synth = Synthesizer(hf_repo="dunghoang300699/VITS-emotion", output_sample_rate=22050)
wav = synth("Tôi rất vui hôm nay!", emotion="happy", length_scale=1.0)
save_wav("synth/demo_vits/sample.wav", wav, synth.cfg.audio.sample_rate)
```

Audio của FPT, Viettel, Vbee (Mục 4.7-4.8) phải tự sinh qua API của các hãng, rồi đặt vào
`synth/fpt/<id>.wav`, `synth/viettel/<id>.wav`, `synth/vbee/<id>.wav` (cùng `id` với file văn bản).
Hệ thống nào chưa có audio sẽ được bỏ qua và hiện `-` trong bảng.

```bash
# 5. Đánh giá
.venv/bin/python scripts/evaluate.py wer    --eval_config configs/eval.yaml   # WER -> Bảng 4.2, 4.6
.venv/bin/python scripts/evaluate.py rmse   --eval_config configs/eval.yaml   # RMSE -> Bảng 4.4, 4.9
.venv/bin/python scripts/evaluate.py sheets --eval_config configs/eval.yaml   # tạo phiếu nghe mù
# -> gửi thư mục results/listening/<thí nghiệm>/ cho 10 người chấm; mỗi người điền cột mos, robustness (1-5)
#    trong ratings_raterXX.csv (file audio đã đổi tên ngẫu nhiên, key.csv giữ ánh xạ)
#    Vòng cảm xúc (emotion_round: true): phiếu có thêm cột cam_xuc_muc_tieu, HUONG_DAN.txt ghi quy ước
#    "đọc tốt nhưng không thể hiện cảm xúc mục tiêu thì tối đa 3 điểm" (Mục 4.8)
.venv/bin/python scripts/evaluate.py report --eval_config configs/eval.yaml   # in Bảng 4.1-4.9
```

So nhanh hai thư mục audio bất kỳ (ghép theo tên file), không cần config:

```bash
.venv/bin/python scripts/compute_rmse.py --ref_dir synth/ground_truth --syn_dir synth/vits synth/vits_emotion --out results/rmse_custom.csv
```

### Chỉ số RMSE (Mục 4.5)

So sánh audio tổng hợp với audio gốc của **cùng câu** trong test set, càng thấp càng tốt:

| Cột | Ý nghĩa |
|---|---|
| F0 RMSE (Hz) | sai số cao độ trên các khung cả hai bên đều hữu thanh, phản ánh độ chính xác thanh điệu |
| Mel RMSE (dB) | sai số phổ log-mel 80 dải (cùng tham số Mục 4.4) |
| V/UV Error (%) | tỉ lệ khung đoán sai hữu thanh/vô thanh |

Hai câu có độ dài khác nhau nên được căn chỉnh khung bằng DTW trên MFCC (bỏ c0). F0 lấy bằng pYIN
50-600 Hz (`--f0_min/--f0_max` để đổi, ví dụ 70-400 cho giọng nam). Số trong bảng là trung bình theo câu.
`results/rmse/<thí nghiệm>__<hệ thống>.csv` có số liệu từng câu, `rmse_summary.json` có thêm độ lệch chuẩn.
Lưu ý: RMSE cần giọng gốc của cùng người nói, nên không áp dụng cho thí nghiệm `commercial`; trong
thí nghiệm `emotion`, FPT/Viettel/Vbee là giọng khác nên F0 RMSE của họ cao một phần do khác người
nói, chỉ nên so VITS với VITS. Muốn bỏ các dòng đó, xóa chúng khỏi `systems` hoặc bỏ `rmse` khỏi `tables`.

Kết quả: `results/tables.md` (Markdown), `results/tables.tex` (LaTeX), `results/stats.json`,
`results/wer/<thí nghiệm>__<hệ thống>.csv` (văn bản ASR từng câu).

## Chạy thử (demo, đã chạy thành công trên Mac M-series, MPS)

```bash
bash scripts/run_demo.sh                 # Wav2Vec2 nhỏ ngẫu nhiên, khoảng 5 phút
REAL_W2V=1 bash scripts/run_demo.sh      # dùng Wav2Vec2-Large-Robust thật (tải ~661 MB)
SKIP_WER=1 bash scripts/run_demo.sh      # bỏ bước ASR Whisper
STEPS=20 bash scripts/run_demo.sh        # số bước train mỗi mô hình
```

Script tạo 32 câu tiếng Việt bằng giọng "Linh" của macOS (`say`), mỗi "cảm xúc" chỉ mô phỏng bằng tốc độ đọc,
rồi chạy: tiền xử lý → embedding cảm xúc → train 5 cấu hình vài bước → sinh audio → WER → RMSE → phiếu nghe
→ **điểm MOS giả lập ngẫu nhiên** (`evaluate.py simulate`, chỉ để kiểm thử) → bảng 4.1-4.9 trong
`results_demo/tables.md`. Mô hình chưa hội tụ nên audio là nhiễu và mọi con số trong bản chạy thử không có ý nghĩa.

## Ánh xạ code ↔ luận văn

| Luận văn | Nội dung | Code |
|---|---|---|
| Mục 2.1, Hình 2.4 | Mel-spectrogram | `thesis_tts/audio.py` |
| Mục 2.5, (2.10)-(2.12) | Attention, multi-head attention | `models/attentions.py` |
| Mục 2.6, (2.13)-(2.19) | VAE, KL | `models/vits.py` (`PosteriorEncoder`, `kl_loss`) |
| Mục 2.7, 3.3, Hình 2.15, 3.2 | Tacotron 2 (+ HiFi-GAN) | `models/tacotron2.py`, `configs/tacotron2.yaml` |
| Mục 2.8, 3.4, (2.21)-(2.25), Hình 2.16, 3.3 | Glow-TTS, MAS, flow decoder | `models/glow_tts.py`, `models/monotonic_align.py` |
| Mục 2.9, (2.26)-(2.33), Hình 2.17-2.19 | HiFi-GAN: MRF, MSD, MPD, loss | `models/hifigan.py`, `models/modules.py` (`ResBlock1/2`) |
| Mục 2.10, 3.5, (2.34)-(2.40), Hình 2.20, 3.4 | VITS: posterior/prior encoder, flow, SDP, decoder, discriminator | `models/vits.py`, `trainers.py::VITSTrainer` |
| Mục 3.6, Hình 3.5-3.6 | Latent-level conditioning, biểu diễn cảm xúc liên tục | `models/emotion.py`, `models/vits.py::TextEncoder` |
| Mục 3.7, Hình 3.7 | Fusion Module (chuẩn hóa → nối 2d → MLP 2 lớp → output) | `models/emotion.py::EmotionFusion` |
| Mục 3.7, Hình 3.8 | Wav2Vec2-Large-Robust 1024 → Emotion Projection 192 → hợp nhất với embedding văn bản 192 → Stochastic Duration Predictor và Flow-based Decoder | `models/emotion.py`, `models/vits.py`, `scripts/extract_emotion.py` |
| Mục 4.1, Hình 4.1 | Chia 100 mẫu test ngẫu nhiên, còn lại train | `data/prepare.py` |
| Mục 4.2, Hình 4.2 | Định dạng (wav, nhãn cảm xúc, bản phiên âm); bộ tự xây chỉ bổ sung embedding cho centroid neutral/angry | định dạng `metadata.csv` ở trên, `emotion.extra_dirs`, `scripts/extract_emotion.py` |
| Mục 4.3, Hình 4.3 | Chuẩn hóa văn bản | `text/normalize.py` |
| Mục 4.3, Hình 4.4 | Phiên âm ngữ âm (phụ âm, nguyên âm, âm cuối, thanh điệu) | `text/g2p.py` |
| Mục 4.3 | Chuẩn hóa 22050 Hz, làm sạch, cắt lặng | `audio.py::preprocess_wav`, `data/prepare.py` |
| Mục 4.4 | Siêu tham số từng mô hình | `configs/*.yaml` |
| Mục 4.5 | MOS (1-5, nghe mù), WER (ASR), Robustness (1-5) | `metrics/listening.py`, `metrics/wer.py` |
| Mục 4.5-4.8 | Khoảng tin cậy 95% (Student-t, n = số người chấm), Krippendorff's alpha (thang đo khoảng), Wilcoxon signed-rank theo cặp trên 100 câu | `metrics/listening.py` (`ci95`, `krippendorff_alpha`, `wilcoxon_tests`), `wilcoxon_ref` trong `configs/eval.yaml` |
| Mục 4.5 | RMSE so với bản ghi gốc: F0, Mel, V/UV — Bảng 4.4, 4.9 | `metrics/rmse.py`, `scripts/compute_rmse.py` |
| Mục 4.6, Bảng 4.1-4.3 | Tacotron 2 / Glow-TTS / VITS vs Ground Truth | thí nghiệm `baseline` trong `configs/eval.yaml` |
| Mục 4.7, Bảng 4.5-4.7 | VITS vs FPT / Viettel / Vbee | thí nghiệm `commercial` |
| Mục 4.8, Bảng 4.8-4.9 | VITS cảm xúc vs Ground Truth / thương mại | thí nghiệm `emotion` |

Siêu tham số lấy từ luận văn (Mục 4.4): âm thanh 22050 Hz, FFT 1024, cửa sổ 1024, bước nhảy 256, 80 mel;
VITS dùng AdamW (β1=0.8, β2=0.99), lr 2e-4 giảm 0.999^(1/8) mỗi epoch, cửa sổ latent 32 frame, đầu vào mel 80 dải;
HiFi-GAN dùng AdamW (β1=0.8, β2=0.99), lr 2e-4, weight decay 0.01, loss GAN + Mel + Feature Matching;
Glow-TTS có encoder Transformer 6 tầng, Adam + Noam schedule, loss MLE; Tacotron 2 có embedding 512, encoder
convolution + GRU, decoder LSTM 1024, location-sensitive attention, Adam lr 1e-3 giảm theo hàm mũ, loss MSE; embedding ngữ nghĩa 192 chiều,
embedding âm thanh 1024 chiều chiếu xuống 192.

## Chi tiết triển khai

Các thông số dưới đây không được trình bày chi tiết trong luận văn; đều chỉnh được qua `configs/*.yaml`:

1. **Quy mô huấn luyện**: VITS và HiFi-GAN batch 16, Glow-TTS và Tacotron 2 batch 32; số epoch là mức tối đa, dừng khi mô hình hội tụ.
2. **Phiên âm (G2P)**: bộ quy tắc ngữ âm tất định, tách âm tiết thành phụ âm đầu + nguyên âm + âm cuối + thanh điệu (6 thanh), ký hiệu gần IPA. Từ nước ngoài được đánh vần theo chữ cái.
3. **Chuẩn hóa văn bản**: bảng viết tắt, đọc số, ngày tháng, %, số thập phân; mở rộng được theo dữ liệu.
4. **Mel-spectrogram**: mọi mô hình dùng chung tham số Mục 4.4 (FFT 1024 / cửa sổ 1024 / hop 256 / 80 mel) để Tacotron 2 và Glow-TTS ghép được với HiFi-GAN, cùng fmin 0, fmax 8000, log-clip 1e-5 như HiFi-GAN V1.
5. **Cấu hình HiFi-GAN**: dùng V1 (upsample 8,8,2,2; kernel MRF 3,7,11; MPD chu kỳ 2,3,5,7,11; MSD 3 thang), mel loss ×45, feature matching λ=2.
6. **Kiến trúc VITS**: theo bài báo gốc (hidden 192, filter 768, 6 tầng, 2 head, 4 coupling flow, SDP). Posterior Encoder nhận mel 80 dải theo Mục 4.4, khác bản gốc (dùng linear spectrogram). Đặt `model.posterior_input: linear` để dùng bản gốc.
7. **Embedding cảm xúc**:
   - Dùng `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, mô hình công khai khớp mô tả "Wav2Vec2-Large-Robust tinh chỉnh trên MSP-Podcast v1.7".
   - Lấy trung bình theo thời gian của hidden state lớp cuối để được vector 1024 chiều.
   - Wav2Vec2 được đóng băng. Embedding trích xuất trước và lưu `.npy`.
8. **Fusion Module**: LayerNorm từng nguồn (bước "chuẩn hóa về cùng chiều d") → nối (384) → 2 lớp Linear+ReLU (384 unit, dropout 0.1) → Linear ra 192. Vector cảm xúc của câu được lặp theo chiều thời gian và hợp nhất với từng token. Theo Mục 3.7, vector hợp nhất thay `h_text` cho projection (μ, σ) và Stochastic Duration Predictor; embedding cảm xúc 192 chiều đồng thời là điều kiện toàn cục của Flow-based Decoder (các coupling layer). Posterior Encoder và decoder HiFi-GAN giữ như VITS gốc.
9. **Cảm xúc khi suy luận**: mặc định dùng **centroid** (trung bình embedding train theo nhãn) của nhãn câu, để tránh rò rỉ thông tin từ audio test. Với neutral/angry, centroid gộp thêm embedding của bộ dữ liệu tự xây (`emotion.extra_dirs`); bộ này không tham gia huấn luyện nên giọng tổng hợp luôn là giọng VLSP và không cần embedding người nói. `--emotion_source reference` dùng embedding của chính audio gốc.
10. **WER**: ASR mặc định là Whisper large-v3-turbo (fp32 trên MPS vì fp16 cho kết quả sai). Văn bản tham chiếu và kết quả ASR đều được chuẩn hóa (số → chữ, bỏ dấu câu). "Average WER" là trung bình WER theo từng câu. WER gộp toàn tập cũng được lưu.
11. **MOS / Robustness Min-Max**: Average là trung bình mọi điểm, Min/Max là điểm trung bình thấp nhất/cao nhất giữa các người chấm. Robustness được chấm chủ quan trên thang 1-5 như mô tả ở Mục 4.5. Ở vòng cảm xúc (Mục 4.8), đoạn đọc tốt nhưng không thể hiện cảm xúc mục tiêu được chấm tối đa 3 điểm; đây là lý do các hệ thống thương mại (chỉ sinh giọng trung tính) đều đạt 3.00.
12. **Tacotron 2**: encoder convolution + GRU hai chiều theo Mục 4.4 (`model.encoder_rnn: lstm` để dùng BiLSTM như bài báo gốc). Learning rate giảm theo hàm mũ 0.995/epoch, tối thiểu 1e-5.
13. **Glow-TTS**: decoder 12 block, n_split 4, n_sqz 2, Noam warmup 4000 theo bài báo gốc.
14. **Lọc dữ liệu**: bỏ câu ngắn hơn 0.5 s hoặc dài hơn 15 s, cắt lặng top_db=40, chuẩn hóa biên độ đỉnh 0.95.
15. **RMSE**: căn chỉnh DTW trên MFCC 13 hệ số, F0 bằng pYIN 50-600 Hz, trung bình theo câu (Mục 4.5). Câu không có khung hữu thanh chung bị bỏ khỏi F0 RMSE (số câu dùng được lưu ở `n_f0`).

## Giới hạn

- Không gọi API của FPT/Viettel/Vbee (cần khóa API và điều khoản riêng): cần tự sinh audio và đặt vào `synth/`.
- MOS và Robustness là đánh giá của người nghe. Code chỉ tạo phiếu nghe mù và tính bảng. Lệnh `simulate` chỉ dùng để kiểm thử.
- Tacotron 2 huấn luyện teacher-forcing từng frame trong Python nên chậm hơn các mô hình khác.
