#!/usr/bin/env bash
# Chạy thử end-to-end: dữ liệu nhỏ -> tiền xử lý -> embedding cảm xúc -> train 4 mô hình vài bước
# -> sinh audio -> WER -> RMSE -> phiếu MOS (điểm ngẫu nhiên) -> bảng 4.1-4.9.
# Không train đến hội tụ: audio sinh ra chỉ là nhiễu, số liệu KHÔNG có ý nghĩa.
#
#   bash scripts/run_demo.sh            # dùng Wav2Vec2 nhỏ ngẫu nhiên + Whisper (nếu đã có cache)
#   REAL_W2V=1 bash scripts/run_demo.sh # dùng Wav2Vec2-Large-Robust thật (tải ~661 MB)
#   SKIP_WER=1 bash scripts/run_demo.sh # bỏ bước ASR
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
STEPS=${STEPS:-3}
export PYTORCH_ENABLE_MPS_FALLBACK=1

COMMON=(-o data.raw_dir=data_demo/raw -o data.processed_dir=data_demo/processed -o data.test_size=4
        -o train.batch_size=4 -o train.num_workers=0 -o train.max_steps=$STEPS -o train.log_interval=1
        -o train.save_interval=1000000 -o train.sample_interval=1000000)

echo "== 1. Tạo dữ liệu nhỏ =="
rm -rf data_demo exp_demo synth_demo results_demo
$PY scripts/make_demo_data.py --out data_demo/raw

echo "== 2. Tiền xử lý & chia tập (Mục 4.1, 4.3) =="
$PY scripts/prepare_data.py --config configs/base.yaml "${COMMON[@]}"

echo "== 3. Trích xuất embedding cảm xúc (Mục 3.7) =="
W2V_FLAG=--tiny_random
[[ "${REAL_W2V:-0}" == "1" ]] && W2V_FLAG=""
$PY scripts/extract_emotion.py --config configs/vits_emotion.yaml "${COMMON[@]}" $W2V_FLAG

echo "== 4. Huấn luyện (Mục 4.4) =="
for m in vits_emotion vits hifigan glowtts tacotron2; do
  echo "-- $m"
  $PY scripts/train.py --config configs/$m.yaml "${COMMON[@]}" -o exp_dir=exp_demo/$m --no_resume
done

echo "== 5. Sinh audio cho tập đánh giá =="
S=(--out_root synth_demo --processed_dir data_demo/processed)
$PY scripts/synthesize.py --system ground_truth --ground_truth "${S[@]}"
$PY scripts/synthesize.py --system vits --acoustic_ckpt exp_demo/vits "${S[@]}"
$PY scripts/synthesize.py --system vits --acoustic_ckpt exp_demo/vits "${S[@]}" --texts data_demo/commercial_texts.csv
$PY scripts/synthesize.py --system vits_emotion --acoustic_ckpt exp_demo/vits_emotion "${S[@]}"
$PY scripts/synthesize.py --system glowtts_hifigan --acoustic_ckpt exp_demo/glowtts --vocoder_ckpt exp_demo/hifigan "${S[@]}"
$PY scripts/synthesize.py --system tacotron2_hifigan --acoustic_ckpt exp_demo/tacotron2 --vocoder_ckpt exp_demo/hifigan "${S[@]}"
$PY scripts/synthesize.py --system demo --acoustic_ckpt exp_demo/vits_emotion "${S[@]}" --text "Tôi rất vui hôm nay!" --emotion happy

echo "== 6. Đánh giá (Mục 4.5-4.8) =="
E=(--eval_config configs/demo/eval_demo.yaml)
if [[ "${SKIP_WER:-0}" != "1" ]]; then
  $PY scripts/evaluate.py wer "${E[@]}"
fi
$PY scripts/evaluate.py rmse "${E[@]}"
$PY scripts/evaluate.py sheets "${E[@]}"
$PY scripts/evaluate.py simulate "${E[@]}"
$PY scripts/evaluate.py report "${E[@]}"
echo "== DEMO OK =="
