# Data-Smartread-AI

Dữ liệu mô hình trí tuệ nhân tạo ngoại tuyến (Offline AI Engine Models) phục vụ ứng dụng đọc sách thông minh **SmartRead AI**.

## Cấu trúc thư mục

### 1. `vieneu/` - Mô hình Tiếng Việt (VieNeu V3 Turbo AI)
- `config.json`
- `tokenizer.json`
- `voice_catalog.json`
- `voices_v3_turbo.json`
- `vieneu_prefill.onnx`
- `vieneu_decode_step.onnx`
- `vieneu_acoustic_cached.onnx`
- `vieneu_backbone_shared.data`
- `vieneu_v3_heads.json`
- `vieneu_v3_heads.f32`
- `moss_audio_tokenizer_decode_full.onnx`
- `moss_audio_tokenizer_decode_shared.data`
- `sea_g2p.bin`

### 2. `supertonic/` - Mô hình đa ngôn ngữ (Supertonic 3 AI)
- `onnx/duration_predictor.onnx`
- `onnx/text_encoder.onnx`
- `onnx/vocoder.onnx`
- `onnx/vector_estimator.onnx`
- `onnx/tts.json`
- `onnx/unicode_indexer.json`
- `voice_styles/` (M1 - M5, F1 - F5)

### 3. `kokoro/` - Mô hình Audiobook Siêu Tốc 4 Giọng (Kokoro Vietnamese Lite FP16)
- `paradee_int8.onnx` (~16.8 MiB - Hợp nhất 4 giọng trong 1 file duy nhất, dùng trọng số FP16 trong trẻo không rè, giữ tên `paradee_int8.onnx` để tương thích app SmartRead AI v2.1.53+)
- `config.json` (Cấu hình I/O mô hình 4 giọng)
- `voices.json` (Catalog 4 giọng: `0: Mai Loan (Nữ)`, `1: Đức Duy (Nam)`, `2: Diễm Trinh (Nữ)`, `3: Thành Đạt (Nam)`)
- `README.md` (Hướng dẫn tích hợp chi tiết vào SmartRead AI)

### 4. Gói nén cài đặt ngoại tuyến (.zip Data Packs)
- `kokoro_data_pack.zip` (~14.5 MB)
- `vieneu_data_pack.zip` (~171 MB)
- `supertonic_data_pack.zip` (~355 MB)

## Tải về ứng dụng
Ứng dụng SmartRead AI hỗ trợ tự động tải các tệp tin này hoặc nhập tệp ZIP trực tiếp từ máy để sử dụng 100% offline.
