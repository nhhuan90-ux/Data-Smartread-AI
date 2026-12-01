# Kokoro Vietnamese Lite - Audiobook Engine (4 Voices, FP16)

Mô hình TTS Tiếng Việt siêu nhẹ (**17.61 MB**) hợp nhất cả **4 giọng đọc** (2 Nữ + 2 Nam) vào trong **1 file ONNX duy nhất**, chưng cất theo kiến trúc Paradee v1.1 từ Kokoro-82M và Kokoro-Vietnamese.

Sử dụng trọng số **FP16** giúp loại bỏ hoàn toàn hiện tượng rè/sạn của lượng tử INT8 (độ lệch hài âm chỉ 0.08–0.16 dB) mà tốc độ suy luận trên CPU thậm chí còn **nhanh hơn INT8** (~54.5x thời gian thực).

### Danh sách 4 giọng đọc tích hợp (`voice = 0..3`):
- **`Voice 0` — Mai Loan (Nữ):** Giọng nữ dịu dàng, truyền cảm, nhịp đọc chậm rãi sâu lắng, rất hợp tiểu thuyết / tản văn.
- **`Voice 1` — Đức Duy (Nam):** Giọng nam trầm ấm, chững chạc, phát âm rõ ràng, phù hợp sách kiến thức / kỹ năng / tin tức.
- **`Voice 2` — Diễm Trinh (Nữ):** Giọng nữ chuẩn của bản Kokoro-Vietnamese-Lite gốc, sắc nét và cân bằng.
- **`Voice 3` — Thành Đạt (Nam):** Giọng nam trầm sâu nhất, độ dày và chiều sâu cao, lý tưởng cho đọc truyện tự sự.

---

## 1. Thông số kỹ thuật

| Tiêu chí | Thông số |
| :--- | :--- |
| **Kích thước file ONNX** | **16.8 MiB (17.61 MB)** (`paradee_int8.onnx` — chứa trọng số FP16) |
| **Số lượng giọng đọc** | **4 giọng** (`0`: Mai Loan, `1`: Đức Duy, `2`: Diễm Trinh, `3`: Thành Đạt) |
| **Định dạng trọng số** | FP16 (giải mã về FP32 khi nạp, không mất chất lượng âm thanh) |
| **Tần số lấy mẫu** | 24,000 Hz (24 kHz) Mono |
| **Tốc độ suy luận (CPU)** | **20x – 54.5x Real-time** (~281 ms cho câu dài 15.3 giây) |
| **Đầu vào (Inputs)** | `input_ids` [1, tokens] int64, `speed` [1] float32, `voice` [1] int64 |
| **Đầu ra (Outputs)** | `waveform` [1, samples] float32, `durations` [1, tokens] float32 |

---

## 2. Hướng dẫn tích hợp trong SmartRead AI (JavaScript / TypeScript / WASM)

```javascript
import * as ort from "onnxruntime-web";

// 1. Nạp model duy nhất (chứa đủ 4 giọng)
const session = await ort.InferenceSession.create("kokoro/paradee_int8.onnx", {
  executionProviders: ["wasm"]
});

// 2. Chọn giọng đọc:
// 0 = Mai Loan (Nữ), 1 = Đức Duy (Nam), 2 = Diễm Trinh (Nữ), 3 = Thành Đạt (Nam)
const inputIds = new ort.Tensor("int64", BigInt64Array.from(tokenIds.map(BigInt)), [1, tokenIds.length]);
const speed = new ort.Tensor("float32", Float32Array.from([1.0]), [1]);
const voice = new ort.Tensor("int64", BigInt64Array.from([BigInt(selectedVoiceId)]), [1]);

// 3. Chạy TTS
const results = await session.run({ input_ids: inputIds, speed, voice });
const audioSamples = results.waveform.data; // Float32Array @ 24kHz
```
