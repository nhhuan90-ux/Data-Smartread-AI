# Kokoro Vietnamese Lite - Audiobook Engine (INT8)

Mô hình TTS Tiếng Việt siêu nhẹ (~8.8 MB) và siêu tốc độ (nhanh hơn 60 lần thời gian thực trên CPU thông thường), được chưng cất (Distillation) theo kiến trúc Paradee v1.1 từ model gốc Kokoro-82M và Kokoro-Vietnamese.

Được tối ưu hóa chuyên biệt cho ứng dụng đọc sách thông minh **SmartRead AI**, tích hợp sẵn 2 chất giọng Audiobook truyền cảm được tuyển chọn kỹ lưỡng:
- **Voice 0: Mai Loan (Nữ)** - Giọng nữ êm ái, truyền cảm, nhịp đọc chậm rãi, rất phù hợp cho truyện tiểu thuyết, tản văn.
- **Voice 1: Đức Duy (Nam)** - Giọng nam trầm ấm, chững chạc, tròn vành rõ chữ, phù hợp cho sách kiến thức, kỹ năng, tin tức.

---

## 1. Thông số kỹ thuật

| Tiêu chí | Thông số |
| :--- | :--- |
| **Kích thước file ONNX** | **8.78 MB** (`paradee_int8.onnx`) |
| **Định dạng lượng tử** | INT8 symmetric weight-only per-channel |
| **Tần số lấy mẫu (Sample Rate)** | 24,000 Hz (24 kHz) Mono |
| **Tốc độ suy luận (CPU)** | **RTF ~0.016** (~60x nhanh hơn thời gian thực) |
| **Độ trễ câu 15 giây** | **~250 ms** trên 4 luồng CPU |
| **Đầu vào (Inputs)** | `input_ids` [1, tokens] int64, `speed` [1] float32, `voice` [1] int64 |
| **Đầu ra (Outputs)** | `waveform` [1, samples] float32, `durations` [1, tokens] float32 |

---

## 2. Hướng dẫn tích hợp trong SmartRead AI (JavaScript / TypeScript / WASM)

```javascript
import * as ort from "onnxruntime-web";

// 1. Khởi tạo session
const session = await ort.InferenceSession.create("kokoro/paradee_int8.onnx", {
  executionProviders: ["wasm"]
});

// 2. Chuẩn bị tensor đầu vào
// input_ids: mảng token ids từ frontend G2P tiếng Việt
const inputIdsTensor = new ort.Tensor("int64", BigInt64Array.from(tokenIds.map(BigInt)), [1, tokenIds.length]);
const speedTensor = new ort.Tensor("float32", Float32Array.from([1.0]), [1]);
const voiceTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(voiceId)]), [1]); // 0: Mai Loan, 1: Đức Duy

// 3. Thực thi suy luận (TTS)
const feeds = {
  input_ids: inputIdsTensor,
  speed: speedTensor,
  voice: voiceTensor
};

const results = await session.run(feeds);
const audioSamples = results.waveform.data; // Float32Array @ 24kHz

// 4. Phát audio hoặc xuất file WAV
playAudio(audioSamples, 24000);
```

---

## 3. Cấu hình Giọng đọc (`voices.json`)

```json
[
  {
    "id": 0,
    "name": "Mai Loan",
    "voice_key": "mai_loan",
    "gender": "Female",
    "style": "Audiobook / Storytelling",
    "description": "Giọng nữ truyền cảm, dịu dàng, phát âm chuẩn ngữ điệu, rất phù hợp cho đọc tiểu thuyết và truyện dài.",
    "sample_rate": 24000
  },
  {
    "id": 1,
    "name": "Đức Duy",
    "voice_key": "duc_duy",
    "gender": "Male",
    "style": "Audiobook / Narration",
    "description": "Giọng nam trầm ấm, chững chạc, phát âm rõ ràng, phù hợp cho sách kinh doanh, kỹ năng và tin tức.",
    "sample_rate": 24000
  }
]
```
