# Section 1 · Nhật ký Tối ưu hóa GPU (`lab/s1/pipeline.py`)

## Chẩn đoán Baseline trước khi sửa

Chạy `python run.py s1 bench --tag baseline` và `python run.py s1 profile --tag baseline`:
- **Train:** `959 img/s` (10,4 s / epoch)
- **Inference:** `2.612 img/s` (`p50 = 2,64 ms`, `p95 = 3,58 ms`, `cold = 0,2 s`, `agreement = 1,000`)
- **Profile (`trace_baseline.json`):**
  - `Self CPU time total: 1.101s` so với `Self CUDA time total: 235.828ms` (CPU tốn gấp 4,7× GPU).
  - Median per step: `waiting for data = 4,5 ms`, `move+compute = 16,9 ms`.
  - **Nút thắt được xác định:** (1) `BATCH_SIZE = 16` quá nhỏ gây overhead phóng kernel nhiều lần (625 step/epoch); (2) `PIL.Image.fromarray().resize()` + `ToTensor()` chạy tuần tự trên CPU (`num_workers = 0`); (3) đồng bộ CPU–GPU mỗi step do `loss.item()` và không dùng `pin_memory` / `non_blocking`; (4) tính toán thuần FP32 chưa tận dụng Tensor Core của Ampere (`sm_86`).

---

## Các lượt đo (mỗi lượt đổi 1 yếu tố)

### 1. `batch128` — Tăng `BATCH_SIZE` và `INFER_BATCH` từ 16 lên 128
- **Nút thắt thấy:** GPU bị đói việc ở batch 16, overhead gọi kernel PyTorch/CUDA chiếm tỷ lệ lớn.
- **Thay đổi:** `BATCH_SIZE = 128`, `INFER_BATCH = 128`.
- **Số trước → sau:**
  - Train: `959 → 2.009 img/s` (**2,10×**, epoch giảm từ `10,4 s → 5,0 s`).
  - Inference: `2.612 → 4.201 img/s` (**1,61×**), `p95 = 8,51 ms`, `agreement = 1,000`.
- **Vì sao:** Giảm 8× số bước lặp/epoch, tăng mức độ song song trong các phép nhân ma trận/tích chập trên GPU.

### 2. `workers8_oversub` — Tăng `NUM_WORKERS = 8` trên máy 4 CPU *(Thay đổi không giúp ích / làm tệ hơn)*
- **Nút thắt thấy:** CPU vẫn phải chạy PIL resize ở `__getitem__` (4,5 ms/step ở baseline).
- **Thay đổi:** Đặt `NUM_WORKERS = 8` (giữ `batch128`).
- **Số trước → sau:**
  - Train: `2.009 → 2.353 img/s`.
  - Inference: **`4.201 → 3.021 img/s` (giảm 28%)**, `p95` vọt từ **`8,51 ms → 42,81 ms`**, `cold` tăng lên `0,5 s`.
- **Vì sao thất bại:** Máy chỉ có **4 CPU cores**; tạo 8 worker process gây cảnh báo *excessive worker creation*, tranh chấp context-switch CPU và tốn chi phí `spawn` + IPC truyền tensor `float32 (64×64×3)` qua pipe lớn hơn cả thời gian GPU tính inference.

### 3. `gpu_preprocess` — Đưa resize/normalize lên GPU + `NUM_WORKERS = 2`, `pin_memory=True`, bỏ `.item()` sync mỗi step
- **Nút thắt thấy:** Truyền ảnh `float32` 64×64 qua PCIe và dùng PIL resize trên CPU quá chậm.
- **Thay đổi:** Trả về tensor `uint8` 32×32 từ `Dataset`, `NUM_WORKERS = 2`, `pin_memory=True`, `non_blocking=True`, dùng `F.interpolate` + normalize trực tiếp trên GPU, bỏ gọi `loss.item()` trong vòng lặp.
- **Số trước → sau:**
  - Train: `2.009 → 2.940 img/s` (**3,07×** so với baseline, epoch `3,4 s`).
  - Inference: **`4.201 → 11.772 img/s`** (**4,51×** so với baseline), `p95 = 11,44 ms`, `cold = 0,2 s`, `agreement = 0,998`.
- **Vì sao:** Dữ liệu qua PCIe giảm **16×** (32×32 `uint8` so với 64×64 `float32`), loại bỏ hoàn toàn PIL CPU bottleneck và sync từng step.

### 4. `amp_fp16` (Lượt được chọn `results/s1.json`) — Bật AMP FP16 + `channels_last`
- **Nút thắt thấy:** Tính toán FP32 chưa kích hoạt Tensor Core trên RTX 3060 (`sm_86`).
- **Thay đổi:** Dùng `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` cho train; `model.half()` + `memory_format=torch.channels_last` cho inference.
- **Số trước → sau:**
  - Train: `2.940 → 3.055 img/s` (**3,19×** so với baseline, epoch `3,3 s`).
  - Inference: **`11.772 → 18.643 img/s`** (**7,14×** so với baseline), `p50 = 4,47 ms`, `p95 = 6,09 ms`, `cold = 0,234 s`, `agreement = 0,998`.
- **Vì sao:** Giảm một nửa băng thông bộ nhớ tensor và kích hoạt Tensor Core FP16 cho các lớp Conv2d với layout NHWC (`channels_last`), vẫn giữ độ đồng thuận dự đoán `99,8% ≥ 98%`.
