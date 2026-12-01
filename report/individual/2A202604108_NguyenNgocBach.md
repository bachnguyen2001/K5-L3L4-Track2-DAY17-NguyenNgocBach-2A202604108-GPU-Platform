# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Nguyễn Ngọc Bách
- MSSV: 2A202604108
- Lớp: K5 · Track 2 (dùng chung L3/L4)
- Email: 26ai.bachnn@vinuni.edu.vn
- Link repo bài nộp: `https://github.com/bachnguyen2001/K5-L3L4-Track2-DAY17-NguyenNgocBach-2A202604108-GPU-Platform.git`
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường S1 và laptop S2: Linux 6.18.33.2-microsoft-standard-WSL2, Python 3.12.3, 4 CPU cores, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB, Driver 616.87, Compute Capability 8.6), PyTorch 2.13.0+cu130.
- Nguồn S1: Số đo trực tiếp trên GPU thật (RTX 3060 Laptop GPU) tại máy cá nhân, không dùng fixture dự phòng.

## 2. Tóm tắt cách làm

Bài làm thực hiện đầy đủ 5 checkpoint (CP1–CP5):
1. **CP1:** Khai báo MSSV `2A202604108`, kiểm tra GPU (`results/env.json`) và môi trường local (`results/local.json`), tải dữ liệu `data/cifar10k.npz`.
2. **CP2 (S1):** Đo baseline và profile trước khi tối ưu; thực hiện 4 lượt thay đổi đơn lẻ (`batch128`, `workers8_oversub`, `gpu_preprocess`, `amp_fp16`), đạt tốc độ inference `18.643 img/s` (gấp 7,14× baseline) với `agreement = 0,998`.
3. **CP3–CP4 (S2):** Dự đoán trước matrix (`submission/s2/predictions.yaml`), sửa `demo_spawn.py` và `executors.py` để chạy đủ 12/12 ô matrix và Amdahl scaling (`s ≈ 0,13–0,16`), sửa `shard.py` (`imbalance = 1,02×`, 0 mất/trùng), và viết `policy_queue` giảm `p95 wait` từ `169 s` xuống `4 s`.
4. **CP5 (S3):** Thiết kế mở rộng 100× ứng dụng phân loại ảnh kiện hàng LogiX-VN (`50.000 req/s`), đối chiếu công thức sizing và viết 2 manifest Kubernetes.

## 3. Kết quả và bằng chứng

### S1 — GPU
- Tài liệu phân tích: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), và kết quả xuất tại [s1.json](../../results/s1.json).
- Các lượt đo trong `results/s1/`:
  - `bench_baseline.json` (`959 img/s` train, `2.612 img/s` infer) và `trace_baseline.json`.
  - `bench_batch128.json` (`2.009 img/s` train, `4.201 img/s` infer).
  - `bench_workers8_oversub.json` (`2.353 img/s` train, `3.021 img/s` infer, `p95 = 42,81 ms` — lượt thử không hiệu quả do oversubscribe 4 CPU cores).
  - `bench_gpu_preprocess.json` (`2.940 img/s` train, `11.772 img/s` infer).
  - `bench_amp_fp16.json` (`3.055 img/s` train, `18.643 img/s` infer, `p95 = 6,09 ms`, `T_cold = 0,234 s`, `agreement = 0,998`) — được chọn export ra `results/s1.json`.

### S2 — Cụm worker
- Dự đoán ban đầu (lưu trước khi đo): [predictions.yaml](../../submission/s2/predictions.yaml).
- Phân tích chi tiết: [FINDINGS.md](../../submission/s2/FINDINGS.md) và kết quả tổng hợp [s2.json](../../results/s2.json).
- Bằng chứng từng bước: `results/s2/matrix.json` (12/12 ô), `results/s2/scale_w1_processes.json` (Amdahl `s ≈ 0,13–0,16`), `results/s2/shard.json` (6.000/6.000 kiện, `imbalance = 1,02×`), `results/s2/autoscale_cpu_sim.json` (`p95 wait = 169 s`, `cost = 32.649`), `results/s2/autoscale_queue_sim.json` (`p95 wait = 4 s`, `cost = 616,0`).

### S3 — Thiết kế scale
- Thiết kế máy đọc & giải thích: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md).
- Manifests: [api-gateway.yaml](../../submission/s3/manifests/api-gateway.yaml), [gpu-classifier.yaml](../../submission/s3/manifests/gpu-classifier.yaml).

## 4. Quyết định kỹ thuật

- **Chuyển resize/normalize từ CPU sang GPU (`gpu_preprocess`):** Thay vì để PIL xử lý trên CPU và truyền tensor `float32` 64×64 qua PCIe, chuyển tensor `uint8` 32×32 giảm 16× lưu lượng PCIe và đưa inference từ `4.201 → 11.772 img/s`.
- **Con số bảo vệ vấn đáp:** Throughput GPU `X_gpu = 18.643,37 img/s` (đơn vị: ảnh/giây, đo trong `results/s1.json` từ `bench_amp_fp16.json`). Con số này dùng trực tiếp cho S3 với tải đỉnh `50.000 req/s`, hệ số sử dụng `ρ = 0,7` cho ra `ceil(50.000 / (18.643,37 * 0,7)) = 4` GPU. Nếu tăng `BATCH_SIZE` hoặc giảm `ρ` xuống `0,5`, số GPU cần sẽ tăng lên `6` để giữ `p95 < 200 ms`.

## 5. Khó khăn và cách xử lý

- **Lỗi `Segmentation fault` khi import `torch 2.15.0+cu132` trên WSL2:** Khi gọi `torch.cuda.is_available()` với driver `616.87`, `torch 2.15.0` bị segfault (exit code 139). Đã xử lý bằng cách hạ cấp về `torch 2.13.0+cu130` và `torchvision 0.28.0+cu130`, kiểm tra lại bằng `python run.py check env` nhận GPU RTX 3060 thành công.

## 6. Tự đánh giá

- Đã hoàn thành đầy đủ CP1–CP5, kiểm tra bằng `python run.py s3 check`, `python run.py status` và `python run.py grade`.
- Công cụ AI sử dụng: Trợ lý AI được dùng để hỗ trợ kiểm tra lỗi môi trường PyTorch/WSL2, gợi ý cấu trúc code tối ưu S1/S2 và định dạng tài liệu; toàn bộ số đo thực nghiệm đều do script chạy trực tiếp trên GPU/CPU của máy cá nhân và đã được kiểm chứng lại qua `grade` và `s3 check`.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn và rubric chính thức trong repo Lab 17 (`docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `RULES.md`).
