# Section 3 · Thiết kế Hệ thống Scale 100× — LogiX-VN Parcel Image Classifier

## 1. Ứng dụng và Tải (`peak_rps = 50.000`, `SLO p95 = 200 ms`)
- **Ứng dụng:** Dịch vụ phân loại ảnh kiện hàng tự động tại các băng chuyền LogiX-VN bằng ResNet-18 (mô hình đo ở S1).
- **Giả định tải:** Một trạm phân loại đơn lẻ ở nguyên mẫu xử lý đỉnh 500 kiện/s. Khi mở rộng lên **100 trạm**, tải đỉnh đạt $\lambda_{\text{peak}} = 50.000\text{ req/s}$, tỷ lệ đỉnh/trung bình $= 4{,}0\times$ (giờ cao điểm tối khi xe tải đồng loạt nhập kho). SLO đầu-cuối: `p95 <= 200 ms`.
- **Đường đi một request:** Camera gửi ảnh $\rightarrow$ Tầng `api-gateway` (nhận HTTP bất đồng bộ, kiểm tra kích thước, gom batch) $\rightarrow$ Hàng đợi nội bộ $\rightarrow$ Tầng `gpu-classifier` (resize + normalize trên GPU, suy luận ResNet-18 FP16) $\rightarrow$ Trả nhãn định tuyến băng chuyền.

## 2. Nút thắt (Dẫn chứng S1 & S2)
- **Tầng `api-gateway` (IO-bound):** Giống W3 ở S2, việc nhận kết nối HTTP và chờ phản hồi chủ yếu là IO-bound; thực nghiệm S2 cho thấy `async` đạt `3,96×` trên 4 worker với overhead thấp nhất. Nếu tiền xử lý ảnh thực hiện bằng PIL trên CPU (như baseline S1: `4,5 ms/step`, hay `workers8_oversub` làm p95 tăng lên `42,81 ms`), CPU sẽ nghẽn trước khi GPU kịp bận. Vì vậy việc resize/normalize được đẩy hoàn toàn xuống tầng GPU (`gpu_preprocess` ở S1).
- **Tầng `gpu-classifier` (GPU-bound):** Với `amp_fp16` + `channels_last` đo được ở S1, 1 GPU RTX 3060 đạt **$X_{\text{gpu}} = 18.643{,}37\text{ img/s}$**, `p95 = 6,09 ms`, cold start **$T_{\text{cold}} = 0,2342\text{ s}$**.

## 3. Sizing & Định luật Little
Với mức sử dụng mục tiêu $\rho = 0,70$ (chừa 30% headroom cho dao động micro-burst):
- **Tầng `api-gateway`:** $X = 2.500\text{ req/s}$ mỗi pod async $\rightarrow$ $\text{replicas}_{\text{peak}} = \lceil 50.000 / (2.500 \times 0,7) \rceil = \mathbf{29}$ pods (tối thiểu 4 pods).
  - Độ dài hàng đợi Little: $L = \lambda W = 50.000 \times 0,015 = \mathbf{750}$ requests đang xử lý đồng thời.
- **Tầng `gpu-classifier`:** $X = 18.643,37\text{ img/s}$ $\rightarrow$ $\text{replicas}_{\text{peak}} = \lceil 50.000 / (18.643,37 \times 0,7) \rceil = \mathbf{4}$ GPU replicas (tối thiểu 1 replica).
  - Độ dài hàng đợi Little: $L = \lambda W = 50.000 \times 0,0061 = \mathbf{305}$ requests.
  - Headroom khi cold start: $\lambda \cdot T_{\text{cold}} = 50.000 \times 0,2342 = 11.710$ requests (được hấp thụ bởi 30% headroom $\rho = 0,7$ và hàng đợi batch).

## 4. Kiến trúc & Tín hiệu Scale

```text
[100 Trạm Camera] ──(HTTP)──► [api-gateway (Deployment, async, scale theo concurrency)]
                                       │
                                 (Batch Queue)
                                       ▼
                     [gpu-classifier (InferenceService, FP16, scale theo queue_depth)]
```

- **Vì sao KHÔNG dùng CPU để scale:** Theo kết quả S2, khi hàng đợi vượt 1.400 tác vụ, `policy_cpu` chỉ thấy CPU ở mức 15% và giữ nguyên 1 worker khiến `p95_wait = 169 s` (chi phí `32.649`), trong khi `policy_queue` giảm `p95_wait` xuống còn **`4 s`** (chi phí `616,0`). Do đó bắt buộc scale theo `queue_depth` (GPU) và `concurrency` (Gateway).

## 5. Lựa chọn GPU & Chia sẻ tài nguyên
- **Loại & Số lượng:** 4 × RTX 3060 (6 GB VRAM) ở giờ cao điểm, chạy **Dedicated (1 GPU / replica)**.
- **Vì sao Dedicated:** ResNet-18 batch 128 FP16 chỉ chiếm < 500 MB VRAM nhưng cần tối đa băng thông compute và ổn định `p95 = 6,09 ms`. Dùng time-slicing hay MPS sẽ làm nhiễu tail latency khi các pod tranh chấp SM; không cần MIG vì chi phí 1 GPU/pod đã rất rẻ ($0,35/h).

## 6. Manifests Kubernetes
Nằm tại `submission/s3/manifests/`:
- `api-gateway.yaml`: Deployment cho tầng gateway + HPA theo concurrency.
- `gpu-classifier.yaml`: Deployment/InferenceService gán `nvidia.com/gpu: 1` (số nguyên), `readinessProbe` kiểm tra `/readyz` sau khi nạp xong trọng số FP16 + warmup batch, kèm HPA theo `queue_depth`.

## 7. Ba tình huống hỏng hóc (Failure Modes)
1. **Camera gửi nhầm ảnh 4K thô thay vì crop 32×32:** Làm nghẽn băng thông gateway/PCIe.
   - *Phát hiện:* Payload p95 > 50 KB hoặc latency tiền xử lý > 40 ms.
   - *Phản ứng:* Gateway từ chối (HTTP 413) hoặc ép downscale tại biên trước khi đẩy vào hàng đợi GPU.
2. **Pod GPU báo Ready trước khi CUDA context & FP16 warmup xong:** Gây spike `p95 > 200 ms` lúc scale-out.
   - *Phát hiện:* `/readyz` > 50 ms hoặc batch đầu tiên `p99 > 150 ms`.
   - *Phản ứng:* Chạy 1 batch giả lập FP16 trong `startupProbe`/`readinessProbe` trước khi mở endpoint nhận traffic.
3. **Database ghi kết quả định tuyến bị treo:** Giữ kết nối async ở gateway gây tràn RAM.
   - *Phát hiện:* `in_flight` gateway > 90% ngưỡng và DB write `p95 > 100 ms`.
   - *Phản ứng:* Kích hoạt circuit breaker, đẩy log định tuyến sang hàng đợi dự phòng (Redis/Kafka) để luồng phân loại ảnh không bị sập.

## 8. Chi phí và Đánh đổi
- **Đơn giá giả định:** `$0,35 / GPU-giờ` (GPU phổ thông cấp T4/RTX 3060 trên cloud giá rẻ).
- **Mức tối thiểu (1 GPU × 24h):** `24 GPU-giờ/ngày` ($\approx \$8,40/\text{ngày}$).
- **Mức cao điểm tối đa (4 GPU × 24h):** `96 GPU-giờ/ngày` ($\approx \$33,60/\text{ngày}$).
- **Chi phí trên 1.000 requests:** $\approx \$0,00001 / 1.000\text{ requests}$ (cực thấp nhờ throughput FP16 `18.643 img/s`).
- **Phương án rẻ hơn & cái giá:** Dùng GPU spot/preemptible hoặc gom nhiều model qua NVIDIA MPS/Time-slicing để giảm 40–60% chi phí thuê GPU, đánh đổi bằng rủi ro thu hồi node đột ngột hoặc tăng `p95 latency` khi tranh chấp tài nguyên.
