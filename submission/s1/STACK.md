# Section 1 · Stack máy đo (`qwen`/local GPU)

## Chuỗi Stack từ Phần cứng đến Framework

```text
Hardware:     NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB VRAM, Compute Capability 8.6 / Ampere)
              4 CPU cores (WSL2), OS Linux 6.18.33.2-microsoft-standard-WSL2
    │
    ▼
Driver:       NVIDIA Driver 616.87 (WDDM/WSL2 bridge qua /dev/dxg và libcuda.so.1)
    │
    ▼
CUDA Runtime: CUDA 13.0 (nvidia-cuda-runtime 13.0.96, cuBLAS 13.1.1.3, cuDNN 9.20.0 / 92000)
    │
    ▼
Framework:    PyTorch 2.13.0+cu130 + TorchVision 0.28.0+cu130 (Python 3.12.3)
```

*(Ghi chú thực tế khi cài đặt: bản `torch 2.15.0+cu132` gặp lỗi `Segmentation fault` khi gọi `torch.cuda.is_available()` trên WSL2 với driver 616.87; hạ cấp về `torch 2.13.0+cu130` hoạt động ổn định và nhận GPU chính xác qua `python run.py check env`.)*

## Trả lời hai câu hỏi

1. **Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?**
   - **Lỗi:** `CUDA driver version is insufficient for CUDA runtime version` (hoặc `RuntimeError: Found no NVIDIA driver on your system` / `cudaErrorInsufficientDriver` mã lỗi 35).
   - **Tầng phát sinh:** Nằm ở giao tiếp giữa **CUDA Runtime** (trong wheel PyTorch) và **NVIDIA Kernel/User-Mode Driver** (`libcuda.so`). CUDA Runtime yêu cầu Driver API có phiên bản $\ge$ phiên bản tối thiểu mà bộ CUDA Toolkit của PyTorch cần.

2. **Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`sm_86`) sẽ ra sao?**
   - GPU của máy là RTX 3060 Laptop có Compute Capability `8.6` (`sm_86`, kiến trúc Ampere), thấp hơn Hopper (`sm_90`).
   - Khi chạy kernel chỉ biên dịch sẵn cubin cho `sm_90` mà không kèm PTX tương thích ngược, CUDA sẽ báo lỗi **`CUDA error: no kernel image is available for execution on the device`** (hoặc `cudaErrorNoKernelImageForDevice`). Nếu image có nhúng PTX ở mức thấp hơn hoặc bằng `sm_86`, driver mới có thể JIT-compile lại lúc chạy (gây tăng cold start).
