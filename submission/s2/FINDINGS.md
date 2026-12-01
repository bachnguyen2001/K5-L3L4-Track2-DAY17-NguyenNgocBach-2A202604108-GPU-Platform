# Section 2 · Phân tích Cụm Worker, Sharding và Autoscaling

## 1. Đối chiếu Dự đoán (`predictions.yaml`) và Số đo Matrix (`n = 4` workers)

| Workload | Executor | Dự đoán | Thực đo (`matrix.json`) | Thời gian | Chênh lệch & Giải thích |
|---|---|---:|---:|---:|---|
| **W1** (Python thuần) | `threads` | 0,90× | **1,03×** | 1,84 s | Khớp: GIL khóa tuần tự bytecode Python, threads không thể chạy song song trên nhiều core. |
| **W1** (Python thuần) | `processes` | 3,20× | **2,81×** | 0,68 s | Thấp hơn nhẹ so với 3,2× do chi phí `spawn` process mới và pickle/IPC trên 4 core. |
| **W1** (Python thuần) | `async` | 0,95× | **0,99×** | 1,92 s | Khớp: Event loop đơn luồng không tăng tốc tác vụ CPU-bound. |
| **W2** (`sha256` C-ext) | `threads` | 3,40× | **2,78×** | 0,64 s | Thấp hơn dự đoán 3,4× do tranh chấp băng thông bộ nhớ/L3 cache trên 4 core khi băm 160 MB song song. |
| **W2** (`sha256` C-ext) | `processes` | 3,00× | **3,12×** | 0,57 s | Khớp gần sát: nhả GIL trong C nên chạy song song thực sự, quá trình tách biệt giảm chia sẻ cache contention. |
| **W2** (`sha256` C-ext) | `async` | 0,95× | **1,05×** | 1,69 s | Khớp: lời gọi đồng bộ trong event loop vẫn chặn các coroutine khác. |
| **W3** (IO 60 ms) | `threads` | 3,80× | **3,93×** | 1,49 s | Khớp: IO-bound nhả GIL khi chờ socket, đạt gần lý tưởng $4\times$. |
| **W3** (IO 60 ms) | `processes` | 3,20× | **3,94×** | 1,48 s | Nhanh hơn dự đoán (3,94× vs 3,20×) vì tổng thời gian chờ IO (5,85 s) lấn át chi phí `spawn` ban đầu. |
| **W3** (IO 60 ms) | `async` | 3,90× | **3,96×** | 1,48 s | Khớp: `asyncio.Semaphore(4)` chồng lấp thời gian chờ IO với overhead thấp nhất. |

---

## 2. Scaling W1 theo Định luật Amdahl (`scale_w1_processes.json`)

| Số process $n$ | Thời gian (s) | Speed-up $S(n)$ | Hiệu suất $S(n)/n$ | Hệ số $s$ (Amdahl) |
|---:|---:|---:|---:|---:|
| 1 | 1,974 | 1,00× | 100% | — |
| 2 | 1,142 | 1,73× | 86% | $0,157$ |
| 4 | 0,682 | 2,90× | 72% | $0,127$ |
| 8 | 0,715 | 2,76× | 34% | *(bão hòa)* |

- Với $n = 2, 4$, phần tuần tự không thể song song hóa (khởi tạo pool `spawn`, pickle tác vụ, thu gom kết quả) chiếm **$s \approx 12,7\% - 15,7\%$**.
- Khi tăng lên $n = 8$ trên máy chỉ có **4 CPU cores**, speed-up giảm từ `2,90× → 2,76×` và hiệu suất tụt xuống `34%` do quá tải core (context-switch và overhead quản lý 8 process).

---

## 3. Chia dữ liệu (`lab/s2/shard.py` & `results/s2/shard.json`)

- **Hai lỗi ban đầu:** (1) `shard_key` lấy mã kho (`HCM`, `HAN`...) bị lệch tải nặng về kho lớn; (2) `hash(key)` của Python thay đổi ngẫu nhiên giữa các process (`PYTHONHASHSEED`) làm mất và trùng kiện.
- **Sau khi sửa** (dùng toàn bộ `parcel_id` làm key và `zlib.crc32` để băm ổn định):
  - **6.000/6.000 kiện** được xử lý đúng 1 lần (`duplicates = 0`, `missing = 0`).
  - Phân bố trên 4 process: `1535, 1474, 1464, 1527` $\rightarrow$ **imbalance = `1,02×`** (đạt yêu cầu $\le 1,25$).

---

## 4. So sánh Autoscaler: `policy_cpu` vs `policy_queue`

Chạy mô phỏng trên cùng tải `seed = 1236`, `cold_s = 0,234 s` (từ `results/s1.json`):

| Chỉ số | `policy_cpu` (HPA theo CPU) | `policy_queue` (theo hàng đợi) | Nhận xét |
|---|---:|---:|---|
| **p95 wait** | **169,0 s** | **4,0 s** | Giảm **42,3×** thời gian chờ của request |
| **SLO violation rate** | 93,8% | 47,3% | Giảm mạnh tỷ lệ vi phạm SLO 2 s |
| **Worker-seconds** | 253,0 | 330,0 | Tăng nhẹ 1,30× tài nguyên để hấp thụ burst |
| **Late task seconds** | 161.980,0 | 1.430,0 | Giảm **113,3×** thời gian trễ tích lũy |
| **Tổng chi phí (`cost`)** | **32.649,0** | **616,0** | Tổng chi phí giảm **53,0×** |
| **Scale changes** | 0 | 5 | `cpu` không hề scale dù hàng đợi > 1.400 |

**Giải thích:** Vì workload của worker là **IO-bound**, khi hàng đợi tăng vọt lên > 1.400 kiện, `cpu` trung bình chỉ ở mức **15%** (thấp hơn ngưỡng 60% của HPA), nên `policy_cpu` đứng yên với 1 worker (`scale_changes = 0`). Ngược lại, `policy_queue` tính số worker cần thiết từ `(waiting + running) / (capacity * DECIDE_EVERY)`, bổ sung buffer khi hàng đợi tăng nhanh hơn năng lực hiện tại và giữ cửa sổ trễ vừa phải khi scale-down, giúp xả hàng đợi nhanh và giảm tổng chi phí từ `32.649 → 616,0`.
