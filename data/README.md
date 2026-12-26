# Nguồn gốc dữ liệu và giấy phép (`data/`)

Đồ án **B4 — Adam mạnh ở đâu và yếu ở đâu?** (Nhóm 09) sử dụng hoàn toàn **dữ liệu tổng hợp có kiểm soát** được sinh xác định từ hạt giống trong `config.yaml`, không tải tệp từ mạng khi chạy.

## Các bộ dữ liệu được sinh trong mã nguồn

| Bài toán | Mô-đun sinh dữ liệu | Tham số kiểm soát trong `config.yaml` | Mục đích thí nghiệm |
| :--- | :--- | :--- | :--- |
| **Bài toán A** — Hàm bậc hai có phổ Hessian đặt trước | `src/problems/quadratic.py` (`tao_bai_toan_bac_hai`) | `dim: 64`, `condition_numbers: [1, 100, 1000]`, `rotation_angles_deg: [0, 15, 30, 45]`, `rotation_mode: givens` | Khảo sát tác động của số điều kiện $\kappa(A)$ và phép xoay trực giao ($r_{\mathrm{off}}$) |
| **Bài toán B** — Hồi quy logistic $\ell_2$ trên dữ liệu thưa | `src/problems/logistic.py` (`tao_bai_toan_logistic`) | `n_samples: 1000`, `dim: 64`, `sparsities: [0.80, 0.95]`, `l2_reg: 0.01` | Khảo sát hành vi các thuật toán thích nghi khi ma trận đặc trưng có tỉ lệ phần tử bằng 0 cao |
| **Bài toán C** — Gradient rất nhỏ kéo dài | `src/problems/tiny_gradient.py` (`tao_bai_toan_gradient_nho`) | `dim: 64`, `deltas: [1e-6, 1e-8]`, `n_small_coords: 32`, `grad_threshold: 1e-6` | Khảo sát ảnh hưởng của $\varepsilon$ khi $\sqrt{\hat{v}_{t,i}} \ll \varepsilon$ |
| **Thí nghiệm nghịch 2** — Tổng hữu hạn đẳng hướng (ca SGD) | `src/problems/quadratic.py` (`tao_bai_toan_nghich_sgd`) | `dim: 64`, `c_values: [0.9, 1.1]`, `init_scale_min: 1e-2`, `init_scale_max: 1e2` | Kiểm chứng trường hợp Adam thua SGD đơn thuần |

## Tính xác định và giấy phép

- **Tính xác định:** Mọi nguồn ngẫu nhiên đều đi qua `numpy.random.default_rng(seed)` với hạt giống cơ sở `seed: 42` đọc từ `config.yaml`. Cùng một hạt giống luôn tạo ra dữ liệu giống hệt nhau.
- **Giấy phép:** Toàn bộ dữ liệu do nhóm tự sinh bằng công thức toán học phục vụ học tập và nghiên cứu học thuật trong học phần *Phương pháp số cho Khoa học Dữ liệu*, không chứa dữ liệu cá nhân (PII) và không phụ thuộc bản quyền bên thứ ba.
