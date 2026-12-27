<div align="center">

# B4. Adam mạnh ở đâu và yếu ở đâu?

</div>


<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-2.5.4-013243?style=flat&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-1.18.1-8CAAE6?style=flat&logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/Matplotlib-3.11.2-11557C?style=flat&logo=matplotlib&logoColor=white" alt="Matplotlib">
  <img src="https://img.shields.io/badge/pytest-9.2.0-0A9EDC?style=flat&logo=pytest&logoColor=white" alt="pytest">
  <img src="https://img.shields.io/badge/%C4%90%E1%BB%81%20t%C3%A0i-B4%20%28H%C6%B0%E1%BB%9Bng%20B%29-0056D2?style=flat" alt="Đề tài B4">
  <img src="https://img.shields.io/badge/Nh%C3%B3m-09-brightgreen?style=flat" alt="Nhóm 09">
</p>

<p align="center">
  <b>Đồ án cuối kỳ · Phương pháp số cho Khoa học Dữ liệu</b><br>
  Khoa Toán - Tin học, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM · Nhóm 09 · Đề tài B4 (Hướng B - Thuật toán tối ưu hàm mất mát)
</p>

Trong đề tài này, nhóm khảo sát hiệu quả số học của thuật toán tối ưu **Adam** trong tương quan đối chiếu với **SGD (và GD)**, **AdaGrad** và **RMSProp** trên ba họ bài toán có đặc tính số học điều khiển được cùng hai thí nghiệm nghịch. Toàn bộ tham số và hạt giống ngẫu nhiên được quản lý tập trung qua tệp `config.yaml`, tách bạch dữ liệu, mã nguồn tính toán, kiểm thử và kết quả, đồng thời có thể tái lập toàn bộ thư mục `results/` bằng một lệnh duy nhất `python scripts/run_all.py --config config.yaml`.

Theo nguyên tắc nền của học phần, **mô hình và dữ liệu là biến cố định**, còn **biến độc lập là lựa chọn thuật toán tối ưu và tham số số học** (như hằng số $\varepsilon$, kiểu dữ liệu `float64`/`float32`). Kết quả chính của đồ án là quan hệ giữa lựa chọn số học ấy với ba đại lượng đo được: **sai số**, **chi phí tính toán** (số vòng lặp, thời gian thực tế, bộ nhớ đỉnh, độ dốc log-log) và **tính ổn định** qua nhiều hạt giống.

## Cau hoi nghien cuu

> **Câu hỏi trung tâm:**
> *Cơ chế điều chỉnh bước học theo từng tọa độ của Adam mang lại lợi thế trong những điều kiện số học nào (số điều kiện, độ thưa, gradient nhỏ kéo dài), gặp bất lợi ở đâu so với SGD (phép xoay hệ tọa độ, bài toán đẳng hướng), chi phí thời gian–bộ nhớ tăng theo kích cỡ bài toán ra sao, và hằng số* $\varepsilon$ *ảnh hưởng như thế nào đến độ chính xác và tính ổn định?*

### Câu hỏi cụ thể

| # | Câu hỏi | Thí nghiệm & Đầu ra chính |
|---|---|---|
| Q1 | Adam khác SGD/GD, AdaGrad và RMSProp ở cơ chế cập nhật nào? | Kiểm chứng tính tay 2 bước (`tests/`), phân tích bước học hiệu dụng, bảng `pros_cons.csv` (`B2`) |
| Q2 | Adam có lợi thế như thế nào trên bài toán có số điều kiện lớn và dữ liệu thưa? | E2 (Hessian chéo, `H1`), E4 (Logistic thưa, `H4`), bảng `decision.csv` (`B3`) |
| Q3 | Trong trường hợp nào Adam bất lợi hoặc thua SGD về số vòng lặp và thời gian thực tế? | E3 (Hessian xoay, `H2`), E7 (ca tổng hữu hạn đẳng hướng $c_i \in \{0.9, 1.1\}$), E8 (chi phí & độ phức tạp, `H3`, `H7`) |
| Q4 | Hằng số $\varepsilon$ và gradient rất nhỏ kéo dài ảnh hưởng ra sao đến độ chính xác và tính ổn định? | E5 (gradient nhỏ, `H6`), E6 (quét $\varepsilon$, `H5`), E9 (tách nguồn sai số `precision_errors.csv` & bootstrap `H8`) |

### Phạm vi & Kiểm soát thí nghiệm

- Trong cùng một cấu hình so sánh, cả bốn thuật toán dùng chung dữ liệu, điểm khởi tạo $x_0$, kiểu dữ liệu (`float64` làm chuẩn chính và `float32` để đối chiếu sai lệch độ chính xác số), ngân sách vòng lặp ($K = 2000$) và tiêu chuẩn dừng chung theo sai số tương đối so với nghiệm đối chứng:

  ```math
  e_t = \frac{\lVert x_t - x_{\mathrm{ref}} \rVert_2}{\lVert x_0 - x_{\mathrm{ref}} \rVert_2} \le \tau = 10^{-3}
  ```
- Trên 10 cấu hình thuộc ba họ bài toán A, B, C, cả bốn thuật toán chạy ở chế độ **toàn bộ gradient (`full_batch`)**; riêng trên **Thí nghiệm nghịch 2 (`sgd_ce_d64`)**, cả bốn thuật toán chạy ở chế độ **ngẫu nhiên (`stochastic`)** dùng chung cùng một chuỗi chỉ số lô `batch_indices`.
- Không thay đổi mô hình hay dữ liệu để tối ưu chất lượng học máy; mọi con số báo cáo đều truy ngược trực tiếp từ thư mục `results/`.

## Thanh vien va phuong an phu trach

Chi tiết phân công mã nguồn và báo cáo tại [report/phan_cong.md](report/phan_cong.md).

| Thành viên | MSSV | Phương án phụ trách | Trách nhiệm chính |
|---|---|---|---|
| **Trần Thái Toàn** | `24110256` | **AdaGrad** | Sinh 3 họ bài toán, nghiệm đối chứng, `config.yaml`, `scripts/run_all.py`, `Nhom09_DoAn.ipynb`, `data/README.md` |
| **Nguyễn Ngọc Thùy Trâm** | `24110259` | **SGD (và GD)** | Đo thời gian phân giải cao (`H3`), đo bộ nhớ đỉnh, phân tích độ phức tạp log–log (`H7`), chủ trì `tests/`, `README.md`, `requirements.txt` |
| **Bùi Thành Tín** | `24110254` | **Adam** | Thí nghiệm thuận, thí nghiệm nghịch (Hessian xoay `H2` & ca SGD), bảng ưu nhược điểm (`B2`), bảng quyết định (`B3`) và tổng hợp báo cáo |
| **Lê Mỹ Tài** | `24110235` | **RMSProp** | Khảo sát $\varepsilon$ (`H5`), chẩn đoán gradient nhỏ theo tọa độ (`H6`), tách nguồn sai số (`B4`) và khoảng tin cậy bootstrap (`H8`) |

## Ba ho bai toan va nghiem doi chung

Dữ liệu đầu vào được sinh tổng hợp có kiểm soát bằng hạt giống cố định trong `config.yaml` (không tải từ mạng trong lúc chạy):

| Họ bài toán | Mô tả toán học | Đặc tính số học đo được | Nghiệm đối chứng |
|---|---|---|---|
| **Bài toán A** (`quadratic.py`) | $`f(x) = \frac{1}{2}x^\top A x - b^\top x`$, $`A = Q^\top D Q \succ 0`$ | Số điều kiện $`\kappa(A) \in \{1, 10^2, 10^3\}`$; độ lệch đường chéo $`r_{\mathrm{off}} = \lVert A - \mathrm{diag}(A) \rVert_F / \lVert A \rVert_F`$ theo góc xoay Givens $`\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ\}`$ | Giải trực tiếp $`Ax^\star = b`$ bằng `numpy.linalg.solve` (`float64`), kiểm tra phần dư $`\lVert Ax_{\mathrm{ref}} - b \rVert_2`$ |
| **Bài toán B** (`logistic.py`) | $`f(w) = \frac{1}{n}\sum_{i=1}^n \log(1 + e^{-y_i x_i^\top w}) + \frac{\lambda}{2}\lVert w \rVert_2^2`$ | Độ thưa mục tiêu $`80\%, 95\%`$ (đo trực tiếp tỉ lệ phần tử bằng $`0`$) với $`n = 1000, d = 64, \lambda = 0.01`$ | Tối ưu bằng `scipy.optimize.minimize(..., method="L-BFGS-B")` (`float64`, `gtol=1e-12`), kiểm chứng cận lồi mạnh $`\lVert w_{\mathrm{ref}} - w^\star \rVert_2 \le \lVert \nabla f(w_{\mathrm{ref}}) \rVert_2 / \lambda`$ |
| **Bài toán C** (`tiny_gradient.py`) | $`f(x) = \frac{1}{2}\sum_{i=1}^d a_i (x_i - x_i^\star)^2`$, $`a_i \in \{1, \delta\}`$ | Độ cong nhỏ $`\delta \in \{10^{-6}, 10^{-8}\}`$ trên 32/64 tọa độ; chuỗi vòng lặp có $`\lvert g_{t,i} \rvert \le 10^{-6}`$ và tỉ số $`R_{t,i} = \sqrt{\hat{v}_{t,i}} / \varepsilon`$ | Nghiệm giải tích $`x^\star`$ đã biết chính xác |
| **Thí nghiệm nghịch 2** (`quadratic.py`) | Tổng hữu hạn $`f_i(x) = \frac{c_i}{2}\lVert x - x^\star \rVert_2^2`$, $`c_i \in \{0.9, 1.1\}`$ | Bài toán đẳng hướng $`\kappa = 1`$, khởi tạo lệch thang $`[10^{-2}, 10^2]`$, chuỗi chỉ số lô dùng chung | Nghiệm giải tích $`x^\star`$ và hệ số co lý thuyết $`0.1\times`$/bước của SGD khi $`\eta = 1`$ |

## Cach cai va cach chay

### 1. Tải kho và dựng môi trường

```powershell
git clone https://github.com/Tin-VNU-HCMUS/doan-B4-nhom09.git
cd doan-B4-nhom09

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Trên Linux hoặc macOS, kích hoạt môi trường bằng `source venv/bin/activate`.

### 2. Chạy lại toàn bộ thí nghiệm (một lệnh duy nhất)

```powershell
python scripts/run_all.py --config config.yaml
```

Lệnh trên sinh lại toàn bộ thư mục `results/` từ đầu gồm bảng gốc `results/ket_qua.csv`, các bảng tổng hợp trong `results/tables/`, các hình `H1`–`H8` trong `results/figures/` và nhật ký `results/run_log.txt`. Chương trình không truy cập mạng và không dùng đường dẫn tuyệt đối.

Chạy riêng các mô-đun khảo sát của Adam (nếu cần kiểm tra độc lập):

```powershell
python -m src.experiments.adam_strength --calibrate
python -m src.experiments.adam_weakness --lr 0.3
python -m src.analysis.compare
```

### 3. Chạy kiểm thử

```powershell
pytest -q
```

*(Tệp `pytest.ini` ở thư mục gốc đã cấu hình `pythonpath = .` nên chạy trực tiếp `pytest -q` từ thư mục gốc.)*

### 4. Thời gian chạy đã đo

| Lệnh kiểm tra | Thời gian đo được | Giới hạn yêu cầu | Môi trường đo |
|---|---|---|---|
| `python scripts/run_all.py --config config.yaml` | `111.514` giây (~1.9 phút, ghi tại `results/run_log.txt`) | < 15 phút trên CPU | Windows 11 (CPU), Python 3.13.5 (đã kiểm chứng chạy sạch trên Python 3.13+) |
| `pytest -q` | `22 passed, 4 subtests passed` (~51.14 giây) | < 3 phút trên CPU | Windows 11 (CPU), `pytest 9.2.0` |

## Thu vien va phien ban dung cho phan thuat toan

- **Cài đặt 4 thuật toán tối ưu (`SGD/GD`, `AdaGrad`, `RMSProp`, `Adam`):** Nhóm **tự cài đặt trực tiếp từ công thức toán học** trong `src/optimizers/` dựa trên phép toán mảng/vector của **`NumPy 2.5.4`** (không gọi các bộ tối ưu đóng gói sẵn như PyTorch hay scikit-learn).
- **Nghiệm đối chứng:** Sử dụng `numpy.linalg.solve` (`NumPy 2.5.4`) cho Bài toán A và `scipy.optimize.minimize(..., method="L-BFGS-B")` (`SciPy 1.18.1`) cho Bài toán B.

Toàn bộ thư viện kèm phiên bản cố định được lưu trong [requirements.txt](requirements.txt):

| Thư viện | Phiên bản | Vai trò trong đồ án |
|---|---|---|
| `numpy` | `2.5.4` | Nền tảng cài đặt 4 thuật toán tối ưu, sinh dữ liệu xác định (`default_rng`), nghiệm đối chứng bậc hai (`numpy.linalg.solve`) |
| `scipy` | `1.18.1` | Nghiệm đối chứng hồi quy logistic $\ell_2$ (`scipy.optimize.minimize(..., method="L-BFGS-B")`) và hàm `scipy.special.expit` |
| `PyYAML` | `6.0.5` | Đọc cấu hình thí nghiệm và hạt giống từ `config.yaml` |
| `matplotlib` | `3.11.2` | Vẽ và xuất các hình kết quả `.png` ($\ge 150$ dpi) |
| `pytest` | `9.2.0` | Chạy bộ kiểm thử tự động trong thư mục `tests/` |

## Cau truc thu muc

```text
doan-B4-nhom09/
├── README.md                         # hướng dẫn cài đặt, cách chạy, thời gian, thư viện, kết quả chính và hạn chế
├── requirements.txt                  # danh sách thư viện kèm phiên bản cố định
├── config.yaml                       # mọi tham số thí nghiệm và hạt giống ngẫu nhiên
├── pytest.ini                        # cấu hình pythonpath cho pytest
├── Nhom09_DoAn.ipynb                 # notebook tổng hợp gọi hàm từ src/ 
├── data/
│   └── README.md                     # ghi chú nguồn gốc và quy trình sinh dữ liệu tổng hợp
├── src/
│   ├── optimizers/                   # 4 thuật toán tối ưu tự cài đặt theo giao diện chung toi_uu/optimize
│   │   ├── sgd.py                    # GD toàn lô và SGD theo lô ngẫu nhiên
│   │   ├── adagrad.py                # AdaGrad 
│   │   ├── rmsprop.py                # RMSProp 
│   │   └── adam.py                   # Adam 
│   ├── problems/                     # 3 họ bài toán và nghiệm đối chứng
│   │   ├── quadratic.py              # bài toán bậc hai + Hessian xoay + ca nghịch SGD
│   │   ├── logistic.py               # hồi quy logistic chính quy hóa L2 trên dữ liệu thưa
│   │   ├── tiny_gradient.py          # bài toán gradient rất nhỏ kéo dài
│   │   └── reference.py              # giải và kiểm chứng nghiệm đối chứng
│   ├── experiments/                  # thiết kế và điều phối thí nghiệm
│   │   ├── adam_strength.py          # thí nghiệm thuận Hessian chéo & hiệu chỉnh lr Adam 
│   │   ├── adam_weakness.py          # thí nghiệm nghịch Hessian xoay (H2) & ca SGD 
│   │   ├── epsilon_sweep.py          # quét hằng số epsilon & hiệu chỉnh RMSProp 
│   │   ├── numerical_analysis.py     # tách nguồn sai số, chẩn đoán tọa độ & bootstrap 
│   │   └── benchmark.py              # đo thời gian phân giải cao (làm nóng, đo lặp) & vẽ H3 
│   └── analysis/                     # phân tích thống kê, độ phức tạp và trực quan hóa
│       ├── errors.py                 # tách sai số tối ưu / float32 vs float64 / tham chiếu
│       ├── bootstrap.py              # khoảng tin cậy bootstrap ghép cặp 95% & kiểm chứng độ phủ
│       ├── diagnostics.py            # theo dõi gradient nhỏ & tỉ số sqrt(v_hat)/eps
│       ├── plots.py                  # vẽ các đồ thị sai số, epsilon (H5), gradient nhỏ (H6), bootstrap (H8)
│       ├── complexity.py             # quét 4 kích cỡ d, hồi quy log–log thời gian/bộ nhớ & vẽ H7 
│       ├── memory.py                 # ước lượng bộ nhớ lý thuyết & đo bộ nhớ đỉnh qua tracemalloc 
│       └── compare.py                # tổng hợp bảng ưu nhược điểm (B2) và bảng quyết định (B3) 
├── scripts/
│   └── run_all.py                    # điểm vào duy nhất chạy toàn bộ thí nghiệm và sinh results/
├── tests/                            # bộ kiểm thử tự động (pytest)
│   ├── test_adam.py                  # kiểm chứng tính tay 2 bước và tính chất của Adam
│   ├── test_project_core.py          # kiểm thử GD/SGD, AdaGrad, 3 họ bài toán, đo thời gian/bộ nhớ & log–log
│   └── test_rmsprop_analysis.py      # kiểm thử RMSProp, bootstrap, tách sai số, chẩn đoán & tích hợp run_all
├── results/                          # sinh tự động từ mã nguồn, không sửa tay
│   ├── ket_qua.csv                   # bảng số liệu gốc 
│   ├── run_log.txt                   # nhật ký chạy và tổng thời gian thực tế
│   ├── tables/                       # các bảng tổng hợp CSV
│   └── figures/                      # các hình minh họa PNG (H1–H8 và hình phụ trợ)
└── report/
    ├── Nhom09_BaoCao.tex             
    ├── Nhom09_BaoCao.pdf             
    ├── du_doan.md                    # dự đoán ghi trước khi có số liệu thực nghiệm
    └── phan_cong.md                  # tuyên bố phân công 1 trang
```

### Luồng chạy tổng quát

```mermaid
flowchart LR
    CFG["config.yaml<br/>(tham số & hạt giống)"] --> RUN["scripts/run_all.py"]
    RUN --> PROB["src/problems/<br/>(A: Quadratic, B: Logistic,<br/>C: Tiny Grad, Counterexample)"]
    PROB --> REF["reference.py<br/>(nghiệm đối chứng)"]
    REF --> OPT["src/optimizers/<br/>(SGD/GD, AdaGrad, RMSProp, Adam)"]
    OPT --> CSV["results/ket_qua.csv"]
    CSV --> ANA["src/experiments/ & src/analysis/<br/>(sai số, bootstrap, độ phức tạp,<br/>ưu nhược điểm, bảng quyết định)"]
    ANA --> OUT["results/tables/*.csv<br/>results/figures/*.png"]
```

## Ket qua chinh

Toàn bộ con số dưới đây đều truy ngược trực tiếp từ thư mục `results/`:

| Hạng mục | Nguồn trong `results/` | Kết quả đo được |
|---|---|---|
| Kiểm chứng nghiệm đối chứng | `results/tables/reference_check.csv` | `11/11` cấu hình bài toán (A, B, C và ca nghịch SGD) đều có `ref_success = True` |
| Hessian chéo $\kappa = 1000$ (`quad_d64_k1000_ang0`) | `results/tables/decision.csv`, `results/figures/H1_quadratic_diag_error.png` | Hai thuật toán thích nghi theo tọa độ vượt trội GD: **AdaGrad** (`lr=1.0`) `10/10` hội tụ trong TB `22.8` bước (`0.23 ms`); **Adam** `10/10` (`122.6` bước, `1.50 ms`); RMSProp `4/10` (`1328.3` bước); GD `0/10` (`2000.0` bước, `med_err = 3.68e-03`) |
| Thí nghiệm nghịch 1 — Hessian xoay $45^\circ$ (`r_off = 0.7026`) | `results/tables/decision.csv`, `results/figures/H2_hessian_rotation_trajectory.png` | **Adam** chậm đi ~8.4 lần (từ `122.6` lên `1024.7` bước, `18.62 ms`) nhưng vẫn là phương án duy nhất đạt `10/10`; **AdaGrad** tụt từ `10/10` xuống `0/10` (`med_err = 1.87e-02`); **GD** giữ nguyên `med_err = 3.68e-03` (bất biến dưới phép xoay trực giao) |
| Dữ liệu thưa 95% (`logit_n1000_d64_sp95`, `actual_sp = 0.9494`) | `results/tables/decision.csv`, `results/figures/H4_logistic_sparsity.png` | Trên chế độ toàn lô chính quy hóa $\ell_2$: **GD** (bước học theo độ cong) `10/10` (`10.7` bước, `0.47 ms`); **AdaGrad** `10/10` (`23.5` bước, `1.07 ms`); **Adam** `10/10` (`122.9` bước, `4.10 ms`); RMSProp `0/10` (`2000.0` bước, `med_err = 4.87e-03`) |
| Gradient nhỏ kéo dài ($\delta = 10^{-8}$) & độ nhạy $\varepsilon$ | `results/tables/decision.csv`, `results/tables/epsilon_summary.csv`, `results/figures/H5_epsilon_sensitivity.png`, `results/figures/H6_tiny_gradient.png` | Với $\varepsilon = 10^{-8}$: **Adam** `10/10` (`121.9` bước, `1.40 ms`) và **RMSProp** `10/10` (`899.0` bước, `7.01 ms`), còn AdaGrad & GD `0/10`. Khi tăng $\varepsilon$ lên $10^{-6}$ hoặc $10^{-4}$ ($`\sqrt{\hat{v}_{t,i}} \ll \varepsilon`$), cả Adam lẫn RMSProp đều giảm về `0/10` (Adam có `med_err = 0.666` tại $\varepsilon = 10^{-4}$) |
| Thí nghiệm nghịch 2 — Ca đẳng hướng (`sgd_ce_d64`, $\kappa = 1$) | `results/tables/decision.csv`, `results/tables/bootstrap_adam_sgd.csv`, `results/figures/H8_bootstrap_adam_sgd.png` | **SGD** thắng áp đảo: `10/10` hội tụ sau TB `3.9` bước (`0.10 ms`, `med_err = 1.00e-04`), trong khi **Adam** cần `951.9` bước (`16.90 ms`) — chậm hơn ~244 lần về số bước (chênh lệch ghép cặp $\bar{D} = +948.0$ bước, CI bootstrap 95% `[945.5, 950.6]`); AdaGrad & RMSProp `0/10` |
| Độ ổn định tổng thể & bộ nhớ đỉnh TB (11 cấu hình) | `results/tables/pros_cons.csv`, `results/figures/H3_error_vs_time.png` | **Adam** là thuật toán duy nhất hội tụ `100.00%` (TB `405.2` bước, `9.680 ms`), tiếp theo AdaGrad `55.45%`, SGD/GD `45.45%`, RMSProp `35.45%`. Bộ nhớ đỉnh TB: SGD `7.75 KB` < AdaGrad `9.34 KB` < RMSProp `9.63 KB` < Adam `12.06 KB` (khớp số vector trạng thái `1, 2, 2, 3`) |
| Độ dốc log–log chi phí theo chiều $d \in \{64, 128, 256, 512\}$ | `results/tables/complexity_slopes.csv`, `results/figures/H7_complexity_loglog.png` | Bộ nhớ trạng thái lý thuyết $\hat{p} = 1.00$ ($R^2 = 1.000$, khớp $O(d)$); bộ nhớ đỉnh thực đo $`\hat{p} \approx 0.78\text{--}0.85`$ ($R^2 > 0.995$); bộ nhớ dữ liệu lõi $\hat{p} = 1.99$ ($R^2 = 1.000$, khớp $O(d^2)$); thời gian mỗi bước $`\hat{p} \approx 0.58\text{--}0.61`$ (riêng tính gradient $\hat{p} = 1.20$, $R^2 = 0.984$) |

## Han che da biet

1. **Tính xác định của thời gian và bộ nhớ (theo Mục 5.4 đặc tả):** Mọi nguồn ngẫu nhiên đều đi qua hạt giống cơ sở `seed: 42` trong `config.yaml`, nên hai lần chạy cùng cấu hình cho kết quả giống nhau tuyệt đối ở toàn bộ các cột số học (`sai_so`, `so_vong_lap`, `trang_thai`). Riêng `thoi_gian_s` và `bo_nho_byte` phụ thuộc trạng thái hệ điều hành, bộ đệm CPU và trình cấp phát bộ nhớ Python nên không thể xác định tuyệt đối; vì vậy nhóm đo tách riêng `tracemalloc` khỏi phép đo thời gian và báo cáo kèm độ phân tán trên 10 hạt giống (`summary.csv`) cũng như đo lặp có làm nóng (`benchmark.py`).
2. **Dữ liệu tổng hợp có kiểm soát:** Các bài toán được thiết kế nhằm cô lập từng đặc tính số học ($\kappa(A)$, $r_{\mathrm{off}}$, độ thưa, $\delta$) trên hàm lồi trơn có nghiệm đối chứng tin cậy, nên chưa phản ánh đầy đủ bề mặt mất mát phi lồi nhiều cực tiểu địa phương của mạng học sâu.
3. **Cơ chế bước học cố định:** Mỗi thuật toán thích nghi dùng một bước học cố định đã chọn trên tập hạt giống hiệu chỉnh riêng (`adagrad: 1.0`, `rmsprop: 0.01`, `adam: 0.3`), chưa xét lịch giảm bước học theo vòng lặp; trong khi đó phương án `sgd` sử dụng bước học theo độ cong (`full_batch_lr: curvature`) cho các cấu hình toàn lô và `lr: 1.0` cho ca nghịch tổng hữu hạn đẳng hướng `sgd_ce_d64` (đều cấu hình trong `config.yaml`).
4. **Ảnh hưởng chi phí cố định ở kích cỡ $d$ nhỏ:** Trong thí nghiệm độ phức tạp trên $d \in \{64, 128, 256, 512\}$, kích cỡ bài toán còn tương đối nhỏ nên chi phí cố định của vòng lặp Python, cache CPU và `tracemalloc` chiếm tỉ trọng lớn, làm độ dốc thực nghiệm $\hat{p}$ của thời gian mỗi bước và bộ nhớ đỉnh thấp hơn bậc tiệm cận lý thuyết ($O(d^2)$ cho phép nhân ma trận đặc và $O(d)$ cho trạng thái thuật toán).