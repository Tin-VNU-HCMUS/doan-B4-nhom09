<div align="center">

# B4. Adam mạnh ở đâu và yếu ở đâu?

</div>


<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-2.5.4-013243?style=flat&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-1.18.1-8CAAE6?style=flat&logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/Matplotlib-3.11.2-11557C?style=flat&logo=matplotlib&logoColor=white" alt="Matplotlib">
  <img src="https://img.shields.io/badge/pytest-9.2.0-0A9EDC?style=flat&logo=pytest&logoColor=white" alt="pytest">
  <img src="https://img.shields.io/badge/De%20tai-B4%20%28Huong%20B%29-0056D2?style=flat" alt="De tai B4">
  <img src="https://img.shields.io/badge/Nhom-09-brightgreen?style=flat" alt="Nhom 09">
</p>

<p align="center">
  <b>Đồ án cuối kỳ · Phương pháp số cho Khoa học Dữ liệu</b><br>
  Khoa Toán — Tin học, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM · Nhóm 09 · Đề tài B4 (Hướng B — Thuật toán tối ưu hàm mất mát)
</p>

Trong đề tài này, nhóm em khảo sát hiệu quả số học của thuật toán tối ưu **Adam** trong tương quan đối chiếu với **SGD (và GD)**, **AdaGrad** và **RMSProp** trên ba họ bài toán có đặc tính số học điều khiển được cùng hai thí nghiệm nghịch. Toàn bộ thí nghiệm của nhóm em được điều khiển tập trung qua tệp `config.yaml`, tách bạch rõ dữ liệu, mã tính toán, kiểm thử và kết quả, đồng thời có thể chạy lại toàn bộ từ đầu chỉ bằng một lệnh duy nhất `python scripts/run_all.py --config config.yaml`.

Theo nguyên tắc nền của học phần, **mô hình và dữ liệu là biến cố định**, còn **biến độc lập là lựa chọn thuật toán tối ưu và tham số số học** (như $\varepsilon$, kiểu dữ liệu `float64`/`float32`). Kết quả chính của đồ án nhóm em là quan hệ giữa lựa chọn số học ấy với ba đại lượng đo được: **sai số**, **chi phí tính toán** (số vòng lặp, thời gian, bộ nhớ) và **tính ổn định** qua nhiều hạt giống.

## Cau hoi nghien cuu

> **Câu hỏi trung tâm:**
> *Cơ chế điều chỉnh bước học theo từng tọa độ của Adam mang lại lợi thế rõ rệt trong những điều kiện số học nào (số điều kiện, độ thưa), gặp bất lợi ở đâu so với SGD (phép xoay hệ tọa độ, bài toán đẳng hướng), và hằng số $\varepsilon$ cùng hiện tượng gradient rất nhỏ kéo dài ảnh hưởng như thế nào đến độ chính xác và tính ổn định?*

### Câu hỏi cụ thể

| # | Câu hỏi | Thí nghiệm & Đầu ra chính |
|---|---|---|
| Q1 | Adam khác SGD, AdaGrad và RMSProp ở cơ chế cập nhật nào? | Kiểm chứng tính tay 2 bước (`tests/`), phân tích bước học hiệu dụng |
| Q2 | Adam có lợi thế như thế nào trên bài toán có số điều kiện lớn và dữ liệu thưa? | E2 (Hessian chéo), E4 (Logistic thưa), hình `H1`, `H4` |
| Q3 | Trong trường hợp nào Adam thua SGD về số vòng lặp hoặc thời gian thực tế? | E3 (Hessian xoay, hình `H2`), E7 (ca tổng hữu hạn đẳng hướng $c_i \in \{0.9, 1.1\}$) |
| Q4 | Hằng số $\varepsilon$ và gradient rất nhỏ kéo dài ảnh hưởng ra sao đến độ chính xác và ổn định? | E5 (gradient nhỏ, hình `H6`), E6 (quét $\varepsilon$, hình `H5`), E9 (bootstrap `H8`) |

### Phạm vi & Kiểm soát thí nghiệm

- Trong cùng một cấu hình so sánh, bốn thuật toán dùng chung dữ liệu, điểm khởi tạo, chuỗi chỉ số lô ngẫu nhiên, kiểu dữ liệu (`float64`, đối chiếu `float32`), ngân sách vòng lặp ($K = 2000$) và tiêu chuẩn dừng chung theo sai số tương đối $e_t = \|x_t - x_{\mathrm{ref}}\|_2 / \|x_0 - x_{\mathrm{ref}}\|_2 \le \tau = 10^{-3}$.
- Không thay đổi kiến trúc mô hình hay dữ liệu để tối ưu độ chính xác học máy; mọi kết luận đều rút từ số liệu sinh tự động trong `results/`.

## Thanh vien va phuong an phu trach

Chi tiết đầy đủ xem tại [report/phan_cong.md](report/phan_cong.md).

| Thành viên | MSSV | Phương án phụ trách | Trách nhiệm chính |
|---|---|---|---|
| **Trần Thái Toàn** | `24110256` | **AdaGrad** | Sinh 3 họ bài toán, nghiệm đối chứng, `config.yaml`, `run_all.py`, notebook tổng hợp |
| **Nguyễn Ngọc Thùy Trâm** | `24110259` | **SGD (và GD)** | Đo thời gian, bộ nhớ đỉnh, phân tích độ phức tạp log–log, kiểm thử và `README.md` |
| **Bùi Thành Tín** | `24110254` | **Adam** | Thí nghiệm thuận, thí nghiệm nghịch (Hessian xoay, ca SGD), bảng quyết định và tổng hợp báo cáo |
| **Lê Mỹ Tài** | `24110235` | **RMSProp** | Khảo sát $\varepsilon$, chẩn đoán gradient nhỏ theo tọa độ, tách nguồn sai số và khoảng tin cậy bootstrap |

## Ba ho bai toan va doi chung

Dữ liệu đầu vào được sinh tổng hợp có kiểm soát bằng hạt giống cố định trong `config.yaml` (không tải từ mạng trong lúc chạy):

| Họ bài toán | Mô tả toán học | Đặc tính số học đo được | Nghiệm đối chứng |
|---|---|---|---|
| **Bài toán A** (`quadratic.py`) | $f(x) = \frac{1}{2}x^\top A x - b^\top x$, $A = Q^\top D Q \succ 0$ | Số điều kiện $\kappa(A) \in \{1, 10^2, 10^3\}$, độ lệch đường chéo $r_{\mathrm{off}} = \|A - \mathrm{diag}(A)\|_F / \|A\|_F$ theo góc xoay $\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ\}$ | Giải hệ $Ax^\star = b$ bằng `numpy.linalg.solve` (`float64`), kiểm tra phần dư $\|Ax_{\mathrm{ref}} - b\|_2$ |
| **Bài toán B** (`logistic.py`) | $f(w) = \frac{1}{n}\sum_{i=1}^n \log(1 + e^{-y_i x_i^\top w}) + \frac{\lambda}{2}\|w\|_2^2$ | Độ thưa mục tiêu $80\%, 95\%$ (đo trực tiếp tỉ lệ phần tử bằng $0$) | Tối ưu `scipy.optimize.minimize(..., method="L-BFGS-B")` (`float64`, `gtol=1e-12`), kiểm chứng cận lồi mạnh $\|w_{\mathrm{ref}} - w^\star\|_2 \le \|\nabla f(w_{\mathrm{ref}})\|_2 / \lambda$ |
| **Bài toán C** (`tiny_gradient.py`) | $f(x) = \frac{1}{2}\sum_{i=1}^d a_i (x_i - x_i^\star)^2$, $a_i \in \{1, \delta\}$ | Độ cong nhỏ $\delta \in \{10^{-6}, 10^{-8}\}$, chuỗi vòng lặp liên tiếp có $\|g_{t,i}\| \le 10^{-6}$ và tỉ số $R_{t,i} = \sqrt{\hat{v}_{t,i}}/\varepsilon$ | Nghiệm giải tích $x^\star$ đã biết chính xác |
| **Thí nghiệm nghịch 2** (`quadratic.py`) | Tổng hữu hạn $f_i(x) = \frac{c_i}{2}\|x - x^\star\|_2^2$, $c_i \in \{0.9, 1.1\}$ | Bài toán đẳng hướng $\kappa = 1$, điểm khởi tạo lệch thang $[10^{-2}, 10^2]$, chuỗi chỉ số lô dùng chung | Nghiệm giải tích $x^\star$ và hệ số co lý thuyết $0.1\times$/bước của SGD với $\eta = 1$ |

## Cach cai va cach chay

### 1. Tải kho và dựng môi trường

```powershell
git clone <duong-dan-kho-git-nhom-09>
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

Lệnh trên sinh lại toàn bộ thư mục `results/` từ đầu (bảng gốc `results/ket_qua.csv`, các bảng phụ trong `results/tables/`, các hình trong `results/figures/` và nhật ký `results/run_log.txt`). Chương trình không truy cập mạng và không dùng đường dẫn tuyệt đối.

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

## Cau truc thu muc

```text
doan-B4-nhom09/
├── README.md                         # hướng dẫn cài đặt, chạy, thư viện, kết quả chính và hạn chế
├── requirements.txt                  # danh sách thư viện kèm phiên bản cố định
├── config.yaml                       # mọi tham số thí nghiệm và hạt giống ngẫu nhiên
├── Nhom09_DoAn.ipynb                 # notebook tổng hợp gọi hàm từ src/
├── data/                             # ghi chú nguồn gốc và cách sinh dữ liệu
├── src/
│   ├── optimizers/                   # cài đặt 4 thuật toán tối ưu theo giao diện chung toi_uu/optimize
│   │   ├── sgd.py                    # GD và SGD (Trâm)
│   │   ├── adagrad.py                # AdaGrad (Toàn)
│   │   ├── rmsprop.py                # RMSProp (Tài)
│   │   └── adam.py                   # Adam (Tín)
│   ├── problems/                     # 3 họ bài toán và nghiệm đối chứng
│   │   ├── quadratic.py              # bài toán bậc hai + Hessian xoay + ca nghịch SGD
│   │   ├── logistic.py               # hồi quy logistic L2 trên dữ liệu thưa
│   │   ├── tiny_gradient.py          # bài toán gradient rất nhỏ kéo dài
│   │   └── reference.py              # giải nghiệm đối chứng (numpy.linalg.solve, L-BFGS-B)
│   ├── experiments/                  # thiết kế và điều phối các thí nghiệm
│   │   ├── adam_strength.py          # thí nghiệm thuận Hessian chéo & hiệu chỉnh lr Adam (Tín)
│   │   ├── adam_weakness.py          # thí nghiệm nghịch Hessian xoay (H2) & ca SGD (Tín)
│   │   ├── epsilon_sweep.py          # quét epsilon và hiệu chỉnh RMSProp (Tài)
│   │   ├── numerical_analysis.py     # tách nguồn sai số, chẩn đoán tọa độ, bootstrap (Tài)
│   │   └── benchmark.py              # đo chi phí thời gian & độ phức tạp (Trâm)
│   └── analysis/                     # phân tích thống kê, độ phức tạp và trực quan hóa
│       ├── errors.py                 # tách sai số tối ưu / float32 vs float64 / tham chiếu
│       ├── bootstrap.py              # khoảng tin cậy bootstrap ghép cặp 95%
│       ├── diagnostics.py            # theo dõi gradient nhỏ & tỉ số sqrt(v_hat)/eps
│       ├── plots.py                  # vẽ đồ thị sai số, epsilon, bootstrap
│       ├── complexity.py             # hồi quy độ dốc log-log thời gian (Trâm)
│       ├── memory.py                 # đo và phân tích bộ nhớ đỉnh (Trâm)
│       └── compare.py                # tổng hợp bảng ưu nhược điểm (B2) và bảng quyết định (B3) (Tín)
├── scripts/
│   └── run_all.py                    # điểm vào duy nhất chạy toàn bộ quy trình
├── tests/                            # bộ kiểm thử tự động (pytest)
│   ├── test_adam.py                  # kiểm chứng tính tay 2 bước và tính chất của Adam
│   └── test_rmsprop_analysis.py      # kiểm thử RMSProp, bootstrap, tách sai số, chẩn đoán
├── results/                          # sinh tự động từ mã nguồn, không sửa tay
│   ├── ket_qua.csv                   # bảng số liệu gốc (đủ 7 cột bắt buộc + 6 cột mở rộng)
│   ├── run_log.txt                   # nhật ký chạy và thời gian thực tế
│   ├── tables/                       # các bảng tổng hợp CSV (reference_check, decision, pros_cons, ...)
│   └── figures/                      # các hình minh họa PNG (>= 150 dpi)
└── report/
    ├── Nhom09_BaoCao.tex             # mã nguồn LaTeX báo cáo chính thức
    ├── Nhom09_BaoCao.pdf             # báo cáo chính thức (tối đa 10 trang)
    ├── du_doan.md                    # dự đoán trước khi chạy thực nghiệm (không sửa về sau)
    └── phan_cong.md                  # tuyên bố phân công 1 trang
```

### Luồng chạy tổng quát

```mermaid
flowchart LR
    CFG["config.yaml<br/>(tham số & hạt giống)"] --> RUN["scripts/run_all.py"]
    RUN --> PROB["src/problems/<br/>(A: Quadratic, B: Logistic,<br/>C: Tiny Grad, Counterexample)"]
    PROB --> REF["reference.py<br/>(nghiệm đối chứng)"]
    REF --> OPT["src/optimizers/<br/>(SGD, AdaGrad, RMSProp, Adam)"]
    OPT --> CSV["results/ket_qua.csv"]
    CSV --> ANA["src/experiments/ & src/analysis/<br/>(sai số, bootstrap, độ phức tạp,<br/>ưu nhược điểm, bảng quyết định)"]
    ANA --> OUT["results/tables/*.csv<br/>results/figures/*.png"]
```

## Thu vien va phien ban

Toàn bộ phiên bản được cố định trong [requirements.txt](requirements.txt):

| Thư viện | Phiên bản | Vai trò trong đồ án |
|---|---|---|
| `numpy` | `2.5.4` | Phép toán mảng/vector, sinh dữ liệu xác định (`default_rng`), nghiệm đối chứng bậc hai (`numpy.linalg.solve`) |
| `scipy` | `1.18.1` | Nghiệm đối chứng hồi quy logistic $\ell_2$ (`scipy.optimize.minimize(..., method="L-BFGS-B")`) |
| `PyYAML` | `6.0.5` | Đọc cấu hình từ `config.yaml` |
| `matplotlib` | `3.11.2` | Vẽ và lưu các đồ thị kết quả (`.png`) |
| `pytest` | `9.2.0` | Chạy bộ kiểm thử tự động trong `tests/` |


## Ket qua chinh

Toàn bộ con số dưới đây đều truy ngược trực tiếp từ thư mục `results/` (đủ 4 thuật toán, `440` dòng trong `results/ket_qua.csv`):

| Hạng mục | Nguồn trong `results/` | Kết quả đo được |
|---|---|---|
| Kiểm chứng nghiệm đối chứng | `results/tables/reference_check.csv` | `11/11` bài toán (A, B, C và ca nghịch SGD) đều có `ref_success = True` |
| Hessian chéo $\kappa = 1000$ (`quad_d64_k1000_ang0`) | `results/tables/decision.csv` | **Adam** thắng: `10/10` hội tụ, TB `122.6` bước (`3.45 ms`); AdaGrad `1441.8` bước (`8/10`); RMSProp `1328.3` bước (`4/10`); SGD `2000.0` bước (`0/10`, `med_err = 3.72e-03`) |
| Thí nghiệm nghịch 1 — Hessian xoay $45^\circ$ (`r_off = 0.7026`) | `results/tables/decision.csv`, `results/figures/H2_hessian_rotation_trajectory.png` | **Adam** chậm đi ~8.4 lần (từ `122.6` lên `1024.7` bước, `35.77 ms`); **SGD** giữ nguyên sai số `3.72e-03` (bất biến dưới phép xoay trực giao) |
| Dữ liệu thưa 95% (`logit_n1000_d64_sp95`) | `results/tables/decision.csv`, `results/figures/H4_logistic_sparsity.png` | **Adam** `10/10` (`122.9` bước, `9.04 ms`); AdaGrad `9/10` (`1092.3` bước); RMSProp & SGD `0/10` |
| Thí nghiệm nghịch 2 — Ca đẳng hướng (`sgd_ce_d64`, $\kappa = 1$) | `results/tables/decision.csv`, `results/figures/H8_bootstrap_adam_sgd.png` | **SGD** thắng áp đảo: `10/10` hội tụ sau TB `3.9` bước (`0.19 ms`, `med_err = 1.00e-04`), trong khi **Adam** cần `951.9` bước (`44.28 ms`) — chậm hơn ~244 lần về số bước |
| Tổng hợp chi phí & bộ nhớ đỉnh trung bình | `results/tables/pros_cons.csv`, `results/figures/H7_complexity_loglog.png` | Bộ nhớ đỉnh TB: SGD `7.90 KB` < AdaGrad `9.37 KB` < RMSProp `9.87 KB` < Adam `12.18 KB` (khớp số vector trạng thái 1, 2, 2, 3) |

## Moi truong va han che da biet

### Môi trường & Thời gian chạy

| Thành phần | Giá trị |
|---|---|
| Phiên bản Python | Python 3.13.5 |
| Hệ điều hành | Windows 11 (CPU) |
| Thời gian chạy `scripts/run_all.py` đã đo | `188.288` giây (~3.1 phút cho toàn bộ 4 thuật toán, bảng và hình `H1`–`H8`; giới hạn chính thức < 15 phút trên CPU) |
| Thời gian chạy `pytest -q` | `1.00` giây (`19 passed, 4 subtests passed`; giới hạn < 3 phút) |
| Hạt giống cơ sở (`seed`) | `42` (10 hạt giống thực nghiệm `1042..1051`, đọc từ `config.yaml`) |

### Hạn chế đã biết

1. **Tính không xác định của thời gian và bộ nhớ:** Kết quả số học (`sai_so`, `so_vong_lap`, `trang_thai`) hoàn toàn xác định giữa hai lần chạy cùng `config.yaml`, nhưng `thoi_gian_s` và `bo_nho_byte` phụ thuộc trạng thái hệ điều hành/CPU nên được báo cáo dưới dạng trung bình/trung vị kèm độ phân tán trên nhiều hạt giống.
2. **Dữ liệu tổng hợp có kiểm soát:** Các bài toán được thiết kế để cô lập từng đặc tính số học ($\kappa(A)$, $r_{\mathrm{off}}$, độ thưa, $\delta$), chưa phản ánh đầy đủ bề mặt mất mát phi lồi của mạng học sâu nhiều lớp.
3. **Bước học cố định theo từng thuật toán:** Trong cùng họ bài toán, mỗi thuật toán giữ cố định bước học đã chọn từ tập hạt giống hiệu chỉnh (riêng ca nghịch đẳng hướng `sgd_ce_d64` dùng `sgd_lr: 1.0` đọc từ `config.yaml` để kiểm chứng hệ số co lý thuyết $0.1\times$/bước của SGD).
