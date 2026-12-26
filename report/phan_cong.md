# Tuyên bố phân công — Nhóm 09 (Đề tài B4)

**Đề tài:** B4 — *Adam mạnh ở đâu và yếu ở đâu?*  
**Học phần:** Phương pháp số cho Khoa học Dữ liệu (Khoa Toán — Tin học, Trường ĐH KHTN, ĐHQG-HCM)  
**Nguyên tắc phân công:** Mỗi thành viên phụ trách chính một phương án tối ưu (cài đặt, kiểm chứng, thực nghiệm, phân tích và trình bày bảo vệ phương án đó), với khối lượng đóng góp dự kiến tương đương 25% mỗi người.

## 1. Bảng phân công theo phương án số học và sản phẩm

| MSSV | Họ tên | Phương án phụ trách | Các mô-đun mã nguồn và phần báo cáo phụ trách | Số commit |
| :--- | :--- | :--- | :--- | :---: |
| 24110256 | Trần Thái Toàn | **AdaGrad** | **Mã nguồn:** `src/optimizers/adagrad.py`, `src/problems/quadratic.py`, `src/problems/logistic.py`, `src/problems/tiny_gradient.py`, `src/problems/reference.py`, `config.yaml`, `scripts/run_all.py`, `Nhom09_DoAn.ipynb`, `data/README.md`.<br>**Báo cáo:** Mục 1 (Bài toán, dữ liệu và sự thật đối chứng), phần AdaGrad (Mục 2), kiểm chứng nghiệm đối chứng (Mục 3), số liệu & nhận xét AdaGrad (Mục 5). | Điền sau |
| 24110259 | Nguyễn Ngọc Thùy Trâm | **SGD (và GD)** | **Mã nguồn:** `src/optimizers/sgd.py`, `src/experiments/benchmark.py`, `src/analysis/complexity.py`, `src/analysis/memory.py`, `tests/` (chủ trì), `README.md`, `requirements.txt`.<br>**Báo cáo:** Phần GD và SGD (Mục 2), toàn bộ Mục 4 (Độ phức tạp và chi phí), phối hợp thí nghiệm nghịch ca SGD (Mục 6), dữ liệu so sánh chi phí (Mục 5). | Điền sau |
| 24110254 | Bùi Thành Tín | **Adam** | **Mã nguồn:** `src/optimizers/adam.py`, `tests/test_adam.py`, `src/experiments/adam_strength.py`, `src/experiments/adam_weakness.py`, `src/analysis/compare.py` (hình `H2`, bảng `B2`, `B3` — `decision.csv`).<br>**Báo cáo:** Phần Adam (Mục 2), Mục 5 (Ưu điểm và nhược điểm), Mục 6 (Bảng quyết định và thí nghiệm nghịch), Mục 8 (Hạn chế, dự đoán sai và điều sẽ làm khác), tổng hợp & biên tập toàn bộ `report/Nhom09_BaoCao.tex`. | Điền sau |
| 24110235 | Lê Mỹ Tài | **RMSProp** | **Mã nguồn:** `src/optimizers/rmsprop.py`, `src/experiments/epsilon_sweep.py`, `src/experiments/numerical_analysis.py`, `src/analysis/errors.py`, `src/analysis/bootstrap.py`, `src/analysis/diagnostics.py`, `src/analysis/plots.py`, `tests/test_rmsprop_analysis.py`.<br>**Báo cáo:** Phần RMSProp (Mục 2), Mục 3 (Độ chính xác và nguồn gốc sai số), Mục 7 (Định lượng bất định), phối hợp giải thích ảnh hưởng của $\varepsilon$ (Mục 5). | Điền sau |

## 2. Phân công kiểm tra chéo và trình bày bảo vệ

| Thành viên | Kiểm tra chéo phần của | Nội dung trình bày bảo vệ (tổng 20 phút) | Thời lượng |
| :--- | :--- | :--- | :---: |
| Trần Thái Toàn | Nguyễn Ngọc Thùy Trâm (thời gian, bộ nhớ, kiểm thử) | Giới thiệu bài toán, dữ liệu, nghiệm đối chứng và AdaGrad | 4 phút |
| Nguyễn Ngọc Thùy Trâm | Trần Thái Toàn (bộ sinh dữ liệu, đối chứng, lệnh chạy lại) | SGD, độ phức tạp lý thuyết, chi phí và độ dốc thực nghiệm | 5 phút |
| Lê Mỹ Tài | Bùi Thành Tín (công thức Adam, thí nghiệm nghịch, bảng quyết định) | RMSProp, khảo sát $\varepsilon$, gradient nhỏ, tách nguồn sai số và khoảng tin cậy | 5 phút |
| Bùi Thành Tín | Lê Mỹ Tài (khảo sát $\varepsilon$, phân tích sai số, bootstrap) | Adam, bảng kết quả chính, thí nghiệm nghịch, bảng quyết định và kết luận | 6 phút |

*Ghi chú: Tên người phụ trách trong cột `nguoi_phu_trach` của `results/ket_qua.csv` khớp với bảng trên (`sgd` — Nguyễn Ngọc Thùy Trâm; `adagrad` — Trần Thái Toàn; `rmsprop` — Lê Mỹ Tài; `adam` — Bùi Thành Tín).*
