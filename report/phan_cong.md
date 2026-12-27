<h1 align="center">Phân công của Nhóm 09</h1>

<div style="max-width: 820px; margin: 16px auto; padding: 18px 24px;
            background: #f5f8fc; color: #1f2937;
            border: 1px solid #d6e0ee; border-left: 5px solid #1d4ed8;
            border-radius: 8px; line-height: 1.7;">

  <p style="margin: 0 0 8px;">
    <b style="color: #1d4ed8;">Đề tài:</b>
    B4 — <i>Adam mạnh ở đâu và yếu ở đâu?</i>
  </p>

  <p style="margin: 0 0 8px;">
    <b style="color: #1d4ed8;">Học phần:</b>
    Phương pháp số cho Khoa học Dữ liệu
    (Khoa Toán — Tin học, Trường ĐH KHTN, ĐHQG-HCM)
  </p>

  <hr style="border: none; border-top: 1px solid #d6e0ee; margin: 12px 0;">

  <p style="margin: 0; text-align: justify;">
    <b style="color: #1d4ed8;">Nguyên tắc phân công:</b>
    Mỗi thành viên phụ trách chính một phương án tối ưu
    (cài đặt, kiểm chứng, thực nghiệm, phân tích và trình bày bảo vệ phương án đó),
    với khối lượng đóng góp dự kiến tương đương <b>25%</b> mỗi người.
  </p>
</div>

## 1. Bảng phân công theo phương án số học và sản phẩm

| MSSV | Họ tên | Phương án phụ trách | Các mô-đun mã nguồn và phần báo cáo phụ trách | Số commit |
| :--- | :--- | :--- | :--- | :---: |
| 24110256 | Trần Thái Toàn | **AdaGrad** | **Mã nguồn:** `src/optimizers/adagrad.py`, `src/problems/quadratic.py`, `src/problems/logistic.py`, `src/problems/tiny_gradient.py`, `src/problems/reference.py`, `config.yaml`, `scripts/run_all.py`, `Nhom09_DoAn.ipynb`, `data/README.md`.<br>**Báo cáo:** Mục 1 (Bài toán, dữ liệu và sự thật đối chứng), phần AdaGrad (Mục 2), kiểm chứng nghiệm đối chứng (Mục 3), số liệu & nhận xét AdaGrad (Mục 5). | 8 |
| 24110259 | Nguyễn Ngọc Thùy Trâm | **SGD (và GD)** | **Mã nguồn:** `src/optimizers/sgd.py`, `src/experiments/benchmark.py`, `src/analysis/complexity.py`, `src/analysis/memory.py`, `tests/` (chủ trì), `README.md`, `requirements.txt`.<br>**Báo cáo:** Phần GD và SGD (Mục 2), toàn bộ Mục 4 (Độ phức tạp và chi phí), phối hợp thí nghiệm nghịch ca SGD (Mục 6), dữ liệu so sánh chi phí (Mục 5). | 7 *(4 `Chammie23` + 3 `NguyenNgocThuyTram`)* |
| 24110254 | Bùi Thành Tín | **Adam** | **Mã nguồn:** `src/optimizers/adam.py`, `tests/test_adam.py`, `src/experiments/adam_strength.py`, `src/experiments/adam_weakness.py`, `src/analysis/compare.py` (hình `H2`, bảng `B2`, `B3` — `decision.csv`).<br>**Báo cáo:** Phần Adam (Mục 2), Mục 5 (Ưu điểm và nhược điểm), Mục 6 (Bảng quyết định và thí nghiệm nghịch), Mục 8 (Hạn chế, dự đoán sai và điều sẽ làm khác), tổng hợp & biên tập toàn bộ `report/Nhom09_BaoCao.tex`. | 6 |
| 24110235 | Lê Mỹ Tài | **RMSProp** | **Mã nguồn:** `src/optimizers/rmsprop.py`, `src/experiments/epsilon_sweep.py`, `src/experiments/numerical_analysis.py`, `src/analysis/errors.py`, `src/analysis/bootstrap.py`, `src/analysis/diagnostics.py`, `src/analysis/plots.py`, `tests/test_rmsprop_analysis.py`.<br>**Báo cáo:** Phần RMSProp (Mục 2), Mục 3 (Độ chính xác và nguồn gốc sai số), Mục 7 (Định lượng bất định), phối hợp giải thích ảnh hưởng của $\varepsilon$ (Mục 5). | 2 |

> **Ghi chú thống kê commit:** Thống kê theo `git shortlog -sn main` tại thời điểm hoàn thiện mã nguồn trước khi đính kèm bản PDF báo cáo cuối cùng (tổng cộng **23 commit** trên nhánh `main`: `Tran Thai Toan`: 8, `Tin-VNU-HCMUS`: 6, `Chammie23` + `NguyenNgocThuyTram`: 4 + 3 = 7, `lmytai`: 2).

