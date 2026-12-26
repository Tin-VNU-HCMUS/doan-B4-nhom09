# Dự đoán trước khi chạy thực nghiệm — Nhóm 09 (Đề tài B4)

**Đề tài:** B4 — *Adam mạnh ở đâu và yếu ở đâu?*  
**Học phần:** Phương pháp số cho Khoa học Dữ liệu  
**Nhóm thực hiện:** Nhóm 09 (Trần Thái Toàn, Nguyễn Ngọc Thùy Trâm, Bùi Thành Tín, Lê Mỹ Tài)

> **Lưu ý nguyên tắc (Bước 2 — Mục 1.3 & 6.7):**  
> Các dự đoán dưới đây được lập dựa trên cơ chế số học của bốn thuật toán (**SGD/GD**, **AdaGrad**, **RMSProp**, **Adam**) trước khi chạy bảng thực nghiệm tổng hợp đầy đủ cả bốn thuật toán trong `results/ket_qua.csv`. Tệp này được giữ nguyên để đối chiếu trung thực trong **Mục 8 (Hạn chế, dự đoán sai và điều sẽ làm khác)** của báo cáo.

---

## 1. Bối cảnh và giả thiết chung

Bốn thuật toán được so sánh trên cùng tập bài toán, cùng điểm khởi tạo, cùng chuỗi chỉ số lô ngẫu nhiên, cùng ngân sách $K = 2000$ vòng lặp và cùng tiêu chuẩn dừng theo sai số tương đối:
$$e_t = \frac{\|x_t - x_{\mathrm{ref}}\|_2}{\|x_0 - x_{\mathrm{ref}}\|_2} \le \tau = 10^{-3}.$$

Về mặt cơ chế, điểm khác biệt cốt lõi là:
- **GD/SGD** dùng một bước học chung $\eta$ cho mọi tọa độ, nên chịu ràng buộc trực tiếp bởi độ cong lớn nhất $\lambda_{\max}(A)$ và bất biến dưới phép xoay trực giao.
- **AdaGrad, RMSProp, Adam** chia gradient cho ước lượng độ lớn gradient theo từng tọa độ ($\sqrt{G_t + \varepsilon}$, $\sqrt{v_t} + \varepsilon$, $\sqrt{\hat{v}_t} + \varepsilon$), đóng vai trò như một **bộ tiền điều kiện đường chéo (diagonal preconditioner)** rẻ tiền ($O(d)$ mỗi bước). Riêng **Adam** kết hợp thêm mômen bậc nhất $\hat{m}_t$ và hiệu chỉnh độ chệch ở các bước đầu.

---

## 2. Các dự đoán chi tiết theo từng đặc tính số học

### Dự đoán D1 — Hessian đường chéo có số điều kiện lớn ($\kappa(A) \in \{1, 10^2, 10^3\}$, $r_{\mathrm{off}} = 0$)
- **Dự đoán phương án thắng:** **Adam** (tiếp theo là **RMSProp**), thắng rõ rệt **GD/SGD** khi $\kappa(A)$ tăng từ $1$ lên $10^3$.
- **Lý do số học:** Với bài toán bậc hai $A = \mathrm{diag}(\lambda_1, \dots, \lambda_d)$, GD phải chọn $\eta < 2/\lambda_{\max}$ để không phân kỳ theo trục có độ cong lớn nhất, khiến hệ số co theo trục $\lambda_{\min}$ xấp xỉ $(\kappa - 1)/(\kappa + 1) \approx 0.998$ khi $\kappa = 1000$ (tốn hàng nghìn bước). Ngược lại, Adam chuẩn hóa mỗi tọa độ bởi $\sqrt{\hat{v}_{t,i}} + \varepsilon \propto |g_{t,i}|$, tạo ra bước học hiệu dụng lớn hơn nhiều lần ở trục có $\lambda_i$ nhỏ và nhỏ hơn ở trục có $\lambda_i$ lớn, đồng thời mômen bậc nhất $\hat{m}_t$ giúp giảm dao động và tăng tốc tiến về nghiệm.
- **Tiêu chí kiểm chứng:** So sánh số vòng lặp hội tụ trung bình và tỉ số bước học hiệu dụng $\text{eff\_lr}(\lambda_{\min}) / \text{eff\_lr}(\lambda_{\max})$ trên `quad_d64_k1000_ang0`.

### Dự đoán D2 — Thí nghiệm nghịch 1: Hessian xoay ($\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ\}$, giữ nguyên $\kappa(A) = 1000$)
- **Dự đoán hành vi:** Hiệu quả của **Adam** (và **RMSProp/AdaGrad**) sẽ **suy giảm rõ rệt** (tăng mạnh số vòng lặp để đạt $\tau = 10^{-3}$) khi góc xoay $\theta$ và đại lượng lệch đường chéo $r_{\mathrm{off}} = \|A - \mathrm{diag}(A)\|_F / \|A\|_F$ tăng; trong khi **GD** gần như **không đổi** số vòng lặp theo góc xoay.
- **Lý do số học:** Phép xoay trực giao $A_\theta = Q_\theta^\top D Q_\theta$ bảo toàn phổ trị riêng và số điều kiện $\kappa(A)$, đồng thời bảo toàn chuẩn Euclid nên quỹ đạo của GD chỉ bị xoay theo $Q_\theta^\top$ mà không đổi tốc độ hội tụ. Ngược lại, bộ tiền điều kiện của Adam chỉ tính phương sai theo từng trục tọa độ tiêu chuẩn; khi các phương riêng không còn trùng trục tọa độ ($r_{\mathrm{off}} > 0$), thành phần gradient của hai trục bị trộn lẫn, khiến tỷ lệ $\hat{m}_{t,i} / (\sqrt{\hat{v}_{t,i}} + \varepsilon)$ không còn triệt tiêu được chênh lệch độ cong theo các phương riêng.
- **Tiêu chí kiểm chứng:** Đối chiếu số vòng lặp của Adam và GD tại $\theta = 0^\circ$ so với $\theta = 15^\circ, 30^\circ, 45^\circ$ và quan sát quỹ đạo 2D trên đường đồng mức (hình `H2`).

### Dự đoán D3 — Thí nghiệm nghịch 2: Bài toán tổng hữu hạn đẳng hướng ($c_i \in \{0.9, 1.1\}$, $\kappa(A) = 1$, khởi tạo lệch thang)
- **Dự đoán phương án thắng:** **SGD** thắng áp đảo **Adam** (và cả **RMSProp/AdaGrad**) về cả số vòng lặp lẫn thời gian chạy thực tế.
- **Lý do số học:** Với $f_i(x) = \frac{c_i}{2}\|x - x^\star\|_2^2$ và $\eta = 1$, mỗi bước SGD thỏa $\|x_{t+1} - x^\star\|_2 = |1 - c_{i_t}|\|x_t - x^\star\|_2 = 0.1\|x_t - x^\star\|_2$, nên chỉ cần **3 bước** là đạt sai số tương đối $10^{-3}$ bất kể các tọa độ khởi tạo lệch thang lớn đến $10^2$. Trong khi đó, phép chia $\hat{m}_{t,i} / (\sqrt{\hat{v}_{t,i}} + \varepsilon)$ của Adam triệt tiêu độ lớn của gradient, làm mỗi bước di chuyển bị giới hạn xấp xỉ $\eta$ theo từng tọa độ; do đó các tọa độ cách nghiệm cỡ $10^2$ cần hàng trăm vòng lặp mới đi tới đích, cộng thêm chi phí tính $m_t, v_t$ đắt hơn mỗi bước.
- **Tiêu chí kiểm chứng:** So sánh số vòng lặp, thời gian thực tế và khoảng tin cậy bootstrap ghép cặp 95% của hiệu số bước $D_s = \min(K_{A,s}, K) - \min(K_{S,s}, K)$ trên `sgd_ce_d64`.

### Dự đoán D4 — Hồi quy logistic $\ell_2$ trên dữ liệu thưa (độ thưa 80% và 95%)
- **Dự đoán phương án thắng:** **Adam** và **RMSProp** vượt trội **SGD** khi độ thưa tăng lên 95%; **AdaGrad** khởi đầu tốt trên dữ liệu thưa nhưng có thể chậm dần về cuối so với Adam/RMSProp nếu số vòng lặp lớn.
- **Lý do số học:** Khi 95% phần tử của ma trận đặc trưng bằng 0, nhiều tọa độ có gradient rất nhỏ hoặc ít được cập nhật. Các thuật toán thích nghi giữ bước học hiệu dụng lớn cho các tọa độ thưa này, giúp giảm sai số đồng đều hơn SGD. Tuy nhiên, AdaGrad cộng dồn $G_t = G_{t-1} + g_t \odot g_t$ đơn điệu tăng nên bước học hiệu dụng suy giảm theo thời gian, còn trung bình trượt hàm mũ của RMSProp/Adam tránh được hiện tượng tắt bước học quá sớm.
- **Tiêu chí kiểm chứng:** So sánh số vòng lặp, sai số trung vị và độ phân tán trên `logit_n1000_d64_sp80` và `logit_n1000_d64_sp95`.

### Dự đoán D5 — Gradient rất nhỏ kéo dài ($\delta \in \{10^{-6}, 10^{-8}\}$) và độ nhạy theo $\varepsilon \in \{10^{-10}, 10^{-8}, 10^{-6}, 10^{-4}\}$
- **Dự đoán hành vi:**
  1. Khi $R_{t,i} = \sqrt{\hat{v}_{t,i}} / \varepsilon \ll 1$, thành phần $\varepsilon$ chi phối mẫu số làm bước cập nhật của Adam/RMSProp suy biến về dạng $\Delta x_{t,i} \approx -(\eta/\varepsilon)\hat{m}_{t,i}$ (mất khả năng khuếch đại bước học cho tọa độ độ cong nhỏ).
  2. Với $\delta = 10^{-8}$ và $\varepsilon$ lớn ($10^{-4}$ hoặc $10^{-6}$), các tọa độ thuộc nhóm `small` sẽ dịch chuyển rất chậm và để lại sai số tọa độ lớn sau $K = 2000$ bước (thậm chí không hội tụ dù chuẩn gradient đã rất nhỏ).
  3. Giảm $\varepsilon$ xuống $10^{-10}$ giúp cải thiện rõ rệt tốc độ hội tụ trên tọa độ gradient nhỏ, nhưng có thể làm tăng độ nhạy với sai số làm tròn khi chuyển từ `float64` sang `float32`.
- **Tiêu chí kiểm chứng:** Đường cong hội tụ theo $\varepsilon$ (hình `H5`), tỉ số $R_{t,i}$ và sai số theo từng nhóm tọa độ `normal` vs `small` (hình `H6`), cùng sai lệch quỹ đạo $\|x_t^{32} - x_t^{64}\|_2$.

### Dự đoán D6 — Độ phức tạp thực nghiệm theo kích cỡ $d \in \{64, 128, 256, 512\}$
- **Dự đoán độ dốc log–log:**
  - Về **bộ nhớ trạng thái thuật toán**: tăng tuyến tính $O(d)$ với mọi thuật toán, trong đó bộ nhớ riêng của Adam ($\approx 2$ vector trạng thái $m, v$) lớn gấp đôi AdaGrad/RMSProp ($\approx 1$ vector) và lớn hơn SGD ($0$ vector trạng thái); tuy nhiên với bài toán bậc hai ma trận đặc, bộ nhớ dữ liệu $A \in \mathbb{R}^{d \times d}$ tăng $O(d^2)$ sẽ chi phối tổng bộ nhớ đỉnh ở $d$ lớn.
  - Về **thời gian mỗi bước**: chi phí cập nhật của Adam đắt nhất (nhiều phép toán mảng nhất) và SGD rẻ nhất; khi tính gradient $Ax - b$ với ma trận đặc, chi phí $O(d^2)$ chi phối khi $d$ lớn nên độ dốc thực nghiệm $\hat{p}$ của $\log T(d)$ theo $\log d$ kỳ vọng tiệm cận $2$ (có thể nhỏ hơn $2$ ở các kích cỡ $d = 64, 128$ do chi phí thông dịch Python cố định trên mỗi vòng lặp).
- **Tiêu chí kiểm chứng:** Độ dốc hồi quy $\hat{p}$ trên đồ thị log–log thời gian và bộ nhớ (hình `H7`).

---

## 3. Bảng tóm tắt dự đoán để đối chiếu ở Mục 8

| Mã | Bài toán / Đặc tính số học | Phương án dự đoán thắng | Cơ chế chính giải thích dự đoán |
|---|---|---|---|
| **D1** | Hessian chéo, $\kappa(A) = 1000$, $r_{\mathrm{off}} = 0$ | **Adam** (hơn GD/SGD rõ rệt) | Tiền điều kiện đường chéo theo từng tọa độ + mômen bậc nhất |
| **D2** | Hessian xoay, $\kappa(A) = 1000$, $r_{\mathrm{off}} > 0$ | **Adam suy giảm mạnh**; GD bất biến theo góc xoay | Tiền điều kiện đường chéo không bất biến dưới phép xoay trực giao |
| **D3** | Ca nghịch đẳng hướng $c_i \in \{0.9, 1.1\}$, $\kappa = 1$ | **SGD** thắng áp đảo Adam | SGD co $0.1\times$/bước; Adam bị giới hạn bước $\approx \eta$ ở tọa độ lệch thang lớn |
| **D4** | Hồi quy logistic $\ell_2$, độ thưa 80%–95% | **Adam / RMSProp** > AdaGrad > SGD | Bước học thích nghi giữ tốc độ cho đặc trưng thưa; trung bình trượt tránh tắt bước học |
| **D5** | Gradient nhỏ kéo dài ($\delta = 10^{-8}$) & quét $\varepsilon$ | **$\varepsilon$ nhỏ** ($10^{-10}$) hội tụ tốt hơn $\varepsilon$ lớn ($10^{-4}$) | Khi $\sqrt{\hat{v}_{t,i}} \ll \varepsilon$, mẫu số bị $\varepsilon$ chi phối làm mất thích nghi |
| **D6** | Quét kích cỡ $d \in \{64, 128, 256, 512\}$ | **SGD** rẻ nhất/bước, **Adam** đắt nhất/bước; $\hat{p} \approx 2$ với ma trận đặc | Cập nhật trạng thái $O(d)$, nhân ma trận–vector $O(d^2)$ chi phối ở $d$ lớn |
