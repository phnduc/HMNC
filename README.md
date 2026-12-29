# Học máy nâng cao (004295) – Đề 1: Phát hiện giao dịch gian lận thẻ tín dụng

Dự án cài đặt hoàn toàn từ đầu bằng **NumPy thuần** (không dùng autograd hay thư viện học sâu cho các thuật toán lõi) phục vụ Báo cáo chuyên đề kết thúc học phần **Học máy nâng cao (Mã HP: 004295)** – Khoa CNTT, Trường Đại học Điện lực (GVHD: TS. Đặng Hoàng Anh).

Thực hiện đầy đủ **Khối B1–B10**, **Yêu cầu riêng R1–R4**, **Phụ lục A (Tính tay đối chiếu B7.1–B7.3)** và **Điểm thưởng Mục 6.5 (NAG/Adam & Kiểm định thống kê Paired Bootstrap / McNemar)** cho **Đề 1 – Credit Card Fraud Detection (ULB, 2013)**.

---

## 1. Cấu trúc thư mục chuẩn (Phụ lục 2)

```text
BCCD_HMNC/
├── HMNC_BCCD_N01_De1.docx          # Báo cáo Word chính thức (A4, TNR 13pt, giãn 1,3, ~31 trang chính + Phụ lục A–D)
├── HMNC_BCCD_N01_De1_Slide.pptx    # Slide bảo vệ 12 phút (đúng 15 trang chiếu 16:9 kèm Speaker Notes)
├── README.md                       # Tài liệu hướng dẫn tái lập và truy vết kết quả
├── requirements.txt                # Danh sách thư viện kèm phiên bản
├── run_all.py                      # Chạy toàn bộ pipeline tái lập (B1–B10, R1–R4, Phụ lục A)
├── app.py                          # Giao diện tương tác FraudShield AI (Streamlit + Plotly, 10 trang)
├── app_classic.py                  # Bản giao diện sáng cổ điển (dự phòng)
├── data/
│   ├── creditcard.csv              # Tập dữ liệu gốc ULB 2013 (31 cột, 284.807 dòng, 143,84 MB)
│   └── download_data.py            # Tải/kiểm tra bản 31 cột có Time gốc + tính SHA-256
├── src/
│   ├── data_prep.py                # Khối B1: Từ điển dữ liệu 31 cột, lọc trùng 2 cấp, chia 60/20/20, Z-score fit Train
│   ├── features.py                 # Khối B6: Fisher Ratio, 6 đặc trưng miền không rò rỉ, PCANumpy, LDANumpy, Chọn đặc trưng 3 họ
│   ├── optim_linear.py             # Khối B3: Logistic Weighted BCE + L2 (6 biến thể GD), cùng khởi tạo/eta, Hessian kappa, grad_check
│   ├── perceptron.py               # Khối B4: PLA & Pocket (x_tilde=(x,1)), LP tách tuyến tính [3], bất biến eta, 5 seeds
│   ├── mlp.py                      # Khối B5: MLP NumPy (BP1–BP4, Inverted Dropout), grad_check 2 kiến trúc, Vanishing Gradient
│   ├── evaluate.py                 # Khối B8–B9: R1–R4, Bayes [4], SMOTE NumPy, Bootstrap 95% CI, Paired Bootstrap & McNemar, PSI
│   ├── hand_calc.py                # Khối B7 (Phụ lục A): Tính tay B7.1(a) eta=0,1, B7.1(b) x_tilde=(x,1), B7.2 mẫu #1, B7.3 PCA/LDA
│   ├── plotting.py                 # Xuất 16 biểu đồ học thuật chuẩn báo cáo (180 DPI) tại results/figures/
│   └── report_gen.py               # Tự động sinh tóm tắt đối chiếu results/BAO_CAO_CHI_TIET.md
└── results/
    ├── figures/                    # 16 biểu đồ PNG chất lượng cao (fig01..fig16)
    ├── tables/                     # 22 bảng CSV kết quả & hand_calc_appendix_A.txt
    ├── artifacts.joblib            # Toàn bộ mô hình NumPy đã huấn luyện phục vụ app.py
    ├── hand_calc_details.json      # Dữ liệu JSON chi tiết từng bước tính tay B7.1–B7.3``
    ├── summary.json                # Tổng hợp các chỉ số kiểm chứng, SHA-256, thời gian chạy
    └── BAO_CAO_CHI_TIET.md         # Báo cáo kỹ thuật Markdown tổng hợp
```

---

## 2. Nguồn dữ liệu, thông số môi trường và tính toàn vẹn

- **Nguồn dữ liệu**: Credit Card Fraud Detection – Machine Learning Group, ULB (9/2013), bản đầy đủ **31 cột** (`Time, V1..V28, Amount, Class`), **284.807 giao dịch** (`492` gian lận = `0,1727%`, tỉ lệ `1 : 578`).
- **Kích thước tệp**: `143,84 MB` (`data/creditcard.csv`).
- **Mã băm SHA-256**: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
- **Môi trường kiểm thử**: Python `3.9.6` (macOS arm64), `numpy==2.0.2`, `pandas==2.3.3`, `scipy==1.13.1`, `scikit-learn==1.6.1`, `matplotlib==3.9.4`, `joblib==1.5.3`.

---

## 3. Hướng dẫn cài đặt và chạy tái lập

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ quy trình thực nghiệm với SEED = 2026 + G (Nhóm G=01 -> SEED = 2027)
python run_all.py --seed 2027

# 3. (Tùy chọn) Mở giao diện minh họa tương tác
streamlit run app.py
```

- **Thời gian chạy thực tế (`run_all.py --seed 2027`)**: `472,79 giây` (~`7,88 phút`, nằm sâu dưới giới hạn `60 phút`).
- Toàn bộ kết quả đều hoàn toàn xác định với `--seed 2027` và **không có rò rỉ tập Test** (toàn bộ chọn đặc trưng, khảo sát siêu tham số, ablation, chọn số chiều PCA và tối ưu ngưỡng $\tau$ đều thực hiện duy nhất trên tập Validation).

---

## 4. Kết quả kiểm chứng chính (`SEED = 2027`)

| Hạng mục kiểm chứng | Kết quả thực tế | Yêu cầu đề bài | Trạng thái |
| :--- | :--- | :--- | :---: |
| Lọc trùng lặp 2 cấp (`B1` & `4.2.g`) | Loại `1.081` trùng 31 cột + `2.281` trùng `(V1..V28, Amount)` vắt tập (`overlap = 0`) | Không để bản trùng nằm ở 2 tập khác nhau | **ĐẠT** |
| Xác nhận mốc `Time = 0 ≈ 0h00` | Đáy `4h` sáng (`2.204` gd) vs Đỉnh `21h` (`17.629` gd), Ngày/Đêm = `4,07x` | Kiểm tra phân bố mật độ theo giờ | **ĐẠT** |
| `PCANumpy` vs `sklearn` (`B6.3`) | $\Delta\lambda_{\max} = 7,99 \times 10^{-15}$, $\Delta\text{EVR}_{\max} = 2,22 \times 10^{-16}$ | Sai khác $< 10^{-6}$ | **ĐẠT** |
| `grad_check` Logistic (`B3.4a`) | Sai số tương đối $= 8,12 \times 10^{-11}$ | $< 10^{-6}$ | **ĐẠT** |
| Logistic NumPy vs `sklearn` (`B3.4b`) | $|\Delta \text{Val AP}| = 0,00300$ (khớp $C = 1/(N\lambda)$) | $\le 0,005$ | **ĐẠT** |
| `grad_check` MLP 2 kiến trúc (`B5.2`) | Max sai số tương đối $= 8,08 \times 10^{-10}$ (cả 5 tầng) | $< 10^{-6}$ | **ĐẠT** |
| Kiểm chứng LP & bất biến $\eta$ (`B4`) | `LP Separable = False`; $\|\tilde{w}(10)\|/\|\tilde{w}(1)\| = 10,000000$ (`100%` khớp) | Chứng minh LP & $\eta$-invariance | **ĐẠT** |
| Tính tay đối chiếu Phụ lục A (`B7`) | Sai khác lớn nhất so với mã nguồn $= 1,42 \times 10^{-14}$ | $\le 10^{-4}$ | **ĐẠT** |
| Mô hình đứng đầu Test (`R1`) | `MLP_Numpy_FE`: **AP = 0,8227**, **ROC = 0,9844**, **P@0,1% = 96,43%**, **R@0,5% = 86,49%** | Vượt Logistic có ý nghĩa thống kê ($p = 0,040$) | **ĐẠT** |
| Hiệu chỉnh Bayes `[4]` (`R3`) | `Undersampling_Calibrated_[4]`: **Brier = 0,00040**, **ECE = 0,00036**, **F1@0,5 = 0,8000** | Cải thiện độ tin cậy & chi phí `R2` (`-14,69%` tại $c=2€$) | **ĐẠT** |

---

## 5. Ánh xạ Khối yêu cầu tới Bảng và Hình trong `results/`

| Khối | Chương báo cáo | Bảng CSV tại `results/tables/` | Hình PNG tại `results/figures/` |
| :--- | :--- | :--- | :--- |
| **B1** | Chương 1 | `b1_data_dictionary.csv`, `b1_dataset_summary.csv` | `fig01_b1_eda_chronological.png`, `fig13_b1_eda_diurnal_and_topv.png` |
| **B6** | Chương 3 | `b6_high_correlations.csv`, `b2_fisher_scores.csv`, `b2_domain_features_stats.csv`, `b2_pca_variance.csv`, `b6_pca_reconstruction_mse.csv`, `b6_pca_loadings_pc1_pc2.csv`, `b6_feature_selection_summary.csv`, `b6_four_feature_sets_hughes.csv` | `fig02_b2_fisher_domain_features.png`, `fig03_b2_pca_lda_projection.png`, `fig14_b6_feature_selection_hughes.png` |
| **B3** | Chương 4 (1) | `b3_same_init_lr_updates.csv`, `b3_optimizers_comparison.csv`, `b3_lr_sweep.csv`, `b3_logistic_weights.csv` | `fig04_b3_gd_optimizers.png`, `fig05_b3_lr_sweep_and_weights.png` |
| **B4** | Chương 4 (2) | `b4_perceptron_summary.csv` | `fig06_b4_perceptron_pocket.png`, `fig15_b4_decision_boundaries_2d.png` |
| **B5** | Chương 5 | `b5_grad_check_architectures.csv`, `b5_mlp_init_ablation.csv`, `b5_mlp_arch_ablation.csv`, `b5_mlp_ablations.csv` | `fig07_b5_mlp_symmetry_ablations.png`, `fig16_b5_arch_vanishing_regularization.png` |
| **B8 (R1–R4)** | Chương 6 (1) | `r1_models_comparison.csv`, `r2_cost_sensitive_results.csv`, `r3_imbalance_calibration.csv`, `r4_pca_anomaly_detection.csv`, `r4_label_efficiency.csv` | `fig08_r1_models_comparison.png`, `fig09_r2_cost_sensitive.png`, `fig10_r3_calibration.png`, `fig11_r4_anomaly_label_eff.png` |
| **B9 & 6.5** | Chương 6 (2) | `b8_bootstrap_ci.csv`, `b9_statistical_tests.csv`, `b8_psi_drift.csv`, `b8_error_analysis_10_samples.csv` | `fig12_b8_robustness_drift_errors.png` |
| **B7** | Phụ lục A | `hand_calc_appendix_A.txt` (và `results/hand_calc_details.json`) | *(Hiển thị tương tác tại Trang 10 của `app.py`)* |
