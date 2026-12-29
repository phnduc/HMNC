# BÁO CÁO THỰC NGHIỆM CHI TIẾT – ĐỀ 1: PHÁT HIỆN GIAO DỊCH GIAN LẬN THẺ TÍN DỤNG

> **Học phần**: Học máy nâng cao (`004295`) | **SEED**: `2027` (`2026 + G`) | **Nguồn dữ liệu**: `ulb_creditcard_csv_31col` | **Thời gian chạy**: `472.79s`

---

## Chương 1 (Khối B1) – Tổng quan bài toán, Làm sạch chống rò rỉ & Chia tập theo thời gian 60/20/20
- Dữ liệu gốc ULB: **284,807** giao dịch (31 cột, **492** gian lận = `0,1727%`), giá trị khuyết: **0**.
- Loại bỏ **1,081** dòng trùng lặp hoàn toàn trên 31 cột và **2,281** bản ghi trùng vector `(V1..V28, Amount)` vắt ngang hai tập khác nhau (`cross_split_overlap_after = 0`).
- Tổng mẫu sạch: **281,445** (giữ nguyên đủ **473** ca gian lận duy nhất: Train `342`, Val `57`, Test `74`).
- Kiểm chứng giả định mốc thời gian `Time = 0 ≈ 0h00`: đáy giao dịch lúc **4h sáng** (`2,204` gd) và đỉnh lúc **21h tối** (`17,398` gd), tỉ số mật độ Ngày/Đêm = **4.07 lần**.

| Split | N_Samples | Share_Pct | N_Legit | N_Fraud | Fraud_Pct | Imbalance_Ratio_1_to | Time_Start_h | Time_End_h | Amount_Legit_Mean | Amount_Legit_Median | Amount_Fraud_Mean | Amount_Fraud_Median | Amount_Max | Exact_Dup_Removed | CrossSplit_Dup_Removed | Missing_Values |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train (0–60%) | 170235 | 60.49 | 169893 | 342 | 0.20 | 496.80 | 0.00 | 33.44 | 87.40 | 21.95 | 112.96 | 11.39 | 19656.53 | 1081 | 2281 | 0 |
| Validation (60–80%) | 56184 | 19.96 | 56127 | 57 | 0.10 | 984.70 | 33.44 | 40.34 | 102.12 | 28.94 | 214.58 | 39.45 | 8360.00 | 1081 | 2281 | 0 |
| Test (80–100%) | 55026 | 19.55 | 54952 | 74 | 0.13 | 742.60 | 40.34 | 48.00 | 80.79 | 19.89 | 104.43 | 4.79 | 25691.16 | 1081 | 2281 | 0 |
| Tổng hợp (Clean) | 281445 | 100.00 | 280972 | 473 | 0.17 | 594.00 | 0.00 | 48.00 | 89.05 | 22.60 | 123.87 | 9.82 | 25691.16 | 1081 | 2281 | 0 |

![Hình 1.1](figures/fig01_b1_eda_chronological.png)
![Hình 1.2](figures/fig13_b1_eda_diurnal_and_topv.png)

---

## Chương 3 (Khối B6) – Xây dựng đặc trưng miền, Giảm chiều PCA/LDA, Chọn đặc trưng 3 họ & Hiện tượng Hughes
- Kiểm chứng `V1..V28`: `max |corr(V_i, V_j)| = 0.150506`, phương sai giảm dần từ `V1` đến `V28`.
- Đối chứng `PCANumpy` vs `sklearn.decomposition.PCA`: sai khác trị riêng tối đa = `7.99e-15`, sai khác EVR tối đa = `2.22e-16` (`< 1e-6`).

### Bảng 3.1 – Thống kê 6 đặc trưng miền không rò rỉ & các đặc trưng gốc hàng đầu (Train)
| Feature | Type | Legit_Mean | Legit_Std | Fraud_Mean | Fraud_Std | Cohen_d | Fisher_Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V14 | Original | 0.0980 | 0.8937 | -7.1098 | 4.3890 | -2.2758 | 2.5897 |
| V4 | Original | 0.1052 | 1.3484 | 4.8138 | 2.9927 | 2.0287 | 2.0577 |
| V12 | Original | -0.0841 | 1.0725 | -7.0685 | 4.8224 | -1.9994 | 1.9988 |
| V11 | Original | 0.1847 | 1.0222 | 4.2459 | 2.7728 | 1.9434 | 1.8885 |
| Mahal_V_dist | Domain_Engineered | 4.5980 | 2.6188 | 42.7963 | 28.9470 | 1.8586 | 1.7272 |
| V10 | Original | -0.0187 | 1.0163 | -6.3498 | 5.0819 | -1.7277 | 1.4924 |
| V16 | Original | 0.0040 | 0.8337 | -4.7762 | 4.0243 | -1.6449 | 1.3529 |
| V17 | Original | 0.0586 | 0.7611 | -7.9465 | 7.3481 | -1.5325 | 1.1742 |
| V3 | Original | 0.5118 | 1.2751 | -7.6015 | 7.8365 | -1.4452 | 1.0443 |
| tx_density_60s | Domain_Engineered | 119.8784 | 46.7979 | 92.9591 | 55.7224 | -0.5232 | 0.1369 |
| is_night | Domain_Engineered | 0.1397 | 0.3466 | 0.3363 | 0.4724 | 0.4745 | 0.1126 |
| Hour_sin | Domain_Engineered | -0.1247 | 0.6755 | 0.1359 | 0.6767 | 0.3856 | 0.0743 |

### Bảng 3.2 – Đối chiếu 3 họ phương pháp chọn đặc trưng trên tập Validation (B6.4)
| Family | N_Selected | Val_AP_LogReg | Selected_Features |
| --- | --- | --- | --- |
| Filter_Fisher_CorrPruned | 18 | 0.6160 | V14, V4, V12, V11, Mahal_V_dist, V10, V16, V17, V3, V9, V18, V2, V7, V1, V6, V5, V19, tx_density_60s |
| Wrapper_SFS_Validation | 10 | 0.7386 | V12, V11, V7, V19, V5, V20, V18, V16, V2, V3 |
| Embedded_L1_ISTA | 21 | 0.4688 | V14, V4, V12, Mahal_V_dist, V10, V11, V3, V13, V9, V16, V8, V2, V24, V20, V19, V23, V7, V1, is_night, V27, V21 |

### Bảng 3.3 – So sánh 4 tập đặc trưng trên Logistic (B3) và MLP (B5) – Phân tích Hughes (B6.5)
| Model_Family | Feature_Set | Dim_d | Val_AP_Mean | Val_AP_Std | Test_AP_Mean | Test_AP_Std |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic_B3 | (i) Đặc trưng gốc (d=30) | 30 | 0.7536 | 0.0015 | 0.7479 | 0.0094 |
| MLP_B5 | (i) Đặc trưng gốc (d=30) | 30 | 0.7564 | 0.0262 | 0.8093 | 0.0148 |
| Logistic_B3 | (ii) Gốc + Miền (d=36) | 36 | 0.7760 | 0.0027 | 0.7739 | 0.0082 |
| MLP_B5 | (ii) Gốc + Miền (d=36) | 36 | 0.7589 | 0.0332 | 0.8075 | 0.0108 |
| Logistic_B3 | (iii) PCA (k=28) | 28 | 0.3721 | 0.0091 | 0.6311 | 0.0132 |
| MLP_B5 | (iii) PCA (k=28) | 28 | 0.7722 | 0.0056 | 0.8029 | 0.0045 |
| Logistic_B3 | (iv) Chọn đặc trưng (k=10) | 10 | 0.7110 | 0.0505 | 0.6979 | 0.0373 |
| MLP_B5 | (iv) Chọn đặc trưng (k=10) | 10 | 0.6780 | 0.0302 | 0.7046 | 0.0293 |

![Hình 3.1](figures/fig02_b2_fisher_domain_features.png)
![Hình 3.2](figures/fig03_b2_pca_lda_projection.png)
![Hình 3.3](figures/fig14_b6_feature_selection_hughes.png)

---

## Chương 4 (Khối B3 & B4) – Mô hình tuyến tính: Tối ưu Gradient Descent & Perceptron / Pocket
- Kiểm tra gradient Hồi quy Logistic (`grad_check`): `rel_err = 8.12e-11` (`< 1e-6`: **ĐẠT**).
- Số điều kiện Hessian $\kappa = \lambda_{\max} / \lambda_{\min}$: Không chuẩn hóa Raw = `1.04e+11` vs Chuẩn hóa Z-score = `5060.31`.
- Đối chiếu khớp chính xác hệ số L2 với `sklearn.linear_model.LogisticRegression` trên Validation: `|Δ Val AP| = 0.00300` (`<= 0.005`: **ĐẠT**).

### Bảng 4.1 – So sánh trực diện từ cùng khởi tạo & cùng tốc độ học theo số lần cập nhật (B3.2)
| Variant | Optimizer_Code | Same_Init | Same_LR_Eta | Total_Updates | Target_Loss | Updates_To_Target | Init_Loss | Final_Loss | Final_Grad_Norm | Runtime_s | Val_AP | Val_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GD thường (Batch) | batch_gd | True | 0.0800 | 120 | 0.2600 | 75 | 0.7268 | 0.2093 | 0.0951 | 0.0752 | 0.5787 | 0.9752 |
| Momentum (γ=0.9) | batch_momentum | True | 0.0800 | 120 | 0.2600 | 12 | 0.7268 | 0.1278 | 0.0056 | 0.0738 | 0.6248 | 0.9749 |
| Nesterov NAG (γ=0.9) | batch_nag | True | 0.0800 | 120 | 0.2600 | 13 | 0.7268 | 0.1281 | 0.0060 | 0.0734 | 0.6250 | 0.9750 |
| Adam (β1=0.9, β2=0.999) | batch_adam | True | 0.0800 | 120 | 0.2600 | 21 | 0.7268 | 0.1286 | 0.0103 | 0.0741 | 0.7142 | 0.9769 |

### Bảng 4.2 – Tổng hợp 6 biến thể GD & đối chứng sklearn trên tập Validation
| Optimizer | Eval_Split | LR | Train_Time_s | Final_Loss | Final_Grad_Norm | Val_AP | AP_PR_AUC | ROC_AUC | P@0.1% | R@0.1% | P@0.5% | R@0.5% | P@1.0% | R@1.0% | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch_gd | Validation | 0.1000 | 0.0143 | 0.3358 | 0.2109 | 0.6554 | 0.6554 | 0.9677 | 0.6667 | 0.6667 | 0.1637 | 0.8070 | 0.0819 | 0.8070 | 0.1270 | 47 | 636 | 10 | 55491 |
| sgd | Validation | 0.0050 | 0.0377 | 0.2451 | 0.1378 | 0.7402 | 0.7402 | 0.9596 | 0.6842 | 0.6842 | 0.1673 | 0.8246 | 0.0854 | 0.8421 | 0.3119 | 46 | 192 | 11 | 55935 |
| minibatch | Validation | 0.0500 | 0.0364 | 0.1422 | 0.0244 | 0.5707 | 0.5707 | 0.9749 | 0.5263 | 0.5263 | 0.1637 | 0.8070 | 0.0872 | 0.8596 | 0.1667 | 47 | 460 | 10 | 55667 |
| momentum | Validation | 0.0500 | 0.0433 | 0.1279 | 0.0226 | 0.7487 | 0.7487 | 0.9744 | 0.7193 | 0.7193 | 0.1673 | 0.8246 | 0.0854 | 0.8421 | 0.1429 | 49 | 580 | 8 | 55547 |
| nag | Validation | 0.0500 | 0.0382 | 0.1255 | 0.0108 | 0.7310 | 0.7310 | 0.9744 | 0.7193 | 0.7193 | 0.1708 | 0.8421 | 0.0854 | 0.8421 | 0.1452 | 49 | 569 | 8 | 55558 |
| adam | Validation | 0.0200 | 0.0405 | 0.1280 | 0.0188 | 0.7125 | 0.7125 | 0.9747 | 0.6842 | 0.6842 | 0.1673 | 0.8246 | 0.0872 | 0.8596 | 0.1607 | 49 | 504 | 8 | 55623 |
| Logistic_Full_Adam | Validation | 0.0250 | 3.0668 | 0.2616 | 0.0313 | 0.7839 | 0.7839 | 0.9776 | 0.7368 | 0.7368 | 0.1708 | 0.8421 | 0.0872 | 0.8596 | 0.0470 | 50 | 2019 | 7 | 54108 |
| sklearn_LogReg | Validation | 0.0000 | 0.3777 | — | — | 0.7869 | 0.7869 | 0.9768 | 0.7368 | 0.7368 | 0.1744 | 0.8596 | 0.0872 | 0.8596 | 0.0537 | 51 | 1792 | 6 | 54335 |

### Bảng 4.3 – Thực nghiệm Perceptron (PLA) & Pocket (5 seed, Z-score vs Raw, 0-1 vs Cân bằng lớp)
| Model | Scaling | Eval_Split | Seed | Best_Weighted_Err_Pct | Best_Raw_Err_Sub | LP_Separable | Eta_Invariance_Agree | AP_PR_AUC | ROC_AUC | P@0.1% | R@0.1% | P@0.5% | R@0.5% | P@1.0% | R@1.0% | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pocket_Perceptron | Z-score | Validation | 2027 | 4.7170 | 190 | False | 1.0000 | 0.7279 | 0.9565 | 0.7193 | 0.7193 | 0.1566 | 0.7719 | 0.0819 | 0.8070 | 0.0403 | 51 | 2425 | 6 | 53702 |
| Pocket_Perceptron | Z-score | Validation | 2037 | 4.5910 | 247 | False | 1.0000 | 0.7216 | 0.9611 | 0.7193 | 0.7193 | 0.1601 | 0.7895 | 0.0836 | 0.8246 | 0.0386 | 51 | 2533 | 6 | 53594 |
| Pocket_Perceptron | Z-score | Validation | 2047 | 4.6000 | 206 | False | 1.0000 | 0.7539 | 0.9571 | 0.7368 | 0.7368 | 0.1601 | 0.7895 | 0.0854 | 0.8421 | 0.0265 | 51 | 3740 | 6 | 52387 |
| Pocket_Perceptron | Z-score | Validation | 2057 | 4.9220 | 197 | False | 1.0000 | 0.7696 | 0.9677 | 0.7368 | 0.7368 | 0.1708 | 0.8421 | 0.0872 | 0.8596 | 0.0412 | 50 | 2319 | 7 | 53808 |
| Pocket_Perceptron | Z-score | Validation | 2067 | 5.0780 | 283 | False | 1.0000 | 0.6945 | 0.9520 | 0.7193 | 0.7193 | 0.1530 | 0.7544 | 0.0819 | 0.8070 | 0.0274 | 51 | 3617 | 6 | 52510 |
| Pocket_Unweighted_01 | Z-score (0-1 thô) | Validation | 2027 | — | 49 | False | 1.0000 | 0.5513 | 0.9307 | 0.5614 | 0.5614 | 0.1495 | 0.7368 | 0.0783 | 0.7719 | 0.0024 | 55 | 45658 | 2 | 10469 |
| Pocket_Raw_Unscaled | Raw (Không chuẩn hóa) | Validation | 2027 | 47.8070 | 467 | False | 1.0000 | 0.0018 | 0.5935 | 0.0000 | 0.0000 | 0.0036 | 0.0175 | 0.0036 | 0.0351 | 0.0060 | 1 | 277 | 56 | 55850 |
| PLA_Pure | Z-score | Validation | 2027 | — | 84 | False | 1.0000 | 0.7589 | 0.9550 | 0.7193 | 0.7193 | 0.1601 | 0.7895 | 0.0801 | 0.7895 | 0.1156 | 46 | 693 | 11 | 55434 |

![Hình 4.1](figures/fig04_b3_gd_optimizers.png)
![Hình 4.2](figures/fig05_b3_lr_sweep_and_weights.png)
![Hình 4.3](figures/fig06_b4_perceptron_pocket.png)
![Hình 4.4](figures/fig15_b4_decision_boundaries_2d.png)

---

## Chương 5 (Khối B5) – Mạng Neural Nhiều Lớp (MLP NumPy) & Lan truyền ngược BP1–BP4
- Kiểm tra gradient trên 2 kiến trúc (`1 tầng ẩn` & `2 tầng ẩn`): sai số tương đối lớn nhất = `8.08e-10` (`< 1e-6`: **ĐẠT**).

### Bảng 5.1 – Kiểm tra sai phân hữu hạn từng ma trận tham số trên 2 kiến trúc (B5.2)
| architecture | activation | layer | shape_W | dW_rel_err | db_rel_err | dW_max_abs_err | passed_1e_6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 36->10->1 | sigmoid | 1 | [10, 36] | 5.02e-10 | 3.78e-10 | 1.01e-10 | True |
| 36->10->1 | sigmoid | 2 | [1, 10] | 9.55e-11 | 3.78e-11 | 4.66e-11 | True |
| 36->8->5->1 | tanh | 1 | [8, 36] | 8.08e-10 | 3.06e-10 | 1.30e-10 | True |
| 36->8->5->1 | tanh | 2 | [5, 8] | 3.40e-10 | 7.26e-11 | 9.84e-11 | True |
| 36->8->5->1 | tanh | 3 | [1, 5] | 1.84e-10 | 3.70e-11 | 1.24e-10 | True |

### Bảng 5.2 – Phá vỡ đối xứng khởi tạo trên tập Validation (B5.3)
| Init | Eval_Split | Init_Neuron_Std | Final_Neuron_Std | Final_Train_Loss | Val_AP | AP_PR_AUC | ROC_AUC | P@0.1% | R@0.1% | P@0.5% | R@0.5% | P@1.0% | R@1.0% | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero | Validation | 0.0000 | 0.0000 | 0.8081 | 0.0010 | 0.0010 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 57 | 56127 |
| const | Validation | 0.0000 | 0.0000 | 0.8126 | 0.0074 | 0.0074 | 0.5231 | 0.0526 | 0.0526 | 0.0142 | 0.0702 | 0.0071 | 0.0702 | 0.0115 | 4 | 634 | 53 | 55493 |
| xavier | Validation | 0.1738 | 0.1866 | 0.1202 | 0.6571 | 0.6571 | 0.9403 | 0.6667 | 0.6667 | 0.1637 | 0.8070 | 0.0836 | 0.8246 | 0.3261 | 45 | 174 | 12 | 55953 |
| he | Validation | 0.2389 | 0.2477 | 0.1334 | 0.5018 | 0.5018 | 0.9259 | 0.6140 | 0.6140 | 0.1601 | 0.7895 | 0.0836 | 0.8246 | 0.2866 | 45 | 212 | 12 | 55915 |

### Bảng 5.3 – Khảo sát độ rộng & độ sâu kiến trúc trên tập Validation (B5.3)
| Architecture | Layer_Dims | N_Params | Best_Epoch | Train_Time_s | Val_AP | Val_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 tầng ẩn hẹp (36→32→1) | 36->32->1 | 1217 | 24 | 0.2630 | 0.7630 | 0.9638 |
| 2 tầng ẩn vừa (36→64→32→1) | 36->64->32->1 | 4481 | 21 | 0.5940 | 0.7707 | 0.9628 |
| 2 tầng ẩn rộng (36→128→64→1) | 36->128->64->1 | 13057 | 21 | 1.2420 | 0.6348 | 0.9637 |
| 3 tầng ẩn sâu (36→64→32→16→1) | 36->64->32->16->1 | 4993 | 14 | 0.6460 | 0.7192 | 0.9651 |

### Bảng 5.4 – Ablation hàm kích hoạt, thuật toán tối ưu & chống quá khớp trên Validation (B5.3–B5.4)
| Variant | Eval_Split | Activation | Init | Optimizer | LR | Dropout | Train_Time_s | Final_Train_Loss | Val_AP | AP_PR_AUC | ROC_AUC | P@0.1% | R@0.1% | P@0.5% | R@0.5% | P@1.0% | R@1.0% | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ReLU + Adam + L2 | Validation | relu | he | adam | 0.0010 | 0.0000 | 0.6590 | 0.0817 | 0.7704 | 0.7704 | 0.9632 | 0.7544 | 0.7544 | 0.1637 | 0.8070 | 0.0872 | 0.8596 | 0.4523 | 45 | 97 | 12 | 56030 |
| Tanh + Adam + L2 | Validation | tanh | xavier | adam | 0.0010 | 0.0000 | 1.1900 | 0.0780 | 0.7258 | 0.7258 | 0.9660 | 0.7544 | 0.7544 | 0.1637 | 0.8070 | 0.0836 | 0.8246 | 0.1822 | 47 | 412 | 10 | 55715 |
| Sigmoid + Adam + L2 | Validation | sigmoid | xavier | adam | 0.0020 | 0.0000 | 1.8650 | 0.1143 | 0.7717 | 0.7717 | 0.9742 | 0.7544 | 0.7544 | 0.1637 | 0.8070 | 0.0872 | 0.8596 | 0.1517 | 49 | 540 | 8 | 55587 |
| ReLU + Momentum + L2 | Validation | relu | he | momentum | 0.0050 | 0.0000 | 0.6010 | 0.1128 | 0.7733 | 0.7733 | 0.9637 | 0.7368 | 0.7368 | 0.1673 | 0.8246 | 0.0836 | 0.8246 | 0.4945 | 45 | 80 | 12 | 56047 |
| ReLU + SGD + L2 | Validation | relu | he | sgd | 0.0080 | 0.0000 | 0.5900 | 0.2059 | 0.7374 | 0.7374 | 0.9385 | 0.7368 | 0.7368 | 0.1530 | 0.7544 | 0.0765 | 0.7544 | 0.7568 | 42 | 12 | 15 | 56115 |
| ReLU + Adam + Dropout(0.2) + ES | Validation | relu | he | adam | 0.0010 | 0.2000 | 0.6990 | 0.1049 | 0.7739 | 0.7739 | 0.9633 | 0.7544 | 0.7544 | 0.1637 | 0.8070 | 0.0854 | 0.8421 | 0.4592 | 45 | 94 | 12 | 56033 |

![Hình 5.1](figures/fig07_b5_mlp_symmetry_ablations.png)
![Hình 5.2](figures/fig16_b5_arch_vanishing_regularization.png)

---

## Chương 6 (Khối B8 & B9) – Đánh giá tổng hợp trên tập Test, R1–R4 & Kiểm định thống kê
- Mô hình đứng đầu trên Test theo `AP (PR-AUC)`: **`MLP_Numpy_FE`** với `AP = 0.8227`, `ROC-AUC = 0.9844`, `P@0.1% = 0.9643`, `R@0.5% = 0.8649`.

### Bảng 6.1 – Bảng tổng hợp toàn bộ mô hình & Baselines trên tập Test (R1 & B9.1)
| Model | AP_PR_AUC | ROC_AUC | P@0.1% | R@0.1% | P@0.5% | R@0.5% | P@1.0% | R@1.0% | F1_at_0.5 | Val_Best_Tau_F1 | F1_Val_Tuned | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP_Numpy_FE | 0.8227 | 0.9844 | 0.9643 | 0.7297 | 0.2319 | 0.8649 | 0.1180 | 0.8784 | 0.7229 | 0.9230 | 0.8125 | 52 | 2 | 22 | 54950 |
| MLP_Calibrated_FE | 0.8149 | 0.9790 | 0.9643 | 0.7297 | 0.2319 | 0.8649 | 0.1180 | 0.8784 | 0.8000 | 0.3566 | 0.8281 | 53 | 1 | 21 | 54951 |
| sklearn_MLP | 0.8116 | 0.9647 | 0.9286 | 0.7027 | 0.2283 | 0.8514 | 0.1143 | 0.8514 | 0.7717 | 0.5921 | 0.7903 | 49 | 1 | 25 | 54951 |
| MLP_Numpy_Base | 0.8070 | 0.9709 | 0.9286 | 0.7027 | 0.2319 | 0.8649 | 0.1180 | 0.8784 | 0.7195 | 0.9505 | 0.7288 | 43 | 1 | 31 | 54951 |
| Logistic_GD_FE | 0.8046 | 0.9820 | 0.9286 | 0.7027 | 0.2283 | 0.8514 | 0.1162 | 0.8649 | 0.0575 | 1.0000 | 0.8062 | 52 | 3 | 22 | 54949 |
| Pocket_Perceptron | 0.7932 | 0.9721 | 0.8929 | 0.6757 | 0.2210 | 0.8243 | 0.1180 | 0.8784 | 0.0458 | 0.9948 | 0.7879 | 52 | 6 | 22 | 54946 |
| Logistic_GD_Base | 0.7867 | 0.9816 | 0.9107 | 0.6892 | 0.2283 | 0.8514 | 0.1162 | 0.8649 | 0.0677 | 1.0000 | 0.8000 | 50 | 1 | 24 | 54951 |
| sklearn_LogReg | 0.7755 | 0.9814 | 0.9107 | 0.6892 | 0.2283 | 0.8514 | 0.1162 | 0.8649 | 0.0707 | 1.0000 | 0.7846 | 51 | 5 | 23 | 54947 |
| PLA | 0.7676 | 0.9386 | 0.9286 | 0.7027 | 0.2138 | 0.7973 | 0.1089 | 0.8108 | 0.1477 | 0.9455 | 0.7742 | 48 | 2 | 26 | 54950 |
| PCA_SPE_Anomaly | 0.6003 | 0.8842 | 0.7321 | 0.5541 | 0.2029 | 0.7568 | 0.1016 | 0.7568 | 0.0380 | 0.9427 | 0.6812 | 47 | 17 | 27 | 54935 |
| Baseline_Majority | 0.0013 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0020 | 0.0027 | 74 | 54952 | 0 | 0 |

### Bảng 6.2 – Tối ưu ngưỡng nhạy chi phí Cost(tau) với c in {2, 5, 10}€ (R2)
| Model | c_inspect | Policy | Savings_vs_0.50_Pct | tau | total_cost | missed_fraud_loss | inspection_cost | n_flagged | n_fn | n_tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP_Weighted_BCE | 2.00 | tau=0.50 | 0.00 | 0.50 | 2569.48 | 2385.48 | 184.00 | 92 | 14 | 60 |
| MLP_Weighted_BCE | 2.00 | tau_maxF1 | -11.53 | 0.92 | 2865.82 | 2757.82 | 108.00 | 54 | 22 | 52 |
| MLP_Weighted_BCE | 2.00 | tau_cost_opt | -14.17 | 0.01 | 2933.59 | 1715.59 | 1218.00 | 609 | 9 | 65 |
| MLP_Weighted_BCE | 5.00 | tau=0.50 | 0.00 | 0.50 | 2845.48 | 2385.48 | 460.00 | 92 | 14 | 60 |
| MLP_Weighted_BCE | 5.00 | tau_maxF1 | -6.41 | 0.92 | 3027.82 | 2757.82 | 270.00 | 54 | 22 | 52 |
| MLP_Weighted_BCE | 5.00 | tau_cost_opt | -6.56 | 0.92 | 3032.06 | 2757.06 | 275.00 | 55 | 21 | 53 |
| MLP_Weighted_BCE | 10.00 | tau=0.50 | 0.00 | 0.50 | 3305.48 | 2385.48 | 920.00 | 92 | 14 | 60 |
| MLP_Weighted_BCE | 10.00 | tau_maxF1 | 0.23 | 0.92 | 3297.82 | 2757.82 | 540.00 | 54 | 22 | 52 |
| MLP_Weighted_BCE | 10.00 | tau_cost_opt | -7.96 | 0.97 | 3568.72 | 3058.72 | 510.00 | 51 | 24 | 50 |
| MLP_Calibrated_[4] | 2.00 | tau=0.50 | 0.00 | 0.50 | 3271.41 | 3169.41 | 102.00 | 51 | 24 | 50 |
| MLP_Calibrated_[4] | 2.00 | tau_maxF1 | 8.91 | 0.36 | 2979.89 | 2871.89 | 108.00 | 54 | 21 | 53 |
| MLP_Calibrated_[4] | 2.00 | tau_cost_opt | 14.69 | 0.19 | 2790.86 | 2666.86 | 124.00 | 62 | 19 | 55 |
| MLP_Calibrated_[4] | 5.00 | tau=0.50 | 0.00 | 0.50 | 3424.41 | 3169.41 | 255.00 | 51 | 24 | 50 |
| MLP_Calibrated_[4] | 5.00 | tau_maxF1 | 8.25 | 0.36 | 3141.89 | 2871.89 | 270.00 | 54 | 21 | 53 |
| MLP_Calibrated_[4] | 5.00 | tau_cost_opt | 8.25 | 0.35 | 3141.89 | 2871.89 | 270.00 | 54 | 21 | 53 |
| MLP_Calibrated_[4] | 10.00 | tau=0.50 | 0.00 | 0.50 | 3679.41 | 3169.41 | 510.00 | 51 | 24 | 50 |
| MLP_Calibrated_[4] | 10.00 | tau_maxF1 | 7.27 | 0.36 | 3411.89 | 2871.89 | 540.00 | 54 | 21 | 53 |
| MLP_Calibrated_[4] | 10.00 | tau_cost_opt | 7.27 | 0.35 | 3411.89 | 2871.89 | 540.00 | 54 | 21 | 53 |

### Bảng 6.3 – Chiến lược mất cân bằng & Hiệu chỉnh xác suất Dal Pozzolo et al. [4] (R3)
| Strategy | Val_AP | Val_Brier | Val_ECE | Brier_Score | ECE | Log_Loss | Mean_Pred_Prob | AP_PR_AUC | ROC_AUC | P@0.1% | R@0.1% | P@0.5% | R@0.5% | P@1.0% | R@1.0% | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weighted_BCE (MLP) | 0.7799 | 0.0006 | 0.0013 | 0.0007 | 0.0011 | 0.0033 | 0.0024 | 0.8227 | 0.9844 | 0.9643 | 0.7297 | 0.2319 | 0.8649 | 0.1180 | 0.8784 | 0.7229 | 60 | 32 | 14 | 54920 |
| Undersampling_Uncalibrated | 0.7652 | 0.0007 | 0.0021 | 0.0007 | 0.0014 | 0.0037 | 0.0027 | 0.8149 | 0.9790 | 0.9643 | 0.7297 | 0.2319 | 0.8649 | 0.1180 | 0.8784 | 0.7101 | 60 | 35 | 14 | 54917 |
| Undersampling_Calibrated_[4] | 0.7652 | 0.0004 | 0.0003 | 0.0004 | 0.0004 | 0.0028 | 0.0010 | 0.8149 | 0.9790 | 0.9643 | 0.7297 | 0.2319 | 0.8649 | 0.1180 | 0.8784 | 0.8000 | 50 | 1 | 24 | 54951 |
| Oversampling | 0.7409 | 0.0004 | 0.0004 | 0.0005 | 0.0005 | 0.0040 | 0.0013 | 0.8117 | 0.9702 | 0.9643 | 0.7297 | 0.2283 | 0.8514 | 0.1143 | 0.8514 | 0.7972 | 57 | 12 | 17 | 54940 |
| SMOTE_k5 | 0.7458 | 0.0004 | 0.0004 | 0.0006 | 0.0006 | 0.0043 | 0.0015 | 0.8189 | 0.9750 | 0.9643 | 0.7297 | 0.2319 | 0.8649 | 0.1162 | 0.8649 | 0.7651 | 57 | 18 | 17 | 54934 |

### Bảng 6.4 – Phát hiện bất thường PCA (k* chọn trên Validation, 0% nhãn) (R4a)
| Detector | N_Components | Val_Selected | AP_PR_AUC | ROC_AUC | P@0.1% | R@0.1% | P@0.5% | R@0.5% | P@1.0% | R@1.0% | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA_Hotelling_T2 | 30 | True | 0.0217 | 0.9364 | 0.0000 | 0.0000 | 0.0036 | 0.0135 | 0.0381 | 0.2838 | 0.0027 | 74 | 54952 | 0 | 0 |
| PCA_SPE_Q | 30 | True | 0.6003 | 0.8842 | 0.7321 | 0.5541 | 0.2029 | 0.7568 | 0.1016 | 0.7568 | 0.0032 | 72 | 44727 | 2 | 10225 |
| PCA_Weighted_Log_T2_SPE | 30 | True | 0.4362 | 0.9027 | 0.5893 | 0.4459 | 0.2065 | 0.7703 | 0.1034 | 0.7703 | 0.0029 | 73 | 50304 | 1 | 4648 |

### Bảng 6.5 – Đường cong hiệu quả nhãn (10%, 25%, 50%, 100% × 5 seeds, mean ± std) (R4b)
| Fraud_Label_Pct | N_Fraud_Train | N_Seeds | MLP_AP | MLP_AP_Std | MLP_ROC | MLP_R@0.5% | LogReg_AP | LogReg_AP_Std | LogReg_ROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 34 | 5 | 0.7636 | 0.0321 | 0.9307 | 0.8000 | 0.6841 | 0.0882 | 0.9373 |
| 25 | 86 | 5 | 0.7924 | 0.0171 | 0.9578 | 0.8243 | 0.7338 | 0.0246 | 0.9604 |
| 50 | 171 | 5 | 0.7819 | 0.0230 | 0.9724 | 0.8378 | 0.7387 | 0.0342 | 0.9734 |
| 100 | 342 | 5 | 0.8110 | 0.0099 | 0.9777 | 0.8595 | 0.7679 | 0.0174 | 0.9810 |

### Bảng 6.6 – Khoảng tin cậy Bootstrap 95% (1.000 lần lấy mẫu lại) (B9.1)
| Model | AP_mean | AP_std | AP_ci_low | AP_ci_high | ROC_mean | ROC_std | ROC_ci_low | ROC_ci_high | F1_mean | F1_ci_low | F1_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP_Numpy_FE | 0.8224 | 0.0430 | 0.7371 | 0.9014 | 0.9843 | 0.0066 | 0.9700 | 0.9951 | 0.8113 | 0.7358 | 0.8824 |
| MLP_Calibrated_FE | 0.8145 | 0.0429 | 0.7273 | 0.8939 | 0.9789 | 0.0106 | 0.9553 | 0.9949 | 0.8268 | 0.7500 | 0.8909 |
| MLP_Numpy_Base | 0.8072 | 0.0439 | 0.7207 | 0.8885 | 0.9708 | 0.0135 | 0.9406 | 0.9923 | 0.7280 | 0.6304 | 0.8136 |
| Logistic_GD_FE | 0.8041 | 0.0445 | 0.7125 | 0.8867 | 0.9820 | 0.0073 | 0.9667 | 0.9948 | 0.8048 | 0.7285 | 0.8759 |
| Logistic_GD_Base | 0.7855 | 0.0474 | 0.6829 | 0.8731 | 0.9815 | 0.0074 | 0.9658 | 0.9944 | 0.7981 | 0.7154 | 0.8718 |
| Pocket_Perceptron | 0.7927 | 0.0462 | 0.6983 | 0.8761 | 0.9720 | 0.0147 | 0.9387 | 0.9945 | 0.7864 | 0.7077 | 0.8589 |
| PCA_SPE_Anomaly | 0.6097 | 0.0662 | 0.4759 | 0.7308 | 0.8840 | 0.0294 | 0.8244 | 0.9388 | 0.6793 | 0.5865 | 0.7693 |

### Bảng 6.7 – Kiểm định ý nghĩa thống kê Paired Bootstrap & McNemar (Điểm thưởng Mục 6.5)
| Model_A | Model_B | Delta_AP_Mean | Delta_AP_CI95_Low | Delta_AP_CI95_High | Paired_Bootstrap_p | Delta_ROC_Mean | McNemar_A_Right_B_Wrong | McNemar_A_Wrong_B_Right | McNemar_Chi2_CC | McNemar_Exact_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP_Numpy_FE | Logistic_GD_FE | 0.0183 | 0.0008 | 0.0398 | 0.0400 | 0.0023 | 1 | 0 | 0.0000 | 1.0000 |
| MLP_Numpy_FE | MLP_Numpy_Base | 0.0158 | -0.0065 | 0.0451 | 0.1840 | 0.0134 | 10 | 2 | 4.0833 | 0.0386 |
| Logistic_GD_FE | Pocket_Perceptron | 0.0117 | -0.0046 | 0.0307 | 0.2120 | 0.0103 | 4 | 1 | 0.8000 | 0.3750 |

### Bảng 6.8 – Chỉ số ổn định quần thể PSI (Train → Test) (B9.2)
| Feature | PSI_Train_vs_Test | Drift_Status |
| --- | --- | --- |
| V14 | 0.1105 | Biến động nhẹ (0.10–0.25) |
| V4 | 0.1842 | Biến động nhẹ (0.10–0.25) |
| V12 | 0.2946 | Trôi rõ rệt (>=0.25) |
| V11 | 0.4593 | Trôi rõ rệt (>=0.25) |
| Mahal_V_dist | 0.6312 | Trôi rõ rệt (>=0.25) |
| V10 | 0.0496 | Ổn định (<0.10) |
| V16 | 0.0069 | Ổn định (<0.10) |
| V17 | 0.0537 | Ổn định (<0.10) |
| V3 | 1.0205 | Trôi rõ rệt (>=0.25) |
| log_Amount | 0.0047 | Ổn định (<0.10) |
| tx_density_60s | 0.6927 | Trôi rõ rệt (>=0.25) |
| Time | 12.4338 | Trôi rõ rệt (>=0.25) |
| MLP_Pred_Score | 0.8536 | Trôi rõ rệt (>=0.25) |
| MLP_Calibrated_Score | 1.5196 | Trôi rõ rệt (>=0.25) |

### Bảng 6.9 – Phân tích 10 mẫu phân loại sai điển hình trên Test theo 4 nhóm nguyên nhân (B9.2)
| Error_Type | Error_Group | Test_Index | Time | Hour_of_Day | Amount | True_Class | Pred_Prob | Calibrated_Prob | V14 | V4 | V12 | V11 | Mahal_V_dist | tx_density_60s | Diagnosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP | G2: FP – Ngoại lai hợp lệ cực đoan trong không gian PCA (Extreme Legit Outlier) | 9041 | 149133.0000 | 17.4300 | 1059.2800 | 0 | 0.9848 | 0.8922 | -2.2159 | 5.9939 | -3.8002 | -0.2860 | 18.1680 | 140 | Báo nhầm (FP): Vector PCA lệch mạnh khỏi tâm hợp lệ (Mahal=18.2, V14=-2.22) |
| FP | G2: FP – Ngoại lai hợp lệ cực đoan trong không gian PCA (Extreme Legit Outlier) | 2065 | 146124.0000 | 16.5900 | 302.6500 | 0 | 0.9577 | 0.2966 | -2.5087 | 4.3532 | -3.6982 | -0.5911 | 17.0650 | 137 | Báo nhầm (FP): Vector PCA lệch mạnh khỏi tâm hợp lệ (Mahal=17.1, V14=-2.51) |
| FN | G4: FN – Gian lận mẫu hiếm / trôi phân phối ngày thứ 2 (Concept/Covariate Shift) | 44970 | 165981.0000 | 22.1100 | 0.0000 | 1 | 0.0001 | 0.0000 | 0.9843 | 6.9510 | -0.0505 | -1.4751 | 15.4460 | 125 | Bỏ sót (FN): Kiểu gian lận mới cuối ngày 2 (Amount=0.00€, giờ=22.1h) lệch mẫu Train |
| FN | G3: FN – Gian lận ngụy trang nằm sâu trong vùng phân phối hợp lệ (Camouflaged Fraud) | 25615 | 156685.0000 | 19.5200 | 187.1100 | 1 | 0.0003 | 0.0000 | -1.8164 | -0.4577 | 0.5014 | -0.8002 | 4.5320 | 141 | Bỏ sót (FN): V14=-1.82, V12=0.50, Mahal=4.5 hoàn toàn giống giao dịch thường |
| FN | G3: FN – Gian lận ngụy trang nằm sâu trong vùng phân phối hợp lệ (Camouflaged Fraud) | 20674 | 154309.0000 | 18.8600 | 1096.9900 | 1 | 0.0005 | 0.0000 | 0.9850 | 0.1633 | 0.9797 | 0.7139 | 6.4400 | 138 | Bỏ sót (FN): V14=0.98, V12=0.98, Mahal=6.4 hoàn toàn giống giao dịch thường |
| FN | G3: FN – Gian lận ngụy trang nằm sâu trong vùng phân phối hợp lệ (Camouflaged Fraud) | 52006 | 170348.0000 | 23.3200 | 42.5300 | 1 | 0.0005 | 0.0000 | -1.9489 | 0.4087 | 0.7289 | 0.4911 | 4.9630 | 81 | Bỏ sót (FN): V14=-1.95, V12=0.73, Mahal=5.0 hoàn toàn giống giao dịch thường |
| FN | G3: FN – Gian lận ngụy trang nằm sâu trong vùng phân phối hợp lệ (Camouflaged Fraud) | 16899 | 152710.0000 | 18.4200 | 2.4700 | 1 | 0.0009 | 0.0001 | -0.1421 | 2.6203 | 0.4355 | 0.4709 | 5.5500 | 137 | Bỏ sót (FN): V14=-0.14, V12=0.44, Mahal=5.6 hoàn toàn giống giao dịch thường |
| FN | G3: FN – Gian lận ngụy trang nằm sâu trong vùng phân phối hợp lệ (Camouflaged Fraud) | 46609 | 166883.0000 | 22.3600 | 19.9500 | 1 | 0.0015 | 0.0002 | -1.8248 | -0.7555 | -0.3298 | 1.3383 | 4.9430 | 90 | Bỏ sót (FN): V14=-1.82, V12=-0.33, Mahal=4.9 hoàn toàn giống giao dịch thường |
| FN | G4: FN – Gian lận mẫu hiếm / trôi phân phối ngày thứ 2 (Concept/Covariate Shift) | 17104 | 152802.0000 | 18.4500 | 357.9500 | 1 | 0.0015 | 0.0000 | -2.3328 | 0.7598 | 0.4830 | 0.0110 | 5.3670 | 144 | Bỏ sót (FN): Kiểu gian lận mới cuối ngày 2 (Amount=357.95€, giờ=18.4h) lệch mẫu Train |
| FN | G3: FN – Gian lận ngụy trang nằm sâu trong vùng phân phối hợp lệ (Camouflaged Fraud) | 34054 | 160791.0000 | 20.6600 | 1.0000 | 1 | 0.0023 | 0.0001 | -1.4221 | 0.5148 | -0.3238 | -0.1912 | 6.2920 | 127 | Bỏ sót (FN): V14=-1.42, V12=-0.32, Mahal=6.3 hoàn toàn giống giao dịch thường |

![Hình 6.1](figures/fig08_r1_models_comparison.png)
![Hình 6.2](figures/fig09_r2_cost_sensitive.png)
![Hình 6.3](figures/fig10_r3_calibration.png)
![Hình 6.4](figures/fig11_r4_anomaly_label_eff.png)
![Hình 6.5](figures/fig12_b8_robustness_drift_errors.png)

---

## Phụ lục A (Khối B7) – Tính tay đối chiếu B7.1–B7.3
Chi tiết từng bước tính tay và sai khác so với code (`<= 10^-4`) lưu tại [hand_calc_appendix_A.txt](tables/hand_calc_appendix_A.txt).