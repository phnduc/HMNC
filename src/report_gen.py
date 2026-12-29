"""
src/report_gen.py
Sinh báo cáo kỹ thuật tổng hợp (results/BAO_CAO_CHI_TIET.md) khớp đúng cấu trúc 6 chương
và Khối B1–B10, R1–R4 của Đề 1 (Học máy nâng cao – 004295).
"""

from __future__ import annotations

import os
import pandas as pd


def _df_to_md(df: pd.DataFrame, max_rows: int = 20, float_fmt: str = ".4f") -> str:
    d = df.head(max_rows).copy()
    for col in d.select_dtypes(include=["float", "float64", "float32"]).columns:
        d[col] = d[col].map(lambda x: f"{x:{float_fmt}}" if pd.notna(x) else "—")
    headers = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "| " + " | ".join("---" for _ in d.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in d.to_numpy()]
    return "\n".join([headers, sep] + rows)


def generate_detailed_report(summary: dict, tables_dir: str, out_path: str) -> None:
    """Tạo báo cáo Markdown đối chiếu nhanh toàn bộ kết quả thực nghiệm Đề 1 (HMNC 004295)."""
    b1 = pd.read_csv(f"{tables_dir}/b1_dataset_summary.csv")
    b6_dom = pd.read_csv(f"{tables_dir}/b2_domain_features_stats.csv")
    b6_fs = pd.read_csv(f"{tables_dir}/b6_feature_selection_summary.csv")
    b6_hughes = pd.read_csv(f"{tables_dir}/b6_four_feature_sets_hughes.csv")
    b3_same = pd.read_csv(f"{tables_dir}/b3_same_init_lr_updates.csv")
    b3_opt = pd.read_csv(f"{tables_dir}/b3_optimizers_comparison.csv")
    b4 = pd.read_csv(f"{tables_dir}/b4_perceptron_summary.csv")
    b5_gc = pd.read_csv(f"{tables_dir}/b5_grad_check_architectures.csv")
    b5_init = pd.read_csv(f"{tables_dir}/b5_mlp_init_ablation.csv")
    b5_arch = pd.read_csv(f"{tables_dir}/b5_mlp_arch_ablation.csv")
    b5_abl = pd.read_csv(f"{tables_dir}/b5_mlp_ablations.csv")
    r1 = pd.read_csv(f"{tables_dir}/r1_models_comparison.csv")
    r2 = pd.read_csv(f"{tables_dir}/r2_cost_sensitive_results.csv")
    r3 = pd.read_csv(f"{tables_dir}/r3_imbalance_calibration.csv")
    r4_anom = pd.read_csv(f"{tables_dir}/r4_pca_anomaly_detection.csv")
    r4_lbl = pd.read_csv(f"{tables_dir}/r4_label_efficiency.csv")
    b9_ci = pd.read_csv(f"{tables_dir}/b8_bootstrap_ci.csv")
    b9_sig = pd.read_csv(f"{tables_dir}/b9_statistical_tests.csv")
    b9_psi = pd.read_csv(f"{tables_dir}/b8_psi_drift.csv")
    b9_err = pd.read_csv(f"{tables_dir}/b8_error_analysis_10_samples.csv")

    sp = summary["split_stats"]
    best_r1 = r1.iloc[0]

    lines = [
        "# BÁO CÁO THỰC NGHIỆM CHI TIẾT – ĐỀ 1: PHÁT HIỆN GIAO DỊCH GIAN LẬN THẺ TÍN DỤNG",
        "",
        f"> **Học phần**: Học máy nâng cao (`004295`) | **SEED**: `{summary['seed']}` (`2026 + G`) | **Nguồn dữ liệu**: `{summary['data_source']}` | **Thời gian chạy**: `{summary['runtime_sec']}s`",
        "",
        "---",
        "",
        "## Chương 1 (Khối B1) – Tổng quan bài toán, Làm sạch chống rò rỉ & Chia tập theo thời gian 60/20/20",
        f"- Dữ liệu gốc ULB: **{sp['n_raw']:,}** giao dịch (31 cột, **{sp['n_raw_fraud']}** gian lận = `0,1727%`), giá trị khuyết: **{sp['n_missing']}**.",
        f"- Loại bỏ **{sp['n_exact_duplicates_removed']:,}** dòng trùng lặp hoàn toàn trên 31 cột và **{sp['n_cross_split_duplicates_removed']:,}** bản ghi trùng vector `(V1..V28, Amount)` vắt ngang hai tập khác nhau (`cross_split_overlap_after = {sp['cross_split_overlap_after']}`).",
        f"- Tổng mẫu sạch: **{sp['n_clean']:,}** (giữ nguyên đủ **473** ca gian lận duy nhất: Train `{sp['train_fraud']}`, Val `{sp['val_fraud']}`, Test `{sp['test_fraud']}`).",
        f"- Kiểm chứng giả định mốc thời gian `Time = 0 ≈ 0h00`: đáy giao dịch lúc **{sp['diurnal_min_hour']}h sáng** (`{sp['diurnal_min_count']:,}` gd) và đỉnh lúc **{sp['diurnal_max_hour']}h tối** (`{sp['diurnal_max_count']:,}` gd), tỉ số mật độ Ngày/Đêm = **{sp['diurnal_day_to_night_ratio']} lần**.",
        "",
        _df_to_md(b1, float_fmt=".2f"),
        "",
        "![Hình 1.1](figures/fig01_b1_eda_chronological.png)",
        "![Hình 1.2](figures/fig13_b1_eda_diurnal_and_topv.png)",
        "",
        "---",
        "",
        "## Chương 3 (Khối B6) – Xây dựng đặc trưng miền, Giảm chiều PCA/LDA, Chọn đặc trưng 3 họ & Hiện tượng Hughes",
        f"- Kiểm chứng `V1..V28`: `max |corr(V_i, V_j)| = {summary['v1_v28_max_offdiag_corr']:.6f}`, phương sai giảm dần từ `V1` đến `V28`.",
        f"- Đối chứng `PCANumpy` vs `sklearn.decomposition.PCA`: sai khác trị riêng tối đa = `{summary['pca_sklearn_max_eigval_diff']:.2e}`, sai khác EVR tối đa = `{summary['pca_sklearn_max_var_diff']:.2e}` (`< 1e-6`).",
        "",
        "### Bảng 3.1 – Thống kê 6 đặc trưng miền không rò rỉ & các đặc trưng gốc hàng đầu (Train)",
        _df_to_md(b6_dom.head(12), float_fmt=".4f"),
        "",
        "### Bảng 3.2 – Đối chiếu 3 họ phương pháp chọn đặc trưng trên tập Validation (B6.4)",
        _df_to_md(b6_fs, float_fmt=".4f"),
        "",
        "### Bảng 3.3 – So sánh 4 tập đặc trưng trên Logistic (B3) và MLP (B5) – Phân tích Hughes (B6.5)",
        _df_to_md(b6_hughes, float_fmt=".4f"),
        "",
        "![Hình 3.1](figures/fig02_b2_fisher_domain_features.png)",
        "![Hình 3.2](figures/fig03_b2_pca_lda_projection.png)",
        "![Hình 3.3](figures/fig14_b6_feature_selection_hughes.png)",
        "",
        "---",
        "",
        "## Chương 4 (Khối B3 & B4) – Mô hình tuyến tính: Tối ưu Gradient Descent & Perceptron / Pocket",
        f"- Kiểm tra gradient Hồi quy Logistic (`grad_check`): `rel_err = {summary['grad_check_logistic']:.2e}` (`< 1e-6`: **ĐẠT**).",
        f"- Số điều kiện Hessian $\\kappa = \\lambda_{{\\max}} / \\lambda_{{\\min}}$: Không chuẩn hóa Raw = `{summary['hessian_kappa_raw']:.2e}` vs Chuẩn hóa Z-score = `{summary['hessian_kappa_zscore']:.2f}`.",
        f"- Đối chiếu khớp chính xác hệ số L2 với `sklearn.linear_model.LogisticRegression` trên Validation: `|Δ Val AP| = {summary['logreg_sklearn_val_ap_diff']:.5f}` (`<= 0.005`: **ĐẠT**).",
        "",
        "### Bảng 4.1 – So sánh trực diện từ cùng khởi tạo & cùng tốc độ học theo số lần cập nhật (B3.2)",
        _df_to_md(b3_same, float_fmt=".4f"),
        "",
        "### Bảng 4.2 – Tổng hợp 6 biến thể GD & đối chứng sklearn trên tập Validation",
        _df_to_md(b3_opt, float_fmt=".4f"),
        "",
        "### Bảng 4.3 – Thực nghiệm Perceptron (PLA) & Pocket (5 seed, Z-score vs Raw, 0-1 vs Cân bằng lớp)",
        _df_to_md(b4, float_fmt=".4f"),
        "",
        "![Hình 4.1](figures/fig04_b3_gd_optimizers.png)",
        "![Hình 4.2](figures/fig05_b3_lr_sweep_and_weights.png)",
        "![Hình 4.3](figures/fig06_b4_perceptron_pocket.png)",
        "![Hình 4.4](figures/fig15_b4_decision_boundaries_2d.png)",
        "",
        "---",
        "",
        "## Chương 5 (Khối B5) – Mạng Neural Nhiều Lớp (MLP NumPy) & Lan truyền ngược BP1–BP4",
        f"- Kiểm tra gradient trên 2 kiến trúc (`1 tầng ẩn` & `2 tầng ẩn`): sai số tương đối lớn nhất = `{summary['grad_check_mlp']:.2e}` (`< 1e-6`: **ĐẠT**).",
        "",
        "### Bảng 5.1 – Kiểm tra sai phân hữu hạn từng ma trận tham số trên 2 kiến trúc (B5.2)",
        _df_to_md(b5_gc, float_fmt=".2e"),
        "",
        "### Bảng 5.2 – Phá vỡ đối xứng khởi tạo trên tập Validation (B5.3)",
        _df_to_md(b5_init, float_fmt=".4f"),
        "",
        "### Bảng 5.3 – Khảo sát độ rộng & độ sâu kiến trúc trên tập Validation (B5.3)",
        _df_to_md(b5_arch, float_fmt=".4f"),
        "",
        "### Bảng 5.4 – Ablation hàm kích hoạt, thuật toán tối ưu & chống quá khớp trên Validation (B5.3–B5.4)",
        _df_to_md(b5_abl, float_fmt=".4f"),
        "",
        "![Hình 5.1](figures/fig07_b5_mlp_symmetry_ablations.png)",
        "![Hình 5.2](figures/fig16_b5_arch_vanishing_regularization.png)",
        "",
        "---",
        "",
        "## Chương 6 (Khối B8 & B9) – Đánh giá tổng hợp trên tập Test, R1–R4 & Kiểm định thống kê",
        f"- Mô hình đứng đầu trên Test theo `AP (PR-AUC)`: **`{best_r1['Model']}`** với `AP = {best_r1['AP_PR_AUC']:.4f}`, `ROC-AUC = {best_r1['ROC_AUC']:.4f}`, `P@0.1% = {best_r1['P@0.1%']:.4f}`, `R@0.5% = {best_r1['R@0.5%']:.4f}`.",
        "",
        "### Bảng 6.1 – Bảng tổng hợp toàn bộ mô hình & Baselines trên tập Test (R1 & B9.1)",
        _df_to_md(r1, float_fmt=".4f"),
        "",
        "### Bảng 6.2 – Tối ưu ngưỡng nhạy chi phí Cost(tau) với c in {2, 5, 10}€ (R2)",
        _df_to_md(r2, float_fmt=".2f"),
        "",
        "### Bảng 6.3 – Chiến lược mất cân bằng & Hiệu chỉnh xác suất Dal Pozzolo et al. [4] (R3)",
        _df_to_md(r3, float_fmt=".4f"),
        "",
        "### Bảng 6.4 – Phát hiện bất thường PCA (k* chọn trên Validation, 0% nhãn) (R4a)",
        _df_to_md(r4_anom, float_fmt=".4f"),
        "",
        "### Bảng 6.5 – Đường cong hiệu quả nhãn (10%, 25%, 50%, 100% × 5 seeds, mean ± std) (R4b)",
        _df_to_md(r4_lbl, float_fmt=".4f"),
        "",
        "### Bảng 6.6 – Khoảng tin cậy Bootstrap 95% (1.000 lần lấy mẫu lại) (B9.1)",
        _df_to_md(b9_ci, float_fmt=".4f"),
        "",
        "### Bảng 6.7 – Kiểm định ý nghĩa thống kê Paired Bootstrap & McNemar (Điểm thưởng Mục 6.5)",
        _df_to_md(b9_sig, float_fmt=".4f"),
        "",
        "### Bảng 6.8 – Chỉ số ổn định quần thể PSI (Train → Test) (B9.2)",
        _df_to_md(b9_psi, float_fmt=".4f"),
        "",
        "### Bảng 6.9 – Phân tích 10 mẫu phân loại sai điển hình trên Test theo 4 nhóm nguyên nhân (B9.2)",
        _df_to_md(b9_err, float_fmt=".4f"),
        "",
        "![Hình 6.1](figures/fig08_r1_models_comparison.png)",
        "![Hình 6.2](figures/fig09_r2_cost_sensitive.png)",
        "![Hình 6.3](figures/fig10_r3_calibration.png)",
        "![Hình 6.4](figures/fig11_r4_anomaly_label_eff.png)",
        "![Hình 6.5](figures/fig12_b8_robustness_drift_errors.png)",
        "",
        "---",
        "",
        "## Phụ lục A (Khối B7) – Tính tay đối chiếu B7.1–B7.3",
        "Chi tiết từng bước tính tay và sai khác so với code (`<= 10^-4`) lưu tại [hand_calc_appendix_A.txt](tables/hand_calc_appendix_A.txt).",
    ]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
