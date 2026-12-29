"""
run_all.py
Quy trình thực nghiệm tổng thể cho Đề 1 – Phát hiện giao dịch gian lận thẻ tín dụng
Học phần: Học máy nâng cao (Mã HP: 004295) – Trường Đại học Điện lực:
  - Khối B1 (Chương 1): Từ điển dữ liệu & thang đo, lọc trùng hoàn toàn + chặn trùng vắt ngang tập,
                        chia 60/20/20 theo thời gian, kiểm chứng chu kỳ ngày/đêm, Z-score fit trên Train.
  - Khối B6 (Chương 3): Tương quan & Fisher Ratio, 6 đặc trưng miền không rò rỉ, PCA & LDA tự cài đặt,
                        Chọn đặc trưng 3 họ (Filter, Wrapper SFS, Embedded L1), Đối chiếu 4 tập đặc trưng (Hughes).
  - Khối B3 (Chương 4a): Hồi quy Logistic + Weighted BCE + L2 (6 biến thể GD), đối chứng cùng khởi tạo &
                         cùng eta theo số cập nhật, khảo sát eta, Z-score vs Raw & số điều kiện Hessian kappa,
                         grad_check (< 1e-6), đối chiếu khớp chính xác L2 với sklearn trên Validation (<= 0,005).
  - Khối B4 (Chương 4b): PLA & Pocket (x_tilde = (x, 1)), kiểm chứng LP vô nghiệm [3, §8.6.1], bất biến eta,
                         5 seed xáo trộn, Z-score vs Raw, 0-1 vs cân bằng lớp, và vùng quyết định 2D (B4.4).
  - Khối B5 (Chương 5): MLP NumPy tổng quát L tầng (BP1–BP4, Inverted Dropout), grad_check trên >= 2 kiến trúc,
                        phá vỡ đối xứng, Vanishing Gradient từng tầng trên Sigmoid 4 tầng ẩn vs ReLU,
                        khảo sát >= 4 cấu hình độ rộng/độ sâu & kỹ thuật chống quá khớp trên Validation.
  - Khối B8 (R1–R4):    PR/ROC toàn bộ mô hình, tối ưu Cost(tau) với c in {2, 5, 10}, hiệu chỉnh Bayes
                        Dal Pozzolo [4] & SMOTE, PCA T^2 / SPE-Q (chọn k* trên Val) & Hiệu quả nhãn 5 seed.
  - Khối B7 (Phụ lục A): Tính tay đối chiếu B7.1(a) (eta=0,1), B7.1(b) (x_tilde=(x,1)), B7.2 (mẫu #1), B7.3.
  - Khối B9 (Chương 6): Bảng Test tổng hợp kèm Baselines, Bootstrap 95% CI (1.000 lần), Kiểm định ý nghĩa
                        thống kê Paired Bootstrap & McNemar (+0,25đ), PSI drift & 10 mẫu lỗi gom 4 nhóm.

Lệnh chạy chuẩn: python run_all.py --seed 2027
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.linear_model import LogisticRegression as SklearnLogReg
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier as SklearnMLP

from data.download_data import compute_sha256, ensure_dataset
from src.data_prep import (
    build_data_dictionary_table,
    build_dataset_summary_table,
    chronological_split_and_clean,
    prepare_base_arrays,
)
from src.evaluate import (
    bootstrap_ci,
    calibrate_undersampling_probs,
    compute_calibration_metrics,
    compute_fraud_cost,
    compute_psi,
    evaluate_ranking_metrics,
    extract_error_samples,
    make_smote_train,
    paired_bootstrap_and_mcnemar,
    psi_status,
    tune_cost_threshold,
    tune_max_f1_threshold,
)
from src.features import (
    DomainFeatureEngineer,
    LDANumpy,
    PCANumpy,
    build_pca_comparison_table,
    check_v1_v28_orthogonality,
    compute_fisher_scores,
    compute_high_correlation_pairs,
    compute_pca_reconstruction_curve,
    extract_pca_loadings_table,
    select_features_three_families,
    summarize_domain_features,
)
from src.hand_calc import compute_hand_calc_details, run_hand_calculations
from src.mlp import MLPNumpy, grad_check_mlp_multi_arch
from src.optim_linear import (
    LogisticRegressionGD,
    compare_gd_vs_momentum_same_init_lr,
    compute_hessian_condition_number,
    compute_sample_weights,
    extract_logistic_feature_weights,
    grad_check_logistic_detail,
)
from src.perceptron import (
    PerceptronPLA,
    PocketPerceptron,
    check_eta_invariance,
    check_linear_separability_lp,
)
from src.plotting import (
    plot_fig01_b1_eda,
    plot_fig02_b2_fisher_domain,
    plot_fig03_b2_pca_lda,
    plot_fig04_b3_optimizers,
    plot_fig05_b3_lr_and_weights,
    plot_fig06_b4_perceptron,
    plot_fig07_b5_mlp,
    plot_fig08_r1_comparison,
    plot_fig09_r2_cost_sensitive,
    plot_fig10_r3_calibration,
    plot_fig11_r4_anomaly_and_label_eff,
    plot_fig12_b8_robustness,
    plot_fig13_b1_diurnal_and_topv,
    plot_fig14_b6_feature_selection_hughes,
    plot_fig15_b4_decision_boundaries_2d,
    plot_fig16_b5_arch_vanishing_regularization,
)
from src.report_gen import generate_detailed_report


def make_balanced_subsample(
    X: np.ndarray, y: np.ndarray, neg_pos_ratio: int = 15, seed: int = 2027
) -> tuple[np.ndarray, np.ndarray, float]:
    """Random undersampling trên tập Train trả về (X_sub, y_sub, beta = N_neg_sub / N_neg_orig)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_neg_sub = min(len(neg_idx), max(len(pos_idx) * neg_pos_ratio, 1000))
    neg_sel = rng.choice(neg_idx, size=n_neg_sub, replace=False)
    sel = np.concatenate([pos_idx, neg_sel])
    rng.shuffle(sel)
    beta = float(n_neg_sub / max(len(neg_idx), 1))
    return X[sel], y[sel], beta


def make_oversampled_train(
    X: np.ndarray, y: np.ndarray, pos_target_ratio: float = 0.20, seed: int = 2027
) -> tuple[np.ndarray, np.ndarray]:
    """Random oversampling lớp thiểu số chỉ trên tập Train."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos_target = int(len(neg_idx) * pos_target_ratio / (1.0 - pos_target_ratio))
    n_pos_target = min(max(n_pos_target, len(pos_idx)), 30000)
    pos_over = rng.choice(pos_idx, size=n_pos_target, replace=True)
    sel = np.concatenate([neg_idx, pos_over])
    rng.shuffle(sel)
    return X[sel], y[sel]


def _jsonify(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify(v) for v in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="HMNC 004295 - Đề 1 Full Reproducible Pipeline")
    parser.add_argument("--seed", type=int, default=2027, help="SEED = 2026 + G (mặc định 2027 cho Nhóm G=01)")
    parser.add_argument("--csv", type=str, default="data/creditcard.csv")
    args = parser.parse_args()

    SEED = args.seed
    np.random.seed(SEED)
    t_start = time.perf_counter()

    fig_dir = "results/figures"
    tab_dir = "results/tables"
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)
    for old_png in glob.glob(f"{fig_dir}/fig[1-9]_*.png"):
        try:
            os.remove(old_png)
        except OSError:
            pass

    print(f"=== BẮT ĐẦU PIPELINE ĐỀ 1 (HMNC 004295) | SEED={SEED} ===")

    # ==================================================================
    # KHỐI B1 (CHƯƠNG 1): NẠP, TỪ ĐIỂN DỮ LIỆU, LỌC TRÙNG & CHIA 60/20/20
    # ==================================================================
    df_raw, data_source = ensure_dataset(csv_path=args.csv, allow_synthetic=True, seed=SEED)
    dataset_sha256 = compute_sha256(args.csv) if os.path.exists(args.csv) else "N/A"
    df_dict = build_data_dictionary_table(df_raw)
    df_dict.to_csv(f"{tab_dir}/b1_data_dictionary.csv", index=False)

    df_train_raw, df_val_raw, df_test_raw, split_stats = chronological_split_and_clean(df_raw)
    df_b1_summary = build_dataset_summary_table(df_train_raw, df_val_raw, df_test_raw, split_stats)
    df_b1_summary.to_csv(f"{tab_dir}/b1_dataset_summary.csv", index=False)

    plot_fig01_b1_eda(df_train_raw, df_val_raw, df_test_raw, split_stats, f"{fig_dir}/fig01_b1_eda_chronological.png")
    plot_fig13_b1_diurnal_and_topv(df_train_raw, split_stats, f"{fig_dir}/fig13_b1_eda_diurnal_and_topv.png")
    print(
        f"[B1] Nguồn={data_source} | Clean={split_stats['n_clean']:,} | "
        f"ExactDup={split_stats['n_exact_duplicates_removed']} | "
        f"CrossSplitDup={split_stats['n_cross_split_duplicates_removed']} | "
        f"Day/Night={split_stats['diurnal_day_to_night_ratio']}x"
    )

    # ==================================================================
    # KHỐI B6 (CHƯƠNG 3): ĐẶC TRƯNG MIỀN, PCA, LDA & CHỌN ĐẶC TRƯNG 3 HỌ
    # ==================================================================
    v_ortho = check_v1_v28_orthogonality(df_train_raw, df_raw)
    fe = DomainFeatureEngineer().fit(df_train_raw)
    df_train_fe = fe.transform(df_train_raw)
    df_val_fe = fe.transform(df_val_raw)
    df_test_fe = fe.transform(df_test_raw)

    base_data = prepare_base_arrays(df_train_raw, df_val_raw, df_test_raw)
    fe_data = prepare_base_arrays(df_train_fe, df_val_fe, df_test_fe)

    df_high_corr = compute_high_correlation_pairs(fe_data.X_train, fe_data.feature_names, threshold=0.35)
    df_high_corr.to_csv(f"{tab_dir}/b6_high_correlations.csv", index=False)

    fisher_scores = compute_fisher_scores(fe_data.X_train, fe_data.y_train)
    df_fisher = pd.DataFrame({
        "Feature": fe_data.feature_names,
        "Fisher_Score": fisher_scores,
        "Is_Domain_Feature": [f in DomainFeatureEngineer.DOMAIN_FEATURE_NAMES for f in fe_data.feature_names],
    }).sort_values("Fisher_Score", ascending=False).reset_index(drop=True)
    df_fisher.to_csv(f"{tab_dir}/b2_fisher_scores.csv", index=False)

    df_dom_stats = summarize_domain_features(df_train_fe, fisher_scores, fe_data.feature_names)
    df_dom_stats.to_csv(f"{tab_dir}/b2_domain_features_stats.csv", index=False)

    top2_names = df_fisher["Feature"].iloc[:2].tolist()
    top2_idx = [fe_data.feature_names.index(n) for n in top2_names]

    # B6.3: PCA tự cài đặt vs sklearn + sai số tái tạo MSE + hệ số tải PC1/PC2
    pca_np = PCANumpy(n_components=20).fit(fe_data.X_train)
    pca_sk = SklearnPCA(n_components=20, svd_solver="full", random_state=SEED).fit(fe_data.X_train)
    df_pca_cmp = build_pca_comparison_table(pca_np, pca_sk.explained_variance_, pca_sk.explained_variance_ratio_)
    df_pca_cmp.to_csv(f"{tab_dir}/b2_pca_variance.csv", index=False)
    var_diff = float(df_pca_cmp["Abs_Diff"].max())
    eigval_diff = float(df_pca_cmp["Eigenvalue_Abs_Diff"].max())
    assert eigval_diff < 1e-6 and var_diff < 1e-6, f"Sai khác PCA vượt ngưỡng: {eigval_diff}"

    df_pca_recon = compute_pca_reconstruction_curve(fe_data.X_train, fe_data.X_val)
    df_pca_recon.to_csv(f"{tab_dir}/b6_pca_reconstruction_mse.csv", index=False)

    df_pca_loadings = extract_pca_loadings_table(pca_np, fe_data.feature_names, top_n=14)
    df_pca_loadings.to_csv(f"{tab_dir}/b6_pca_loadings_pc1_pc2.csv", index=False)

    pca_2d_model = PCANumpy(n_components=2).fit(fe_data.X_train)
    Z_pca_2d = pca_2d_model.transform(fe_data.X_train)
    lda_np = LDANumpy().fit(fe_data.X_train, fe_data.y_train)
    Z_lda_1d = lda_np.transform(fe_data.X_train).ravel()

    # B6.4: Chọn đặc trưng từ 3 họ phương pháp (chỉ dùng Train + Validation!)
    fs_result = select_features_three_families(
        fe_data.X_train, fe_data.y_train, fe_data.X_val, fe_data.y_val, fe_data.feature_names, seed=SEED
    )
    fs_result["summary_df"].to_csv(f"{tab_dir}/b6_feature_selection_summary.csv", index=False)

    plot_fig02_b2_fisher_domain(
        df_fisher, df_train_fe, DomainFeatureEngineer.DOMAIN_FEATURE_NAMES, f"{fig_dir}/fig02_b2_fisher_domain_features.png"
    )
    plot_fig03_b2_pca_lda(
        df_pca_cmp, df_pca_recon, Z_pca_2d, Z_lda_1d, fe_data.y_train, pca_2d_model.explained_variance_ratio_, SEED, f"{fig_dir}/fig03_b2_pca_lda_projection.png"
    )
    print(
        f"[B6] Top-2 Fisher={top2_names} | V1-V28 max corr={v_ortho['max_abs_offdiag_corr']:.5f} | "
        f"PCA Δλ={eigval_diff:.2e} | Best FS={fs_result['best_family']} (k={len(fs_result['best_selected_idx'])})"
    )

    # ==================================================================
    # KHỐI B3 (CHƯƠNG 4 PHẦN 1): HỒI QUY LOGISTIC + 6 THUẬT TOÁN GD
    # ==================================================================
    grad_detail_lr = grad_check_logistic_detail(fe_data.X_train[:200], fe_data.y_train[:200], seed=SEED)
    grad_err_lr = grad_detail_lr["rel_err"]
    assert grad_detail_lr["passed_1e_6"], f"grad_check Logistic thất bại: {grad_err_lr}"

    X_sub, y_sub, beta_sub = make_balanced_subsample(fe_data.X_train, fe_data.y_train, neg_pos_ratio=15, seed=SEED)
    X_sub_raw, y_sub_raw, _ = make_balanced_subsample(fe_data.X_train_raw, fe_data.y_train, neg_pos_ratio=15, seed=SEED)

    # B3.2: Cùng khởi tạo & cùng tốc độ học eta theo SỐ LẦN CẬP NHẬT
    same_init_res = compare_gd_vs_momentum_same_init_lr(
        X_sub, y_sub, fe_data.X_val, fe_data.y_val, eta=0.08, n_updates=120, target_loss=0.26, seed=SEED
    )
    same_init_res["table"].to_csv(f"{tab_dir}/b3_same_init_lr_updates.csv", index=False)

    # 6 thuật toán GD đánh giá trên VALIDATION (chống rò rỉ tập Test!)
    opt_configs = [
        ("batch_gd", 0.10),
        ("sgd", 0.005),
        ("minibatch", 0.05),
        ("momentum", 0.05),
        ("nag", 0.05),
        ("adam", 0.02),
    ]
    opt_rows = []
    opt_histories = {}
    for opt_name, lr_val in opt_configs:
        m = LogisticRegressionGD(
            optimizer=opt_name, lr=lr_val, epochs=35, batch_size=256, l2_reg=1e-4, pos_weight=5.0, seed=SEED
        ).fit(X_sub, y_sub, max_steps_per_epoch=40 if opt_name == "sgd" else None)
        opt_histories[opt_name] = {
            "lr": lr_val,
            "loss": m.loss_history_,
            "time": m.time_history_,
            "grad_norm": m.grad_norm_history_,
        }
        metrics_va = evaluate_ranking_metrics(fe_data.y_val, m.predict_proba(fe_data.X_val))
        opt_rows.append({
            "Optimizer": opt_name,
            "Eval_Split": "Validation",
            "LR": lr_val,
            "Train_Time_s": round(m.time_history_[-1], 4),
            "Final_Loss": m.loss_history_[-1],
            "Final_Grad_Norm": m.grad_norm_history_[-1],
            "Val_AP": metrics_va["AP_PR_AUC"],
            **metrics_va,
        })

    # B3.3: Khảo sát tốc độ học eta trên thang log (hội tụ chậm, tốt, dao động, phân kỳ) trên Validation
    lr_histories = {}
    lr_sweep_rows = []
    for eta_val, regime in [
        (1e-3, "Hội tụ rất chậm"),
        (1e-2, "Hội tụ chậm"),
        (1e-1, "Hội tụ ổn định"),
        (1.0, "Hội tụ nhanh / sát ngưỡng"),
        (4.2, "Dao động / Phân kỳ (vượt 2/L)"),
    ]:
        m_lr = LogisticRegressionGD(
            optimizer="batch_gd", lr=eta_val, epochs=40, l2_reg=1e-4, pos_weight=5.0, seed=SEED
        ).fit(X_sub, y_sub)
        lr_histories[eta_val] = m_lr.loss_history_
        met_lr_va = evaluate_ranking_metrics(fe_data.y_val, m_lr.predict_proba(fe_data.X_val))
        lr_sweep_rows.append({
            "Eta": eta_val,
            "Regime": regime,
            "Eval_Split": "Validation",
            "Init_Loss": m_lr.loss_history_[0],
            "Final_Loss": m_lr.loss_history_[-1],
            "Min_Loss": min(m_lr.loss_history_),
            "Final_Grad_Norm": m_lr.grad_norm_history_[-1],
            "Val_AP": met_lr_va["AP_PR_AUC"],
            "AP_PR_AUC": met_lr_va["AP_PR_AUC"],
            "ROC_AUC": met_lr_va["ROC_AUC"],
        })
    pd.DataFrame(lr_sweep_rows).to_csv(f"{tab_dir}/b3_lr_sweep.csv", index=False)

    # B3.3: Có chuẩn hóa Z-score vs Không chuẩn hóa Raw + Số điều kiện Hessian kappa
    hess_z = compute_hessian_condition_number(X_sub, y_sub, l2_reg=1e-4, pos_weight=5.0)
    hess_raw = compute_hessian_condition_number(X_sub_raw, y_sub_raw, l2_reg=1e-4, pos_weight=5.0)
    m_zscore_cmp = LogisticRegressionGD(
        optimizer="batch_gd", lr=0.05, epochs=40, l2_reg=1e-4, pos_weight=5.0, seed=SEED
    ).fit(X_sub, y_sub)
    m_raw_cmp = LogisticRegressionGD(
        optimizer="batch_gd", lr=1e-5, epochs=40, l2_reg=1e-4, pos_weight=5.0, seed=SEED
    ).fit(X_sub_raw, y_sub_raw)
    norm_vs_raw = {
        "zscore_loss": m_zscore_cmp.loss_history_,
        "raw_loss": m_raw_cmp.loss_history_,
        "kappa_zscore": hess_z["condition_number_kappa"],
        "kappa_raw": hess_raw["condition_number_kappa"],
        "val_ap_zscore": float(average_precision_score(fe_data.y_val, m_zscore_cmp.predict_proba(fe_data.X_val))),
        "val_ap_raw": float(average_precision_score(fe_data.y_val, m_raw_cmp.predict_proba(fe_data.X_val_raw))),
    }

    # B3.4(b): Mô hình Logistic chính (trên toàn bộ Train) đối chiếu KHỚP CHÍNH XÁC hệ số L2 với sklearn
    l2_main = 1e-4
    n_tr_full = fe_data.X_train.shape[0]
    sw_tr_full = compute_sample_weights(fe_data.y_train, pos_weight=None)
    log_main = LogisticRegressionGD(
        optimizer="adam", lr=0.025, epochs=55, batch_size=2048, l2_reg=l2_main, seed=SEED
    ).fit(fe_data.X_train, fe_data.y_train, fe_data.X_val, fe_data.y_val)
    log_base = LogisticRegressionGD(
        optimizer="adam", lr=0.025, epochs=55, batch_size=2048, l2_reg=l2_main, seed=SEED
    ).fit(base_data.X_train, base_data.y_train)

    # Trong sklearn: hàm mục tiêu là sum(s_i * BCE_i) + 1/(2*C) ||w||^2 = N * [ (1/N) sum(s_i * BCE_i) + (l2_main/2) ||w||^2 ]
    # => C = 1 / (N * l2_main) đảm bảo hai bài toán lồi trùng khít nghiệm toàn cục!
    t0_sk_lr = time.perf_counter()
    c_exact = 1.0 / (n_tr_full * l2_main)
    sk_lr = SklearnLogReg(C=c_exact, max_iter=500, solver="lbfgs", random_state=SEED).fit(
        fe_data.X_train, fe_data.y_train, sample_weight=sw_tr_full
    )
    t_sk_lr = time.perf_counter() - t0_sk_lr

    met_log_main_va = evaluate_ranking_metrics(fe_data.y_val, log_main.predict_proba(fe_data.X_val))
    met_sk_lr_va = evaluate_ranking_metrics(fe_data.y_val, sk_lr.predict_proba(fe_data.X_val)[:, 1])
    logreg_sklearn_val_ap_diff = abs(met_log_main_va["AP_PR_AUC"] - met_sk_lr_va["AP_PR_AUC"])

    opt_rows.append({
        "Optimizer": "Logistic_Full_Adam",
        "Eval_Split": "Validation",
        "LR": 0.025,
        "Train_Time_s": round(log_main.time_history_[-1], 4),
        "Final_Loss": log_main.loss_history_[-1],
        "Final_Grad_Norm": log_main.grad_norm_history_[-1],
        "Val_AP": met_log_main_va["AP_PR_AUC"],
        **met_log_main_va,
    })
    opt_rows.append({
        "Optimizer": "sklearn_LogReg",
        "Eval_Split": "Validation",
        "LR": 0.0,
        "Train_Time_s": round(t_sk_lr, 4),
        "Final_Loss": np.nan,
        "Final_Grad_Norm": np.nan,
        "Val_AP": met_sk_lr_va["AP_PR_AUC"],
        **met_sk_lr_va,
    })
    df_opt = pd.DataFrame(opt_rows)
    df_opt.to_csv(f"{tab_dir}/b3_optimizers_comparison.csv", index=False)

    df_log_weights = extract_logistic_feature_weights(log_main, fe_data.feature_names)
    df_log_weights.to_csv(f"{tab_dir}/b3_logistic_weights.csv", index=False)

    plot_fig04_b3_optimizers(same_init_res, opt_histories, df_opt, f"{fig_dir}/fig04_b3_gd_optimizers.png")
    plot_fig05_b3_lr_and_weights(lr_histories, norm_vs_raw, df_log_weights, grad_err_lr, f"{fig_dir}/fig05_b3_lr_sweep_and_weights.png")
    print(
        f"[B3] grad_check={grad_err_lr:.2e} | Hessian κ(Raw)={hess_raw['condition_number_kappa']:.2e} -> "
        f"κ(Z)={hess_z['condition_number_kappa']:.1f} | |Val AP NumPy - sklearn|={logreg_sklearn_val_ap_diff:.5f}"
    )

    # ==================================================================
    # KHỐI B4 (CHƯƠNG 4 PHẦN 2): PERCEPTRON (PLA), POCKET & BIÊN 2D
    # ==================================================================
    lp_check = check_linear_separability_lp(X_sub, y_sub, max_samples=2500, seed=SEED)
    eta_inv = check_eta_invariance(X_sub[:1500], y_sub[:1500], seed=SEED)

    pocket_seeds = [SEED, SEED + 10, SEED + 20, SEED + 30, SEED + 40]
    pocket_models = []
    b4_rows = []
    val_aps_pocket_z = []
    val_aps_pocket_raw = []
    for sd in pocket_seeds:
        pk = PocketPerceptron(eta=1.0, max_epochs=35, class_balanced=True, seed=sd).fit(X_sub, y_sub)
        pocket_models.append(pk)
        met_pk_va = evaluate_ranking_metrics(fe_data.y_val, pk.predict_proba(fe_data.X_val))
        val_aps_pocket_z.append(met_pk_va["AP_PR_AUC"])
        b4_rows.append({
            "Model": "Pocket_Perceptron",
            "Scaling": "Z-score",
            "Eval_Split": "Validation",
            "Seed": sd,
            "Best_Weighted_Err_Pct": round(pk.best_weighted_error_history_[-1] * 100.0, 3),
            "Best_Raw_Err_Sub": pk.best_error_history_[-1],
            "LP_Separable": lp_check["is_linearly_separable"],
            "Eta_Invariance_Agree": eta_inv["prediction_agreement"],
            **met_pk_va,
        })

        pk_raw = PocketPerceptron(eta=1.0, max_epochs=25, class_balanced=True, seed=sd).fit(X_sub_raw, y_sub_raw)
        met_raw_va = evaluate_ranking_metrics(fe_data.y_val, pk_raw.predict_proba(fe_data.X_val_raw))
        val_aps_pocket_raw.append(met_raw_va["AP_PR_AUC"])

    # Pocket không trọng số lớp (0-1 thô trên dữ liệu gốc mất cân bằng) để chứng minh hiện tượng lớp đa số lấn át
    pk_unweighted = PocketPerceptron(eta=1.0, max_epochs=15, class_balanced=False, seed=SEED).fit(
        fe_data.X_train[:40000], fe_data.y_train[:40000]
    )
    met_pk_unw_va = evaluate_ranking_metrics(fe_data.y_val, pk_unweighted.predict_proba(fe_data.X_val))
    b4_rows.append({
        "Model": "Pocket_Unweighted_01",
        "Scaling": "Z-score (0-1 thô)",
        "Eval_Split": "Validation",
        "Seed": SEED,
        "Best_Weighted_Err_Pct": np.nan,
        "Best_Raw_Err_Sub": pk_unweighted.best_error_history_[-1],
        "LP_Separable": lp_check["is_linearly_separable"],
        "Eta_Invariance_Agree": eta_inv["prediction_agreement"],
        **met_pk_unw_va,
    })

    # Pocket trên dữ liệu Raw chưa chuẩn hóa (trung bình đại diện)
    pk_raw_rep = PocketPerceptron(eta=1.0, max_epochs=25, class_balanced=True, seed=SEED).fit(X_sub_raw, y_sub_raw)
    met_pk_raw_va = evaluate_ranking_metrics(fe_data.y_val, pk_raw_rep.predict_proba(fe_data.X_val_raw))
    b4_rows.append({
        "Model": "Pocket_Raw_Unscaled",
        "Scaling": "Raw (Không chuẩn hóa)",
        "Eval_Split": "Validation",
        "Seed": SEED,
        "Best_Weighted_Err_Pct": round(pk_raw_rep.best_weighted_error_history_[-1] * 100.0, 3),
        "Best_Raw_Err_Sub": pk_raw_rep.best_error_history_[-1],
        "LP_Separable": lp_check["is_linearly_separable"],
        "Eta_Invariance_Agree": eta_inv["prediction_agreement"],
        **met_pk_raw_va,
    })

    pla_model = PerceptronPLA(eta=1.0, max_epochs=25, seed=SEED).fit(X_sub, y_sub)
    met_pla_va = evaluate_ranking_metrics(fe_data.y_val, pla_model.predict_proba(fe_data.X_val))
    b4_rows.append({
        "Model": "PLA_Pure",
        "Scaling": "Z-score",
        "Eval_Split": "Validation",
        "Seed": SEED,
        "Best_Weighted_Err_Pct": np.nan,
        "Best_Raw_Err_Sub": pla_model.error_history_[-1],
        "LP_Separable": lp_check["is_linearly_separable"],
        "Eta_Invariance_Agree": eta_inv["prediction_agreement"],
        **met_pla_va,
    })
    pd.DataFrame(b4_rows).to_csv(f"{tab_dir}/b4_perceptron_summary.csv", index=False)
    plot_fig06_b4_perceptron(pocket_models, pocket_seeds, pla_model, eta_inv, lp_check, f"{fig_dir}/fig06_b4_perceptron_pocket.png")
    pocket_main = pocket_models[int(np.argmax(val_aps_pocket_z))]

    # B4.4: Vùng quyết định 2D trên 2 đặc trưng Fisher cao nhất (Pocket vs Logistic vs MLP)
    X_sub_2d = X_sub[:, top2_idx]
    X_val_2d = fe_data.X_val[:, top2_idx]
    pk_2d = PocketPerceptron(eta=1.0, max_epochs=35, class_balanced=True, seed=SEED).fit(X_sub_2d, y_sub)
    lr_2d = LogisticRegressionGD(optimizer="adam", lr=0.05, epochs=45, batch_size=256, pos_weight=5.0, seed=SEED).fit(X_sub_2d, y_sub)
    mlp_2d = MLPNumpy(
        layer_dims=[2, 24, 12, 1], hidden_activation="relu", init_method="he", optimizer="adam",
        lr=3e-3, epochs=35, batch_size=256, pos_weight=5.0, stratified_batch=False, early_stopping=False, seed=SEED
    ).fit(X_sub_2d, y_sub)
    models_2d = {"Pocket_2D": pk_2d, "Logistic_2D": lr_2d, "MLP_2D": mlp_2d}
    val_aps_2d = {
        k_m: float(average_precision_score(fe_data.y_val, mdl.predict_proba(X_val_2d)))
        for k_m, mdl in models_2d.items()
    }
    rng_vis = np.random.default_rng(SEED)
    vis_leg = rng_vis.choice(np.where(fe_data.y_val == 0)[0], size=min(1800, int(np.sum(fe_data.y_val == 0))), replace=False)
    vis_frd = np.where(fe_data.y_val == 1)[0]
    vis_idx = np.concatenate([vis_leg, vis_frd])
    plot_fig15_b4_decision_boundaries_2d(
        X_val_2d[vis_idx], fe_data.y_val[vis_idx], top2_names, models_2d, val_aps_2d,
        f"{fig_dir}/fig15_b4_decision_boundaries_2d.png"
    )
    print(
        f"[B4] LP Separable={lp_check['is_linearly_separable']} | Pocket Val AP={np.mean(val_aps_pocket_z):.4f}±{np.std(val_aps_pocket_z):.4f} "
        f"(Raw={np.mean(val_aps_pocket_raw):.4f}±{np.std(val_aps_pocket_raw):.4f}) | 2D AP={val_aps_2d}"
    )

    # ==================================================================
    # KHỐI B5 (CHƯƠNG 5): MẠNG NEURAL NHIỀU LỚP (MLP NUMPY)
    # ==================================================================
    grad_detail_mlp, df_gc_arch = grad_check_mlp_multi_arch(fe_data.X_train[:80], fe_data.y_train[:80], seed=SEED)
    df_gc_arch.to_csv(f"{tab_dir}/b5_grad_check_architectures.csv", index=False)
    grad_err_mlp = float(df_gc_arch[["dW_rel_err", "db_rel_err"]].to_numpy().max())
    assert grad_err_mlp < 1e-6, f"grad_check MLP thất bại: {grad_err_mlp}"

    d_in = fe_data.X_train.shape[1]

    # B5.3(a): Phá vỡ đối xứng khởi tạo trên Validation
    init_rows = []
    init_models = {}
    for init_m in ["zero", "const", "xavier", "he"]:
        m_init = MLPNumpy(
            layer_dims=[d_in, 32, 16, 1],
            hidden_activation="relu",
            init_method=init_m,
            optimizer="adam",
            lr=1e-3,
            epochs=20,
            batch_size=512,
            pos_weight=5.0,
            stratified_batch=False,
            early_stopping=False,
            seed=SEED,
        ).fit(X_sub, y_sub, fe_data.X_val, fe_data.y_val)
        init_models[init_m] = m_init
        met_va = evaluate_ranking_metrics(fe_data.y_val, m_init.predict_proba(fe_data.X_val))
        init_rows.append({
            "Init": init_m,
            "Eval_Split": "Validation",
            "Init_Neuron_Std": round(m_init.hidden_diversity_history_[0], 6),
            "Final_Neuron_Std": round(m_init.hidden_diversity_history_[-1], 6),
            "Final_Train_Loss": round(m_init.train_loss_history_[-1], 5),
            "Val_AP": met_va["AP_PR_AUC"],
            **met_va,
        })
    pd.DataFrame(init_rows).to_csv(f"{tab_dir}/b5_mlp_init_ablation.csv", index=False)

    # B5.3(b): Hiện tượng bão hòa & triệt tiêu đạo hàm (Vanishing Gradient) trên mạng sâu 4 tầng ẩn
    vanish_res = {}
    for act_v, ini_v, key_v in [
        ("sigmoid", "xavier", "sigmoid_grad_norms"),
        ("tanh", "xavier", "tanh_grad_norms"),
        ("relu", "he", "relu_grad_norms"),
    ]:
        m_deep = MLPNumpy(
            layer_dims=[d_in, 64, 32, 16, 8, 1],
            hidden_activation=act_v,
            init_method=ini_v,
            optimizer="sgd",
            lr=0.02,
            epochs=5,
            batch_size=256,
            pos_weight=5.0,
            stratified_batch=False,
            early_stopping=False,
            seed=SEED,
        ).fit(X_sub, y_sub)
        vanish_res[key_v] = np.mean(np.array(m_deep.layer_grad_norms_history_), axis=0).tolist()

    # B5.3(c): Khảo sát >= 4 kiến trúc độ rộng & độ sâu trên Validation
    arch_configs = [
        ("1 tầng ẩn hẹp (36→32→1)", [d_in, 32, 1]),
        ("2 tầng ẩn vừa (36→64→32→1)", [d_in, 64, 32, 1]),
        ("2 tầng ẩn rộng (36→128→64→1)", [d_in, 128, 64, 1]),
        ("3 tầng ẩn sâu (36→64→32→16→1)", [d_in, 64, 32, 16, 1]),
    ]
    arch_rows = []
    for arch_lbl, dims in arch_configs:
        m_ar = MLPNumpy(
            layer_dims=dims,
            hidden_activation="relu",
            init_method="he",
            optimizer="adam",
            lr=1e-3,
            l2_reg=1e-4,
            epochs=24,
            batch_size=512,
            pos_weight=5.0,
            stratified_batch=False,
            early_stopping=True,
            patience=6,
            seed=SEED,
        ).fit(X_sub, y_sub, fe_data.X_val, fe_data.y_val)
        n_params = sum(w.size + b.size for w, b in zip(m_ar.W, m_ar.b))
        met_ar = evaluate_ranking_metrics(fe_data.y_val, m_ar.predict_proba(fe_data.X_val))
        arch_rows.append({
            "Architecture": arch_lbl,
            "Layer_Dims": "->".join(map(str, dims)),
            "N_Params": n_params,
            "Best_Epoch": m_ar.best_epoch_,
            "Train_Time_s": round(m_ar.train_time_, 3),
            "Val_AP": met_ar["AP_PR_AUC"],
            "Val_ROC_AUC": met_ar["ROC_AUC"],
        })
    df_arch = pd.DataFrame(arch_rows)
    df_arch.to_csv(f"{tab_dir}/b5_mlp_arch_ablation.csv", index=False)

    # B5.3 & B5.4: Ablation hàm kích hoạt, optimizer & chống quá khớp trên Validation
    abl_configs = [
        ("ReLU + Adam + L2", "relu", "he", "adam", 1e-3, 1e-4, 0.0, False),
        ("Tanh + Adam + L2", "tanh", "xavier", "adam", 1e-3, 1e-4, 0.0, False),
        ("Sigmoid + Adam + L2", "sigmoid", "xavier", "adam", 2e-3, 1e-4, 0.0, False),
        ("ReLU + Momentum + L2", "relu", "he", "momentum", 5e-3, 1e-4, 0.0, False),
        ("ReLU + SGD + L2", "relu", "he", "sgd", 8e-3, 1e-4, 0.0, False),
        ("ReLU + Adam + Dropout(0.2) + ES", "relu", "he", "adam", 1e-3, 1e-4, 0.20, True),
    ]
    abl_rows = []
    for lbl, act, ini, opt_m, lr_m, l2_m, drop_m, es_m in abl_configs:
        m_a = MLPNumpy(
            layer_dims=[d_in, 64, 32, 1],
            hidden_activation=act,
            init_method=ini,
            optimizer=opt_m,
            lr=lr_m,
            l2_reg=l2_m,
            dropout_rate=drop_m,
            epochs=25,
            batch_size=512,
            pos_weight=5.0,
            stratified_batch=False,
            early_stopping=es_m,
            patience=6,
            seed=SEED,
        ).fit(X_sub, y_sub, fe_data.X_val, fe_data.y_val)
        met_a_va = evaluate_ranking_metrics(fe_data.y_val, m_a.predict_proba(fe_data.X_val))
        abl_rows.append({
            "Variant": lbl,
            "Eval_Split": "Validation",
            "Activation": act,
            "Init": ini,
            "Optimizer": opt_m,
            "LR": lr_m,
            "Dropout": drop_m,
            "Train_Time_s": round(m_a.train_time_, 3),
            "Final_Train_Loss": round(m_a.train_loss_history_[-1], 5),
            "Val_AP": met_a_va["AP_PR_AUC"],
            **met_a_va,
        })
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(f"{tab_dir}/b5_mlp_ablations.csv", index=False)

    # B5.4: Đường cong chẩn đoán quá khớp (No Reg vs L2 vs Dropout + L2 + Early Stopping)
    reg_curves = {}
    for r_lbl, l2_r, dr_r, es_r in [
        ("Không chính quy (λ=0, p=0)", 0.0, 0.0, False),
        ("Chỉ L2 (λ=1e-3)", 1e-3, 0.0, False),
        ("Inverted Dropout (p=0.2) + L2 + ES", 3e-4, 0.20, True),
    ]:
        m_rg = MLPNumpy(
            layer_dims=[d_in, 128, 64, 1],
            hidden_activation="relu",
            init_method="he",
            optimizer="adam",
            lr=1.5e-3,
            l2_reg=l2_r,
            dropout_rate=dr_r,
            epochs=28,
            batch_size=256,
            pos_weight=5.0,
            stratified_batch=False,
            early_stopping=es_r,
            patience=6,
            seed=SEED,
        ).fit(X_sub, y_sub, fe_data.X_val, fe_data.y_val)
        reg_curves[r_lbl] = {
            "train_loss": m_rg.train_loss_history_,
            "val_loss": m_rg.val_loss_history_,
            "val_ap": float(average_precision_score(fe_data.y_val, m_rg.predict_proba(fe_data.X_val))),
        }

    # MLP chính trên toàn bộ tập Train (cấu hình thắng cuộc từ Validation) & Baseline đặc trưng gốc
    mlp_main = MLPNumpy(
        layer_dims=[d_in, 64, 32, 1],
        hidden_activation="relu",
        init_method="he",
        optimizer="adam",
        lr=1e-3,
        l2_reg=2e-4,
        dropout_rate=0.10,
        epochs=32,
        batch_size=1024,
        pos_weight=15.0,
        stratified_batch=True,
        early_stopping=True,
        patience=7,
        seed=SEED,
    ).fit(fe_data.X_train, fe_data.y_train, fe_data.X_val, fe_data.y_val)

    mlp_base = MLPNumpy(
        layer_dims=[base_data.X_train.shape[1], 64, 32, 1],
        hidden_activation="relu",
        init_method="he",
        optimizer="adam",
        lr=1e-3,
        l2_reg=2e-4,
        dropout_rate=0.10,
        epochs=32,
        batch_size=1024,
        pos_weight=15.0,
        stratified_batch=True,
        early_stopping=True,
        patience=7,
        seed=SEED,
    ).fit(base_data.X_train, base_data.y_train, base_data.X_val, base_data.y_val)

    # B5.5: Đối chiếu cùng cấu hình với sklearn.neural_network.MLPClassifier
    sk_mlp = SklearnMLP(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=2e-4,
        batch_size=1024,
        learning_rate_init=1e-3,
        max_iter=30,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=SEED,
    ).fit(fe_data.X_train, fe_data.y_train)

    plot_fig07_b5_mlp(init_models, df_abl, mlp_main, grad_err_mlp, f"{fig_dir}/fig07_b5_mlp_symmetry_ablations.png")
    plot_fig16_b5_arch_vanishing_regularization(
        vanish_res, df_arch, reg_curves, f"{fig_dir}/fig16_b5_arch_vanishing_regularization.png"
    )
    print(
        f"[B5] grad_check max={grad_err_mlp:.2e} | Vanishing Sigmoid L1/L5="
        f"{vanish_res['sigmoid_grad_norms'][0]:.2e}/{vanish_res['sigmoid_grad_norms'][-1]:.2e} | "
        f"MLP best_epoch={mlp_main.best_epoch_}"
    )

    # ==================================================================
    # KHỐI B6.5: SO SÁNH 4 TẬP ĐẶC TRƯNG TRÊN LOGISTIC (B3) & MLP (B5) – HUGHES
    # ==================================================================
    # Chọn số thành phần chính k_pca_sup trên Validation trước
    best_k_sup, best_k_sup_ap = 20, -1.0
    pca_sup_full = PCANumpy(n_components=d_in).fit(fe_data.X_train)
    Z_tr_all = pca_sup_full.transform(fe_data.X_train)
    Z_va_all = pca_sup_full.transform(fe_data.X_val)
    Z_te_all = pca_sup_full.transform(fe_data.X_test)
    for k_cand in [10, 15, 22, 28]:
        lr_k = LogisticRegressionGD(optimizer="adam", lr=0.025, epochs=30, batch_size=2048, l2_reg=1e-4, seed=SEED).fit(
            Z_tr_all[:, :k_cand], fe_data.y_train
        )
        ap_k = float(average_precision_score(fe_data.y_val, lr_k.predict_proba(Z_va_all[:, :k_cand])))
        if ap_k > best_k_sup_ap:
            best_k_sup_ap = ap_k
            best_k_sup = k_cand

    sel_idx_b6 = fs_result["best_selected_idx"]
    four_sets = [
        ("(i) Đặc trưng gốc (d=30)", base_data.X_train, base_data.X_val, base_data.X_test),
        ("(ii) Gốc + Miền (d=36)", fe_data.X_train, fe_data.X_val, fe_data.X_test),
        (f"(iii) PCA (k={best_k_sup})", Z_tr_all[:, :best_k_sup], Z_va_all[:, :best_k_sup], Z_te_all[:, :best_k_sup]),
        (f"(iv) Chọn đặc trưng (k={len(sel_idx_b6)})", fe_data.X_train[:, sel_idx_b6], fe_data.X_val[:, sel_idx_b6], fe_data.X_test[:, sel_idx_b6]),
    ]
    b65_rows = []
    seeds_b65 = [SEED, SEED + 7, SEED + 14]
    for set_label, Xtr_s, Xva_s, Xte_s in four_sets:
        d_s = Xtr_s.shape[1]
        lr_val_aps, lr_te_aps = [], []
        mlp_val_aps, mlp_te_aps = [], []
        for sd_s in seeds_b65:
            m_l = LogisticRegressionGD(
                optimizer="adam", lr=0.025, epochs=35, batch_size=2048, l2_reg=1e-4, seed=sd_s
            ).fit(Xtr_s, fe_data.y_train)
            lr_val_aps.append(float(average_precision_score(fe_data.y_val, m_l.predict_proba(Xva_s))))
            lr_te_aps.append(float(average_precision_score(fe_data.y_test, m_l.predict_proba(Xte_s))))

            m_m = MLPNumpy(
                layer_dims=[d_s, 64, 32, 1], hidden_activation="relu", init_method="he", optimizer="adam",
                lr=1e-3, l2_reg=2e-4, dropout_rate=0.10, epochs=24, batch_size=1024, pos_weight=15.0,
                stratified_batch=True, early_stopping=True, patience=5, seed=sd_s
            ).fit(Xtr_s, fe_data.y_train, Xva_s, fe_data.y_val)
            mlp_val_aps.append(float(average_precision_score(fe_data.y_val, m_m.predict_proba(Xva_s))))
            mlp_te_aps.append(float(average_precision_score(fe_data.y_test, m_m.predict_proba(Xte_s))))

        b65_rows.append({
            "Model_Family": "Logistic_B3",
            "Feature_Set": set_label,
            "Dim_d": d_s,
            "Val_AP_Mean": round(float(np.mean(lr_val_aps)), 5),
            "Val_AP_Std": round(float(np.std(lr_val_aps)), 5),
            "Test_AP_Mean": round(float(np.mean(lr_te_aps)), 5),
            "Test_AP_Std": round(float(np.std(lr_te_aps)), 5),
        })
        b65_rows.append({
            "Model_Family": "MLP_B5",
            "Feature_Set": set_label,
            "Dim_d": d_s,
            "Val_AP_Mean": round(float(np.mean(mlp_val_aps)), 5),
            "Val_AP_Std": round(float(np.std(mlp_val_aps)), 5),
            "Test_AP_Mean": round(float(np.mean(mlp_te_aps)), 5),
            "Test_AP_Std": round(float(np.std(mlp_te_aps)), 5),
        })
    df_b65 = pd.DataFrame(b65_rows)
    df_b65.to_csv(f"{tab_dir}/b6_four_feature_sets_hughes.csv", index=False)
    plot_fig14_b6_feature_selection_hughes(
        df_pca_loadings, fs_result, df_b65, f"{fig_dir}/fig14_b6_feature_selection_hughes.png"
    )

    # ==================================================================
    # KHỐI B8 – R3: XỬ LÝ MẤT CÂN BẰNG & HIỆU CHỈNH XÁC SUẤT DAL POZZOLO [4]
    # ==================================================================
    mlp_under = MLPNumpy(
        layer_dims=[d_in, 64, 32, 1],
        hidden_activation="relu",
        init_method="he",
        optimizer="adam",
        lr=1e-3,
        l2_reg=2e-4,
        epochs=28,
        batch_size=256,
        pos_weight=1.0,
        stratified_batch=False,
        early_stopping=True,
        patience=6,
        seed=SEED,
    ).fit(X_sub, y_sub, fe_data.X_val, fe_data.y_val)

    p_under_val_raw = mlp_under.predict_proba(fe_data.X_val)
    p_under_val_cal = calibrate_undersampling_probs(p_under_val_raw, beta=beta_sub)
    p_under_test_raw = mlp_under.predict_proba(fe_data.X_test)
    p_under_test_cal = calibrate_undersampling_probs(p_under_test_raw, beta=beta_sub)

    X_over, y_over = make_oversampled_train(fe_data.X_train, fe_data.y_train, pos_target_ratio=0.20, seed=SEED)
    mlp_over = MLPNumpy(
        layer_dims=[d_in, 64, 32, 1],
        hidden_activation="relu",
        init_method="he",
        optimizer="adam",
        lr=1e-3,
        l2_reg=2e-4,
        epochs=22,
        batch_size=512,
        pos_weight=1.0,
        stratified_batch=False,
        early_stopping=True,
        patience=5,
        seed=SEED,
    ).fit(X_over, y_over, fe_data.X_val, fe_data.y_val)
    p_over_val = mlp_over.predict_proba(fe_data.X_val)
    p_over_test = mlp_over.predict_proba(fe_data.X_test)

    X_smote, y_smote = make_smote_train(fe_data.X_train, fe_data.y_train, n_synthetic=7000, n_neg_keep=35000, seed=SEED)
    mlp_smote = MLPNumpy(
        layer_dims=[d_in, 64, 32, 1],
        hidden_activation="relu",
        init_method="he",
        optimizer="adam",
        lr=1e-3,
        l2_reg=2e-4,
        epochs=22,
        batch_size=512,
        pos_weight=1.0,
        stratified_batch=False,
        early_stopping=True,
        patience=5,
        seed=SEED,
    ).fit(X_smote, y_smote, fe_data.X_val, fe_data.y_val)
    p_smote_val = mlp_smote.predict_proba(fe_data.X_val)
    p_smote_test = mlp_smote.predict_proba(fe_data.X_test)

    probs_val_mlp = mlp_main.predict_proba(fe_data.X_val)
    probs_test_mlp = mlp_main.predict_proba(fe_data.X_test)

    r3_rows = []
    cal_curves = []
    for lbl, pv_s, pt_s in [
        ("Weighted_BCE (MLP)", probs_val_mlp, probs_test_mlp),
        ("Undersampling_Uncalibrated", p_under_val_raw, p_under_test_raw),
        ("Undersampling_Calibrated_[4]", p_under_val_cal, p_under_test_cal),
        ("Oversampling", p_over_val, p_over_test),
        ("SMOTE_k5", p_smote_val, p_smote_test),
    ]:
        cal_va = compute_calibration_metrics(fe_data.y_val, pv_s, n_bins=10)
        met_va = evaluate_ranking_metrics(fe_data.y_val, pv_s)
        cal_te = compute_calibration_metrics(fe_data.y_test, pt_s, n_bins=10)
        met_te = evaluate_ranking_metrics(fe_data.y_test, pt_s)
        r3_rows.append({
            "Strategy": lbl,
            "Val_AP": round(met_va["AP_PR_AUC"], 5),
            "Val_Brier": round(cal_va["brier"], 6),
            "Val_ECE": round(cal_va["ece"], 6),
            "Brier_Score": cal_te["brier"],
            "ECE": cal_te["ece"],
            "Log_Loss": cal_te["log_loss"],
            "Mean_Pred_Prob": cal_te["mean_pred_prob"],
            **met_te,
        })
        cal_curves.append({
            "name": lbl,
            "brier": cal_te["brier"],
            "ece": cal_te["ece"],
            "f1": met_te["F1"],
            "bins_df": cal_te["bins_df"],
        })
    pd.DataFrame(r3_rows).to_csv(f"{tab_dir}/r3_imbalance_calibration.csv", index=False)
    plot_fig10_r3_calibration(cal_curves, p_under_test_raw, p_under_test_cal, f"{fig_dir}/fig10_r3_calibration.png")

    # ==================================================================
    # KHỐI B8 – R4: PHÁT HIỆN BẤT THƯỜNG PCA (CHỌN k* TRÊN VAL) & LABEL EFFICIENCY (5 SEEDS)
    # ==================================================================
    X_legit_tr = fe_data.X_train[fe_data.y_train == 0]
    best_k_anom = 20
    best_spe_val_ap = -1.0
    for k_cand in [8, 12, 16, 20, 24, 28, 30]:
        pca_cand = PCANumpy(n_components=k_cand).fit(X_legit_tr)
        _, spe_va_c = pca_cand.anomaly_scores(fe_data.X_val)
        ap_spe_va = float(average_precision_score(fe_data.y_val, spe_va_c))
        if ap_spe_va > best_spe_val_ap:
            best_spe_val_ap = ap_spe_va
            best_k_anom = k_cand

    pca_anom = PCANumpy(n_components=best_k_anom).fit(X_legit_tr)
    t2_va, spe_va = pca_anom.anomaly_scores(fe_data.X_val)
    t2_te, spe_te = pca_anom.anomaly_scores(fe_data.X_test)

    # Chuẩn hóa điểm bất thường về [0, 1] qua hàm logistic trên log-ratio để đưa chung vào bảng R1
    spe_med_tr = max(float(np.median(pca_anom.anomaly_scores(X_legit_tr)[1])), 1e-12)
    t2_med_tr = max(float(np.median(pca_anom.anomaly_scores(X_legit_tr)[0])), 1e-12)
    spe_va_score = 1.0 / (1.0 + np.exp(-np.clip(np.log1p(spe_va / spe_med_tr) - 2.0, -40, 40)))
    spe_te_score = 1.0 / (1.0 + np.exp(-np.clip(np.log1p(spe_te / spe_med_tr) - 2.0, -40, 40)))
    pca_comb_te = 0.25 * np.log1p(t2_te / t2_med_tr) + 0.75 * np.log1p(spe_te / spe_med_tr)

    r4_anom_rows = [
        {"Detector": "PCA_Hotelling_T2", "N_Components": best_k_anom, "Val_Selected": True, **evaluate_ranking_metrics(fe_data.y_test, t2_te)},
        {"Detector": "PCA_SPE_Q", "N_Components": best_k_anom, "Val_Selected": True, **evaluate_ranking_metrics(fe_data.y_test, spe_te)},
        {"Detector": "PCA_Weighted_Log_T2_SPE", "N_Components": best_k_anom, "Val_Selected": True, **evaluate_ranking_metrics(fe_data.y_test, pca_comb_te)},
    ]
    df_r4_anom = pd.DataFrame(r4_anom_rows)
    df_r4_anom.to_csv(f"{tab_dir}/r4_pca_anomaly_detection.csv", index=False)

    # R4(b): Đường cong hiệu quả nhãn (10%, 25%, 50%, 100%) lặp 5 hạt giống ngẫu nhiên mỗi điểm!
    pos_tr_all = np.where(fe_data.y_train == 1)[0]
    neg_tr_all = np.where(fe_data.y_train == 0)[0]
    lbl_rows = []
    label_seeds = [SEED + 100 * i for i in range(5)]
    for frac in [0.10, 0.25, 0.50, 1.00]:
        k_pos = max(int(round(len(pos_tr_all) * frac)), 5)
        mlp_aps_f, mlp_rocs_f, mlp_r05_f = [], [], []
        lr_aps_f, lr_rocs_f = [], []
        for l_sd in label_seeds:
            rng_l = np.random.default_rng(l_sd)
            pos_keep = pos_tr_all if frac >= 1.0 else rng_l.choice(pos_tr_all, size=k_pos, replace=False)
            sel_idx = np.concatenate([neg_tr_all, pos_keep])
            m_frac = MLPNumpy(
                layer_dims=[d_in, 64, 32, 1],
                hidden_activation="relu",
                init_method="he",
                optimizer="adam",
                lr=1e-3,
                l2_reg=2e-4,
                dropout_rate=0.10,
                epochs=24,
                batch_size=1024,
                pos_weight=15.0,
                stratified_batch=True,
                early_stopping=True,
                patience=5,
                seed=l_sd,
            ).fit(fe_data.X_train[sel_idx], fe_data.y_train[sel_idx], fe_data.X_val, fe_data.y_val)
            l_frac = LogisticRegressionGD(
                optimizer="adam", lr=0.025, epochs=30, batch_size=2048, l2_reg=1e-4, seed=l_sd
            ).fit(fe_data.X_train[sel_idx], fe_data.y_train[sel_idx])

            met_m = evaluate_ranking_metrics(fe_data.y_test, m_frac.predict_proba(fe_data.X_test))
            met_l = evaluate_ranking_metrics(fe_data.y_test, l_frac.predict_proba(fe_data.X_test))
            mlp_aps_f.append(met_m["AP_PR_AUC"])
            mlp_rocs_f.append(met_m["ROC_AUC"])
            mlp_r05_f.append(met_m["R@0.5%"])
            lr_aps_f.append(met_l["AP_PR_AUC"])
            lr_rocs_f.append(met_l["ROC_AUC"])

        lbl_rows.append({
            "Fraud_Label_Pct": int(frac * 100),
            "N_Fraud_Train": k_pos,
            "N_Seeds": len(label_seeds),
            "MLP_AP": float(np.mean(mlp_aps_f)),
            "MLP_AP_Std": float(np.std(mlp_aps_f)),
            "MLP_ROC": float(np.mean(mlp_rocs_f)),
            "MLP_R@0.5%": float(np.mean(mlp_r05_f)),
            "LogReg_AP": float(np.mean(lr_aps_f)),
            "LogReg_AP_Std": float(np.std(lr_aps_f)),
            "LogReg_ROC": float(np.mean(lr_rocs_f)),
        })
    df_lbl = pd.DataFrame(lbl_rows)
    df_lbl.to_csv(f"{tab_dir}/r4_label_efficiency.csv", index=False)
    plot_fig11_r4_anomaly_and_label_eff(spe_te, fe_data.y_test, df_r4_anom, df_lbl, f"{fig_dir}/fig11_r4_anomaly_label_eff.png")

    # ==================================================================
    # KHỐI B8 (R1) & B9.1: SO SÁNH TOÀN BỘ MÔ HÌNH + BASELINES TRÊN TẬP TEST
    # ==================================================================
    prior_p = float(np.mean(fe_data.y_train))
    model_scores_val = {
        "Baseline_Majority": np.full(len(fe_data.y_val), prior_p),
        "PCA_SPE_Anomaly": spe_va_score,
        "PLA": pla_model.predict_proba(fe_data.X_val),
        "Pocket_Perceptron": pocket_main.predict_proba(fe_data.X_val),
        "Logistic_GD_Base": log_base.predict_proba(base_data.X_val),
        "Logistic_GD_FE": log_main.predict_proba(fe_data.X_val),
        "sklearn_LogReg": sk_lr.predict_proba(fe_data.X_val)[:, 1],
        "MLP_Numpy_Base": mlp_base.predict_proba(base_data.X_val),
        "MLP_Numpy_FE": probs_val_mlp,
        "MLP_Calibrated_FE": p_under_val_cal,
        "sklearn_MLP": sk_mlp.predict_proba(fe_data.X_val)[:, 1],
    }
    model_scores_test = {
        "Baseline_Majority": np.full(len(fe_data.y_test), prior_p),
        "PCA_SPE_Anomaly": spe_te_score,
        "PLA": pla_model.predict_proba(fe_data.X_test),
        "Pocket_Perceptron": pocket_main.predict_proba(fe_data.X_test),
        "Logistic_GD_Base": log_base.predict_proba(base_data.X_test),
        "Logistic_GD_FE": log_main.predict_proba(fe_data.X_test),
        "sklearn_LogReg": sk_lr.predict_proba(fe_data.X_test)[:, 1],
        "MLP_Numpy_Base": mlp_base.predict_proba(base_data.X_test),
        "MLP_Numpy_FE": probs_test_mlp,
        "MLP_Calibrated_FE": p_under_test_cal,
        "sklearn_MLP": sk_mlp.predict_proba(fe_data.X_test)[:, 1],
    }

    r1_rows = []
    tuned_taus = {}
    for name, sc_te in model_scores_test.items():
        met_05 = evaluate_ranking_metrics(fe_data.y_test, sc_te, threshold=0.5)
        tau_f1_m = tune_max_f1_threshold(fe_data.y_val, model_scores_val[name])
        tuned_taus[name] = tau_f1_m
        met_tuned = evaluate_ranking_metrics(fe_data.y_test, sc_te, threshold=tau_f1_m)
        r1_rows.append({
            "Model": name,
            "AP_PR_AUC": met_05["AP_PR_AUC"],
            "ROC_AUC": met_05["ROC_AUC"],
            "P@0.1%": met_05["P@0.1%"],
            "R@0.1%": met_05["R@0.1%"],
            "P@0.5%": met_05["P@0.5%"],
            "R@0.5%": met_05["R@0.5%"],
            "P@1.0%": met_05["P@1.0%"],
            "R@1.0%": met_05["R@1.0%"],
            "F1_at_0.5": met_05["F1"],
            "Val_Best_Tau_F1": round(tau_f1_m, 4),
            "F1_Val_Tuned": met_tuned["F1"],
            "TP": met_tuned["TP"],
            "FP": met_tuned["FP"],
            "FN": met_tuned["FN"],
            "TN": met_tuned["TN"],
        })
    df_r1 = pd.DataFrame(r1_rows).sort_values("AP_PR_AUC", ascending=False).reset_index(drop=True)
    df_r1.to_csv(f"{tab_dir}/r1_models_comparison.csv", index=False)
    plot_fig08_r1_comparison(fe_data.y_test, model_scores_test, df_r1, f"{fig_dir}/fig08_r1_models_comparison.png")
    print("\n[R1 & B9.1] Bảng kết quả tổng hợp trên tập Test (xếp theo AP / PR-AUC):")
    print(df_r1[["Model", "AP_PR_AUC", "ROC_AUC", "P@0.1%", "R@0.5%", "F1_at_0.5", "F1_Val_Tuned"]].to_string(index=False))

    # ==================================================================
    # KHỐI B8 – R2: TỐI ƯU NGƯỠNG NHẠY CHI PHÍ COST(TAU) TRÊN VALIDATION
    # ==================================================================
    tau_f1_mlp = tuned_taus["MLP_Numpy_FE"]
    tau_f1_cal = tuned_taus["MLP_Calibrated_FE"]

    r2_rows = []
    val_sweeps_cal = {}
    best_taus_cal = {}
    for mod_lbl, pv, pt, tf1 in [
        ("MLP_Weighted_BCE", probs_val_mlp, probs_test_mlp, tau_f1_mlp),
        ("MLP_Calibrated_[4]", p_under_val_cal, p_under_test_cal, tau_f1_cal),
    ]:
        for c_val in [2.0, 5.0, 10.0]:
            tau_cost, df_sw = tune_cost_threshold(fe_data.y_val, pv, fe_data.amount_val, c_val)
            if mod_lbl == "MLP_Calibrated_[4]":
                val_sweeps_cal[c_val] = df_sw
                best_taus_cal[c_val] = tau_cost
            base_cost_05 = compute_fraud_cost(fe_data.y_test, pt, fe_data.amount_test, 0.50, c_val)["total_cost"]
            for t_name, t_val in [("tau=0.50", 0.50), ("tau_maxF1", tf1), ("tau_cost_opt", tau_cost)]:
                res_c = compute_fraud_cost(fe_data.y_test, pt, fe_data.amount_test, t_val, c_val)
                savings_pct = 100.0 * (base_cost_05 - res_c["total_cost"]) / max(base_cost_05, 1e-12)
                r2_rows.append({
                    "Model": mod_lbl,
                    "c_inspect": c_val,
                    "Policy": t_name,
                    "Savings_vs_0.50_Pct": round(savings_pct, 2),
                    **res_c,
                })
    df_r2 = pd.DataFrame(r2_rows)
    df_r2.to_csv(f"{tab_dir}/r2_cost_sensitive_results.csv", index=False)
    plot_fig09_r2_cost_sensitive(val_sweeps_cal, best_taus_cal, df_r2, f"{fig_dir}/fig09_r2_cost_sensitive.png")

    # ==================================================================
    # KHỐI B7 & PHỤ LỤC A: TÍNH TAY ĐỐI CHIẾU B7.1 – B7.3
    # ==================================================================
    hand_report = run_hand_calculations(
        fe_data.X_train,
        fe_data.y_train,
        fe_data.feature_names,
        top2_idx,
        seed=SEED,
        out_path=f"{tab_dir}/hand_calc_appendix_A.txt",
    )
    hand_details = compute_hand_calc_details(
        fe_data.X_train, fe_data.y_train, fe_data.feature_names, top2_idx, seed=SEED
    )
    max_hand_code_diff = max(
        hand_details["b71a"]["code_diff"],
        hand_details["b71b"]["code_diff"],
        hand_details["b72"]["code_diff"],
        hand_details["b73"]["pca_code_diff"],
        hand_details["b73"]["lda_code_diff"],
    )
    assert max_hand_code_diff <= 1e-4, f"Sai khác tính tay vượt 1e-4: {max_hand_code_diff}"
    with open("results/hand_calc_details.json", "w", encoding="utf-8") as f:
        json.dump(_jsonify(hand_details), f, indent=2, ensure_ascii=False)
    print("\n" + hand_report)

    # ==================================================================
    # KHỐI B9 & BONUS 6.5: BOOTSTRAP 95% CI, PAIRED BOOTSTRAP + MCNEMAR, PSI & 10 MẪU LỖI
    # ==================================================================
    ci_models = [
        ("MLP_Numpy_FE", probs_test_mlp, tuned_taus["MLP_Numpy_FE"]),
        ("MLP_Calibrated_FE", p_under_test_cal, tuned_taus["MLP_Calibrated_FE"]),
        ("MLP_Numpy_Base", model_scores_test["MLP_Numpy_Base"], tuned_taus["MLP_Numpy_Base"]),
        ("Logistic_GD_FE", model_scores_test["Logistic_GD_FE"], tuned_taus["Logistic_GD_FE"]),
        ("Logistic_GD_Base", model_scores_test["Logistic_GD_Base"], tuned_taus["Logistic_GD_Base"]),
        ("Pocket_Perceptron", model_scores_test["Pocket_Perceptron"], tuned_taus["Pocket_Perceptron"]),
        ("PCA_SPE_Anomaly", model_scores_test["PCA_SPE_Anomaly"], tuned_taus["PCA_SPE_Anomaly"]),
    ]
    ci_rows = []
    ci_mlp = None
    for m_nm, sc_m, tau_m in ci_models:
        ci_res = bootstrap_ci(fe_data.y_test, sc_m, threshold=tau_m, n_boot=1000, seed=SEED)
        if m_nm == "MLP_Numpy_FE":
            ci_mlp = ci_res
        ci_rows.append({"Model": m_nm, **ci_res})
    df_ci = pd.DataFrame(ci_rows)
    df_ci.to_csv(f"{tab_dir}/b8_bootstrap_ci.csv", index=False)

    # Kiểm định ý nghĩa thống kê Paired Bootstrap & McNemar (+0,25đ)
    sig_tests = [
        paired_bootstrap_and_mcnemar(
            fe_data.y_test,
            probs_test_mlp,
            model_scores_test["Logistic_GD_FE"],
            tuned_taus["MLP_Numpy_FE"],
            tuned_taus["Logistic_GD_FE"],
            "MLP_Numpy_FE",
            "Logistic_GD_FE",
            n_boot=1000,
            seed=SEED,
        ),
        paired_bootstrap_and_mcnemar(
            fe_data.y_test,
            probs_test_mlp,
            model_scores_test["MLP_Numpy_Base"],
            tuned_taus["MLP_Numpy_FE"],
            tuned_taus["MLP_Numpy_Base"],
            "MLP_Numpy_FE",
            "MLP_Numpy_Base",
            n_boot=1000,
            seed=SEED + 1,
        ),
        paired_bootstrap_and_mcnemar(
            fe_data.y_test,
            model_scores_test["Logistic_GD_FE"],
            model_scores_test["Pocket_Perceptron"],
            tuned_taus["Logistic_GD_FE"],
            tuned_taus["Pocket_Perceptron"],
            "Logistic_GD_FE",
            "Pocket_Perceptron",
            n_boot=1000,
            seed=SEED + 2,
        ),
    ]
    df_sig = pd.DataFrame(sig_tests)
    df_sig.to_csv(f"{tab_dir}/b9_statistical_tests.csv", index=False)

    df_errors = extract_error_samples(
        df_test_fe, fe_data.y_test, probs_test_mlp, threshold=tau_f1_mlp, calibrated_probs=p_under_test_cal
    )
    df_errors.to_csv(f"{tab_dir}/b8_error_analysis_10_samples.csv", index=False)

    psi_cols = [
        "V14", "V4", "V12", "V11", "Mahal_V_dist",
        "V10", "V16", "V17", "V3", "log_Amount", "tx_density_60s", "Time",
    ]
    psi_rows = []
    for col_name in psi_cols:
        if col_name in fe_data.feature_names:
            c_idx = fe_data.feature_names.index(col_name)
            psi_val = compute_psi(fe_data.X_train[:, c_idx], fe_data.X_test[:, c_idx])
            psi_rows.append({"Feature": col_name, "PSI_Train_vs_Test": psi_val, "Drift_Status": psi_status(psi_val)})
    psi_score = compute_psi(mlp_main.predict_proba(fe_data.X_train), probs_test_mlp)
    psi_cal = compute_psi(
        calibrate_undersampling_probs(mlp_under.predict_proba(fe_data.X_train), beta_sub),
        p_under_test_cal,
    )
    psi_rows.append({"Feature": "MLP_Pred_Score", "PSI_Train_vs_Test": psi_score, "Drift_Status": psi_status(psi_score)})
    psi_rows.append({"Feature": "MLP_Calibrated_Score", "PSI_Train_vs_Test": psi_cal, "Drift_Status": psi_status(psi_cal)})
    df_psi = pd.DataFrame(psi_rows)
    df_psi.to_csv(f"{tab_dir}/b8_psi_drift.csv", index=False)

    plot_fig12_b8_robustness(df_ci, df_psi, df_errors, f"{fig_dir}/fig12_b8_robustness_drift_errors.png")

    # ==================================================================
    # LƯU ARTIFACTS CHO DASHBOARD TƯƠNG TÁC (app.py) & SUMMARY JSON
    # ==================================================================
    rng_demo = np.random.default_rng(SEED)
    leg_test_idx = np.where(fe_data.y_test == 0)[0]
    frd_test_idx = np.where(fe_data.y_test == 1)[0]
    err_indices = df_errors["Test_Index"].tolist()
    pick_leg = rng_demo.choice(leg_test_idx, size=min(15, len(leg_test_idx)), replace=False).tolist()
    pick_frd = rng_demo.choice(frd_test_idx, size=min(15, len(frd_test_idx)), replace=False).tolist()
    curated_idx = list(dict.fromkeys(err_indices + pick_frd + pick_leg))

    curated_df = df_test_raw.iloc[curated_idx].copy()
    curated_df["Test_Index"] = curated_idx
    curated_df["Tag"] = [
        "Hard_Error_FP" if (i in err_indices and fe_data.y_test[i] == 0)
        else "Hard_Error_FN" if (i in err_indices and fe_data.y_test[i] == 1)
        else "Fraud_Sample" if fe_data.y_test[i] == 1
        else "Legit_Sample"
        for i in curated_idx
    ]
    curated_df["tx_density_60s_orig"] = df_test_fe.iloc[curated_idx]["tx_density_60s"].to_numpy()

    artifacts = {
        "fe": fe,
        "scaler": fe_data.scaler,
        "feature_names": fe_data.feature_names,
        "log_main": log_main,
        "pocket_main": pocket_main,
        "mlp_main": mlp_main,
        "mlp_under": mlp_under,
        "beta_sub": beta_sub,
        "pca_anom": pca_anom,
        "val_eval": {
            "y": fe_data.y_val,
            "amount": fe_data.amount_val,
            "probs_mlp": probs_val_mlp,
            "probs_cal": p_under_val_cal,
        },
        "test_eval": {
            "y": fe_data.y_test,
            "amount": fe_data.amount_test,
            "probs_mlp": probs_test_mlp,
            "probs_cal": p_under_test_cal,
        },
        "curated_samples": curated_df.reset_index(drop=True),
        "raw_feature_medians": df_train_raw.drop(columns=["Class"]).median().to_dict(),
    }
    joblib.dump(artifacts, "results/artifacts.joblib", compress=3)

    elapsed = time.perf_counter() - t_start
    summary = {
        "seed": SEED,
        "data_source": data_source,
        "dataset_sha256": dataset_sha256,
        "split_stats": split_stats,
        "v1_v28_ops": v_ortho,
        "v1_v28_max_offdiag_corr": v_ortho["max_abs_offdiag_corr"],
        "grad_check_logistic": grad_err_lr,
        "grad_check_logistic_detail": grad_detail_lr,
        "hessian_kappa_raw": hess_raw["condition_number_kappa"],
        "hessian_kappa_zscore": hess_z["condition_number_kappa"],
        "logreg_sklearn_val_ap_diff": logreg_sklearn_val_ap_diff,
        "grad_check_mlp": grad_err_mlp,
        "grad_check_mlp_detail": grad_detail_mlp,
        "vanishing_gradient_norms": vanish_res,
        "pca_sklearn_max_var_diff": var_diff,
        "pca_sklearn_max_eigval_diff": eigval_diff,
        "pca_anomaly_best_k_val": best_k_anom,
        "pca_supervised_best_k_val": best_k_sup,
        "feature_selection_best_family": fs_result["best_family"],
        "feature_selection_n_kept": len(sel_idx_b6),
        "lp_separable": lp_check["is_linearly_separable"],
        "eta_invariance_match": eta_inv["prediction_agreement"],
        "eta_norm_ratio": eta_inv["norm_ratio"],
        "pocket_5seed_val_ap_mean": float(np.mean(val_aps_pocket_z)),
        "pocket_5seed_val_ap_std": float(np.std(val_aps_pocket_z)),
        "pocket_raw_5seed_val_ap_mean": float(np.mean(val_aps_pocket_raw)),
        "val_aps_2d_boundaries": val_aps_2d,
        "hand_calc_max_code_diff": max_hand_code_diff,
        "bootstrap_ci_mlp": ci_mlp,
        "statistical_tests": sig_tests,
        "psi_mlp_score": psi_score,
        "psi_mlp_cal_score": psi_cal,
        "beta_undersampling": beta_sub,
        "runtime_sec": round(elapsed, 2),
    }
    with open("results/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    generate_detailed_report(summary, tab_dir, "results/BAO_CAO_CHI_TIET.md")
    print(f"\n=== HOÀN THÀNH PIPELINE TRONG {elapsed:.2f}s | Toàn bộ kết quả đã lưu tại results/ ===")


if __name__ == "__main__":
    main()
