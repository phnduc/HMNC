"""
src/evaluate.py
Khối B8 (R1–R4) & Khối B9 (Đánh giá tổng hợp, Kiểm định ý nghĩa thống kê & Phân tích lỗi):
- R1: AP (PR-AUC), ROC-AUC, Precision@k% / Recall@k% (k in {0,1%; 0,5%; 1,0%}), F1.
- R2: Tối ưu ngưỡng nhạy chi phí Cost(tau) = sum_{i in FN} Amount_i + c * N_flagged trên Validation,
      phân tích độ nhạy c in {2, 5, 10}.
- R3: Xử lý mất cân bằng (Weighted BCE, Undersampling, Oversampling, SMOTE NumPy) và
      Hiệu chỉnh xác suất Bayes của Dal Pozzolo et al. [4]: p = (beta * p_s) / (beta * p_s - p_s + 1),
      đánh giá Brier score, ECE, Log-Loss và Reliability Diagram.
- B9.1 & Bonus 6.5: Bootstrap 95% CI (1.000 lần lấy mẫu lại), Kiểm định Paired Bootstrap (Delta AP)
      và Kiểm định McNemar giữa các mô hình chủ lực.
- B9.2: Phân tích >= 10 mẫu lỗi điển hình trên Test có gom nhóm nguyên nhân + chỉ số trôi phân phối PSI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)


def precision_recall_at_k(y_true: np.ndarray, scores: np.ndarray, k_pct: float) -> tuple[float, float]:
    """Tính Precision và Recall tại top k% giao dịch có điểm nghi ngờ cao nhất."""
    n = len(y_true)
    k = max(int(np.ceil(n * (k_pct / 100.0))), 1)
    top_idx = np.argsort(scores, kind="mergesort")[::-1][:k]
    tp = int(np.sum(y_true[top_idx] == 1))
    total_pos = max(int(np.sum(y_true == 1)), 1)
    return float(tp / k), float(tp / total_pos)


def evaluate_ranking_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    """Tổng hợp đầy đủ bộ chỉ số R1 cho dữ liệu mất cân bằng cực đoan."""
    ap = float(average_precision_score(y_true, scores))
    roc = float(roc_auc_score(y_true, scores))
    p_01, r_01 = precision_recall_at_k(y_true, scores, 0.1)
    p_05, r_05 = precision_recall_at_k(y_true, scores, 0.5)
    p_10, r_10 = precision_recall_at_k(y_true, scores, 1.0)

    preds = (scores >= threshold).astype(np.int64)
    f1 = float(f1_score(y_true, preds, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "AP_PR_AUC": ap,
        "ROC_AUC": roc,
        "P@0.1%": p_01,
        "R@0.1%": r_01,
        "P@0.5%": p_05,
        "R@0.5%": r_05,
        "P@1.0%": p_10,
        "R@1.0%": r_10,
        "F1": f1,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def compute_fraud_cost(
    y_true: np.ndarray, probs: np.ndarray, amounts: np.ndarray, tau: float, c_inspect: float
) -> dict:
    """
    R2: Cost(tau) = sum_{i in FN} Amount_i + c * N_flagged
    """
    flagged = probs >= tau
    fn_mask = (y_true == 1) & (~flagged)
    missed_loss = float(np.sum(amounts[fn_mask]))
    n_flagged = int(np.sum(flagged))
    inspect_cost = float(c_inspect * n_flagged)
    total_cost = missed_loss + inspect_cost
    return {
        "tau": float(tau),
        "total_cost": total_cost,
        "missed_fraud_loss": missed_loss,
        "inspection_cost": inspect_cost,
        "n_flagged": n_flagged,
        "n_fn": int(np.sum(fn_mask)),
        "n_tp": int(np.sum((y_true == 1) & flagged)),
    }


def tune_cost_threshold(
    y_val: np.ndarray, probs_val: np.ndarray, amounts_val: np.ndarray, c_inspect: float
) -> tuple[float, pd.DataFrame]:
    """Quét lưới mịn ngưỡng tau trên tập Validation để tối thiểu hóa Cost(tau)."""
    taus = np.unique(
        np.round(
            np.concatenate(
                [np.linspace(0.005, 0.95, 120), np.linspace(0.952, 0.999, 48)]
            ),
            4,
        )
    )
    rows = [compute_fraud_cost(y_val, probs_val, amounts_val, float(t), c_inspect) for t in taus]
    df_sweep = pd.DataFrame(rows)
    best_idx = int(df_sweep["total_cost"].idxmin())
    return float(df_sweep.loc[best_idx, "tau"]), df_sweep


def tune_max_f1_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Tìm ngưỡng tau tối đa hóa F1-score trên tập Validation."""
    prec, rec, thresh = precision_recall_curve(y_val, probs_val)
    if len(thresh) == 0:
        return 0.5
    f1s = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thresh[int(np.argmax(f1s))])


def calibrate_undersampling_probs(p_s: np.ndarray, beta: float) -> np.ndarray:
    """
    R3 – Hiệu chỉnh xác suất hậu nghiệm Bayes theo Dal Pozzolo et al. (2015) [4]:
        p = (beta * p_s) / (beta * p_s - p_s + 1)
    với beta = N_neg_sub / N_neg_orig là tỉ lệ giữ lại lớp đa số khi undersampling.
    """
    p_clip = np.clip(p_s, 1e-12, 1.0 - 1e-12)
    num = beta * p_clip
    den = beta * p_clip - p_clip + 1.0
    return np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0)


def make_smote_train(
    X: np.ndarray,
    y: np.ndarray,
    n_synthetic: int = 8000,
    n_neg_keep: int = 35000,
    k_neighbors: int = 5,
    seed: int = 2027,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tự cài đặt SMOTE (Chawla et al., 2002) bằng NumPy thuần chỉ trên tập Train:
    Nội suy tuyến tính giữa mỗi mẫu dương và một trong k láng giềng dương gần nhất:
        x_syn = x_i + u * (x_nn - x_i),  u ~ Uniform(0, 1).
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    X_pos = X[pos_idx]
    n_pos = len(X_pos)
    k = min(k_neighbors, max(n_pos - 1, 1))

    # Ma trận khoảng cách Euclid bình phương giữa các mẫu lớp dương (n_pos ~ 342 -> rất nhanh)
    sq_norms = np.sum(X_pos ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (X_pos @ X_pos.T), 0.0)
    np.fill_diagonal(dist_sq, np.inf)
    nn_indices = np.argsort(dist_sq, axis=1)[:, :k]

    base_choices = rng.integers(0, n_pos, size=n_synthetic)
    nn_slots = rng.integers(0, k, size=n_synthetic)
    neighbor_choices = nn_indices[base_choices, nn_slots]
    u = rng.random((n_synthetic, 1))
    X_syn = X_pos[base_choices] + u * (X_pos[neighbor_choices] - X_pos[base_choices])
    y_syn = np.ones(n_synthetic, dtype=np.int64)

    neg_sel = rng.choice(neg_idx, size=min(n_neg_keep, len(neg_idx)), replace=False)
    X_out = np.vstack([X[neg_sel], X_pos, X_syn])
    y_out = np.concatenate([np.zeros(len(neg_sel), dtype=np.int64), np.ones(n_pos, dtype=np.int64), y_syn])
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def reliability_bins(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, float]:
    """Tính điểm cho biểu đồ độ tin cậy (Reliability Diagram) và Brier score."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred = []
    frac_pos = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            mean_pred.append(float(np.mean(probs[mask])))
            frac_pos.append(float(np.mean(y_true[mask])))
    brier = float(brier_score_loss(y_true, probs))
    return np.array(mean_pred), np.array(frac_pos), brier


def compute_calibration_metrics(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> dict:
    """Tính Brier Score, ECE (Expected Calibration Error), Log-Loss và bảng bin chi tiết."""
    p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
    brier = float(brier_score_loss(y_true, p_clip))
    ll = float(log_loss(y_true, p_clip, labels=[0, 1]))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    bin_rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p_clip >= lo) & (p_clip <= hi if i == n_bins - 1 else p_clip < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p_clip[mask]))
            fp = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(mp - fp)
            bin_rows.append(
                {"bin_lo": lo, "bin_hi": hi, "count": cnt, "mean_pred": mp, "frac_pos": fp}
            )
    return {
        "brier": brier,
        "ece": float(ece),
        "log_loss": ll,
        "mean_pred_prob": float(np.mean(p_clip)),
        "true_pos_rate": float(np.mean(y_true)),
        "bins_df": pd.DataFrame(bin_rows),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 1000,
    seed: int = 2027,
) -> dict:
    """
    B9.1: Ước lượng khoảng tin cậy 95% bằng Bootstrap (1.000 lần lấy mẫu có hoàn lại)
    cho AP (PR-AUC), ROC-AUC và F1-score trên tập Test.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    preds_bin = (scores >= threshold).astype(np.int64)
    aps, rocs, f1s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.sum(yt == 1) == 0 or np.sum(yt == 0) == 0:
            continue
        sc = scores[idx]
        pb = preds_bin[idx]
        aps.append(average_precision_score(yt, sc))
        rocs.append(roc_auc_score(yt, sc))
        f1s.append(f1_score(yt, pb, zero_division=0))

    ap_arr = np.array(aps)
    roc_arr = np.array(rocs)
    f1_arr = np.array(f1s)
    return {
        "AP_mean": float(np.mean(ap_arr)),
        "AP_std": float(np.std(ap_arr)),
        "AP_ci_low": float(np.percentile(ap_arr, 2.5)),
        "AP_ci_high": float(np.percentile(ap_arr, 97.5)),
        "ROC_mean": float(np.mean(roc_arr)),
        "ROC_std": float(np.std(roc_arr)),
        "ROC_ci_low": float(np.percentile(roc_arr, 2.5)),
        "ROC_ci_high": float(np.percentile(roc_arr, 97.5)),
        "F1_mean": float(np.mean(f1_arr)),
        "F1_ci_low": float(np.percentile(f1_arr, 2.5)),
        "F1_ci_high": float(np.percentile(f1_arr, 97.5)),
    }


def paired_bootstrap_and_mcnemar(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    tau_a: float,
    tau_b: float,
    name_a: str,
    name_b: str,
    n_boot: int = 1000,
    seed: int = 2027,
) -> dict:
    """
    Mục 6.5 (Điểm thưởng +0,25đ): Kiểm định ý nghĩa thống kê sự chênh lệch giữa hai mô hình A và B:
      1. Paired Bootstrap (1.000 lần lấy cùng chỉ số mẫu): khoảng tin cậy 95% của Delta_AP = AP(A) - AP(B)
         và p-value hai phía.
      2. Kiểm định McNemar chính xác (Exact Binomial & Chi-square hiệu chỉnh liên tục) trên cặp dự đoán nhị phân.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs_ap = []
    diffs_roc = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.sum(yt == 1) == 0 or np.sum(yt == 0) == 0:
            continue
        diffs_ap.append(average_precision_score(yt, scores_a[idx]) - average_precision_score(yt, scores_b[idx]))
        diffs_roc.append(roc_auc_score(yt, scores_a[idx]) - roc_auc_score(yt, scores_b[idx]))

    d_ap = np.array(diffs_ap)
    d_roc = np.array(diffs_roc)
    p_one_side = min(float(np.mean(d_ap <= 0.0)), float(np.mean(d_ap >= 0.0)))
    p_boot_two_sided = min(1.0, 2.0 * p_one_side)

    # McNemar test trên cặp bất đồng (discordant pairs)
    correct_a = ((scores_a >= tau_a).astype(np.int64) == y_true)
    correct_b = ((scores_b >= tau_b).astype(np.int64) == y_true)
    n_a_only = int(np.sum(correct_a & (~correct_b)))  # b: A đúng, B sai
    n_b_only = int(np.sum((~correct_a) & correct_b))  # c: A sai, B đúng
    discordant = n_a_only + n_b_only
    if discordant > 0:
        chi2_cc = float(((abs(n_a_only - n_b_only) - 1.0) ** 2) / discordant)
        p_mcnemar = float(binomtest(n_a_only, n=discordant, p=0.5).pvalue)
    else:
        chi2_cc = 0.0
        p_mcnemar = 1.0

    return {
        "Model_A": name_a,
        "Model_B": name_b,
        "Delta_AP_Mean": round(float(np.mean(d_ap)), 5),
        "Delta_AP_CI95_Low": round(float(np.percentile(d_ap, 2.5)), 5),
        "Delta_AP_CI95_High": round(float(np.percentile(d_ap, 97.5)), 5),
        "Paired_Bootstrap_p": round(p_boot_two_sided, 4),
        "Delta_ROC_Mean": round(float(np.mean(d_roc)), 5),
        "McNemar_A_Right_B_Wrong": n_a_only,
        "McNemar_A_Wrong_B_Right": n_b_only,
        "McNemar_Chi2_CC": round(chi2_cc, 4),
        "McNemar_Exact_p": round(p_mcnemar, 4),
    }


def extract_error_samples(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
    n_fp: int = 5,
    n_fn: int = 5,
    calibrated_probs: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    B9.2: Trích xuất >= 10 mẫu phân loại sai điển hình trên tập Test (5 FP + 5 FN)
    kèm GOM NHÓM NGUYÊN NHÂN (Error_Group) phục vụ chẩn đoán sâu.
    """
    preds = (probs >= threshold).astype(np.int64)
    fp_idx = np.where((y_true == 0) & (preds == 1))[0]
    fn_idx = np.where((y_true == 1) & (preds == 0))[0]

    n_total_target = n_fp + n_fn
    take_fp = min(n_fp, len(fp_idx))
    take_fn = min(n_fn, len(fn_idx))
    # Bù đủ ít nhất n_total_target (10) mẫu lỗi khi một loại lỗi quá ít (ví dụ mô hình rất chính xác, FP < 5)
    rem = n_total_target - (take_fp + take_fn)
    if rem > 0 and len(fn_idx) > take_fn:
        add_fn = min(rem, len(fn_idx) - take_fn)
        take_fn += add_fn
        rem -= add_fn
    if rem > 0 and len(fp_idx) > take_fp:
        add_fp = min(rem, len(fp_idx) - take_fp)
        take_fp += add_fp

    fp_top = fp_idx[np.argsort(probs[fp_idx])[::-1][:take_fp]] if take_fp > 0 else np.array([], dtype=int)
    fn_top = fn_idx[np.argsort(probs[fn_idx])[:take_fn]] if take_fn > 0 else np.array([], dtype=int)

    rows = []
    for err_type, indices in [("FP", fp_top), ("FN", fn_top)]:
        for idx in indices:
            row_df = df_test.iloc[int(idx)]
            t_sec = float(row_df["Time"])
            hour = (t_sec / 3600.0) % 24.0
            amt = float(row_df["Amount"])
            v14 = float(row_df["V14"]) if "V14" in df_test.columns else 0.0
            v4 = float(row_df["V4"]) if "V4" in df_test.columns else 0.0
            v12 = float(row_df["V12"]) if "V12" in df_test.columns else 0.0
            v11 = float(row_df["V11"]) if "V11" in df_test.columns else 0.0
            mahal = float(row_df["Mahal_V_dist"]) if "Mahal_V_dist" in df_test.columns else 0.0
            dens = float(row_df["tx_density_60s"]) if "tx_density_60s" in df_test.columns else 0.0
            cal_p = float(calibrated_probs[idx]) if calibrated_probs is not None else float(probs[idx])

            if err_type == "FP":
                if amt <= 5.0 and (abs(v14) > 2.5 or mahal > 8.0):
                    group = "G1: FP – Giao dịch hợp lệ vi mô giống mẫu thử thẻ (Card-Testing Mimic)"
                    diag = f"Báo nhầm (FP): Amount nhỏ ({amt:.2f}€) kèm V14={v14:.2f}/Mahal={mahal:.1f} cao giống hành vi ping thẻ"
                elif abs(v14) > 3.5 or abs(v12) > 3.5 or mahal > 12.0:
                    group = "G2: FP – Ngoại lai hợp lệ cực đoan trong không gian PCA (Extreme Legit Outlier)"
                    diag = f"Báo nhầm (FP): Vector PCA lệch mạnh khỏi tâm hợp lệ (Mahal={mahal:.1f}, V14={v14:.2f})"
                else:
                    group = "G2: FP – Giao dịch hợp lệ sát biên quyết định phi tuyến"
                    diag = f"Báo nhầm (FP): Tổ hợp V4={v4:.2f}, V11={v11:.2f} nằm sát ranh giới lớp gian lận"
            else:
                if abs(v14) < 2.2 and abs(v12) < 2.2 and mahal < 7.5:
                    group = "G3: FN – Gian lận ngụy trang nằm sâu trong vùng phân phối hợp lệ (Camouflaged Fraud)"
                    diag = f"Bỏ sót (FN): V14={v14:.2f}, V12={v12:.2f}, Mahal={mahal:.1f} hoàn toàn giống giao dịch thường"
                else:
                    group = "G4: FN – Gian lận mẫu hiếm / trôi phân phối ngày thứ 2 (Concept/Covariate Shift)"
                    diag = f"Bỏ sót (FN): Kiểu gian lận mới cuối ngày 2 (Amount={amt:.2f}€, giờ={hour:.1f}h) lệch mẫu Train"

            rows.append(
                {
                    "Error_Type": err_type,
                    "Error_Group": group,
                    "Test_Index": int(idx),
                    "Time": round(t_sec, 1),
                    "Hour_of_Day": round(hour, 2),
                    "Amount": round(amt, 2),
                    "True_Class": int(y_true[idx]),
                    "Pred_Prob": float(probs[idx]),
                    "Calibrated_Prob": cal_p,
                    "V14": round(v14, 4),
                    "V4": round(v4, 4),
                    "V12": round(v12, 4),
                    "V11": round(v11, 4),
                    "Mahal_V_dist": round(mahal, 3),
                    "tx_density_60s": int(dens),
                    "Diagnosis": diag,
                }
            )
    return pd.DataFrame(rows)


def psi_status(psi_val: float) -> str:
    """Phân loại mức độ trôi phân phối theo ngưỡng PSI chuẩn quản trị rủi ro ngân hàng."""
    if psi_val < 0.10:
        return "Ổn định (<0.10)"
    if psi_val < 0.25:
        return "Biến động nhẹ (0.10–0.25)"
    return "Trôi rõ rệt (>=0.25)"


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    Chỉ số ổn định quần thể (Population Stability Index – PSI) giữa Train và Test:
        PSI = sum_b (p_test,b - p_train,b) * ln(p_test,b / p_train,b)
    """
    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
    edges = np.percentile(expected, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.maximum(exp_counts / max(len(expected), 1), 1e-6)
    act_pct = np.maximum(act_counts / max(len(actual), 1), 1e-6)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
