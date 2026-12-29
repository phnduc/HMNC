"""
src/features.py
Khối B6 (Chương 3 của báo cáo) & R4:
- B6.1: Phân tích tương quan, kiểm tra dư thừa (|r_ij| cao), Fisher Discriminant Ratio.
- B6.2: Kỹ thuật tạo 6 đặc trưng miền không rò rỉ (log_Amount, Hour_sin, Hour_cos, is_night,
        tx_density_60s chỉ nhìn quá khứ, Mahal_V_dist khớp trên Train hợp lệ).
- B6.3: Kiểm chứng tính chất PCA của V1..V28; tự cài đặt PCANumpy bằng phân rã trị riêng,
        đối chiếu trị riêng & EVR với sklearn (< 1e-6), sai số tái tạo MSE theo k, hệ số tải PC1/PC2.
- B6.4: Tự cài đặt Fisher LDA (S_W, S_B, bài toán trị riêng tổng quát, C - 1 = 1 chiều)
        và Chọn đặc trưng thuộc cả 3 họ phương pháp (Filter, Wrapper SFS trên Validation, Embedded L1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_fisher_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Tỉ số phân biệt Fisher (Fisher Discriminant Ratio) cho từng đặc trưng (Chương 4, [2]):
        F_j = (mu_{1,j} - mu_{0,j})^2 / (sigma_{1,j}^2 + sigma_{0,j}^2)
    Chỉ tính trên tập Train.
    """
    X1 = X[y == 1]
    X0 = X[y == 0]
    mu1 = np.mean(X1, axis=0)
    mu0 = np.mean(X0, axis=0)
    var1 = np.var(X1, axis=0)
    var0 = np.var(X0, axis=0)
    denom = np.where(var1 + var0 < 1e-12, 1e-12, var1 + var0)
    return ((mu1 - mu0) ** 2) / denom


def compute_high_correlation_pairs(
    X_train: np.ndarray, feature_names: list[str], threshold: float = 0.35
) -> pd.DataFrame:
    """Tìm các cặp đặc trưng có tương quan tuyến tính |r_ij| >= threshold trên tập Train."""
    corr = np.corrcoef(X_train, rowvar=False)
    d = len(feature_names)
    rows = []
    for i in range(d):
        for j in range(i + 1, d):
            r = float(corr[i, j])
            if abs(r) >= threshold:
                rows.append(
                    {
                        "Feature_A": feature_names[i],
                        "Feature_B": feature_names[j],
                        "Pearson_r": round(r, 4),
                        "Abs_r": round(abs(r), 4),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["Feature_A", "Feature_B", "Pearson_r", "Abs_r"])
    return pd.DataFrame(rows).sort_values("Abs_r", ascending=False).reset_index(drop=True)


def compute_tx_density(times: np.ndarray, window_sec: float = 60.0) -> np.ndarray:
    """
    Đếm số giao dịch trong cửa sổ nhân quả [t - window_sec, t] (chỉ dùng quá khứ -> 0 rò rỉ tương lai).
    Sử dụng np.searchsorted trên mảng Time đã sắp xếp không giảm.
    """
    left_idx = np.searchsorted(times, times - window_sec, side="left")
    right_idx = np.arange(len(times))
    return (right_idx - left_idx + 1).astype(np.float64)


class DomainFeatureEngineer:
    """
    Tạo 6 đặc trưng miền không rò rỉ cho Đề 1 (>= 5 đặc trưng theo yêu cầu B6.2):
    1. log_Amount = log(1 + Amount)
    2. Hour_sin = sin(2*pi * hour / 24)
    3. Hour_cos = cos(2*pi * hour / 24)
    4. is_night = I(0 <= hour < 6)
    5. tx_density_60s = số giao dịch trong cửa sổ quá khứ [t - 60s, t]
    6. Mahal_V_dist = sqrt((v - mu_legit)^T Sigma_legit^{-1} (v - mu_legit)), fit chỉ trên Train hợp lệ.
    """

    DOMAIN_FEATURE_NAMES = [
        "log_Amount",
        "Hour_sin",
        "Hour_cos",
        "is_night",
        "tx_density_60s",
        "Mahal_V_dist",
    ]

    def __init__(self) -> None:
        self.v_cols = [f"V{i}" for i in range(1, 29)]
        self.mu_legit_: np.ndarray | None = None
        self.inv_cov_legit_: np.ndarray | None = None

    def fit(self, df_train: pd.DataFrame) -> "DomainFeatureEngineer":
        V_legit = df_train.loc[df_train["Class"] == 0, self.v_cols].to_numpy(dtype=np.float64)
        self.mu_legit_ = np.mean(V_legit, axis=0)
        cov = np.cov(V_legit, rowvar=False) + 1e-6 * np.eye(len(self.v_cols))
        self.inv_cov_legit_ = np.linalg.inv(cov)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mu_legit_ is None or self.inv_cov_legit_ is None:
            raise RuntimeError("DomainFeatureEngineer chưa được fit trên tập Train.")
        out = df.copy()
        times = out["Time"].to_numpy(dtype=np.float64)
        hour = (times / 3600.0) % 24.0
        out["log_Amount"] = np.log1p(np.maximum(out["Amount"].to_numpy(dtype=np.float64), 0.0))
        out["Hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        out["Hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        out["is_night"] = ((hour >= 0.0) & (hour < 6.0)).astype(np.float64)
        out["tx_density_60s"] = compute_tx_density(times, 60.0)

        V = out[self.v_cols].to_numpy(dtype=np.float64)
        diff = V - self.mu_legit_
        mahal_sq = np.einsum("ij,jk,ik->i", diff, self.inv_cov_legit_, diff)
        out["Mahal_V_dist"] = np.sqrt(np.maximum(mahal_sq, 0.0))
        return out

    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df_train).transform(df_train)


def summarize_domain_features(
    df_train_fe: pd.DataFrame, fisher_scores: np.ndarray, feature_names: list[str]
) -> pd.DataFrame:
    """Bảng thống kê chi tiết các đặc trưng miền & top V-features giữa Hợp lệ vs Gian lận."""
    score_map = dict(zip(feature_names, fisher_scores))
    check_cols = DomainFeatureEngineer.DOMAIN_FEATURE_NAMES + [
        "V14", "V4", "V12", "V11", "V10", "V17", "V16", "V3", "Amount"
    ]
    rows = []
    leg = df_train_fe[df_train_fe["Class"] == 0]
    frd = df_train_fe[df_train_fe["Class"] == 1]
    for col in check_cols:
        if col not in df_train_fe.columns:
            continue
        x0 = leg[col].to_numpy(dtype=np.float64)
        x1 = frd[col].to_numpy(dtype=np.float64)
        pooled_std = np.sqrt(0.5 * (np.var(x0) + np.var(x1)) + 1e-12)
        cohen_d = float((np.mean(x1) - np.mean(x0)) / pooled_std)
        rows.append(
            {
                "Feature": col,
                "Type": "Domain_Engineered" if col in DomainFeatureEngineer.DOMAIN_FEATURE_NAMES else "Original",
                "Legit_Mean": round(float(np.mean(x0)), 4),
                "Legit_Std": round(float(np.std(x0)), 4),
                "Fraud_Mean": round(float(np.mean(x1)), 4),
                "Fraud_Std": round(float(np.std(x1)), 4),
                "Cohen_d": round(cohen_d, 4),
                "Fisher_Score": round(float(score_map.get(col, 0.0)), 6),
            }
        )
    return pd.DataFrame(rows).sort_values("Fisher_Score", ascending=False).reset_index(drop=True)


def build_pca_comparison_table(
    pca_np: "PCANumpy", pca_sk_ev: np.ndarray, pca_sk_evr: np.ndarray
) -> pd.DataFrame:
    """Đối chiếu trị riêng và tỉ lệ phương sai giải thích giữa PCANumpy và SklearnPCA."""
    k = len(pca_np.explained_variance_ratio_)
    cum_np = np.cumsum(pca_np.explained_variance_ratio_)
    rows = []
    for i in range(k):
        ev_np = float(pca_np.explained_variance_[i])
        ev_sk = float(pca_sk_ev[i])
        evr_np = float(pca_np.explained_variance_ratio_[i])
        evr_sk = float(pca_sk_evr[i])
        rows.append(
            {
                "Component": f"PC{i+1}",
                "Eigenvalue": round(ev_np, 6),
                "Sklearn_Eigenvalue": round(ev_sk, 6),
                "Eigenvalue_Abs_Diff": abs(ev_np - ev_sk),
                "NumPy_EVR": round(evr_np, 6),
                "Sklearn_EVR": round(evr_sk, 6),
                "Abs_Diff": abs(evr_np - evr_sk),
                "Cumulative_EVR": round(float(cum_np[i]), 6),
            }
        )
    return pd.DataFrame(rows)


class PCANumpy:
    """
    Tự cài đặt PCA bằng phân rã trị riêng ma trận hiệp phương sai mẫu (1/(N-1) X_c^T X_c).
    Quy ước dấu vector riêng: thành phần có trị tuyệt đối lớn nhất mang dấu dương (nhất quán B7.3).
    """

    def __init__(self, n_components: int | None = None, variance_ratio: float | None = None) -> None:
        self.n_components = n_components
        self.variance_ratio = variance_ratio
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None  # shape (k, d)
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.all_eigenvalues_: np.ndarray | None = None
        self.all_evr_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "PCANumpy":
        self.mean_ = np.mean(X, axis=0)
        Xc = X - self.mean_
        cov = np.cov(Xc, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx], 1e-12)
        eigvecs = eigvecs[:, idx]

        # Quy ước dấu xác định: phần tử có |v_j| lớn nhất luôn dương
        for c in range(eigvecs.shape[1]):
            max_idx = int(np.argmax(np.abs(eigvecs[:, c])))
            if eigvecs[max_idx, c] < 0:
                eigvecs[:, c] = -eigvecs[:, c]

        total_var = float(np.sum(eigvals))
        ratios = eigvals / total_var
        self.all_eigenvalues_ = eigvals
        self.all_evr_ = ratios

        if self.n_components is not None:
            k = min(self.n_components, X.shape[1])
        elif self.variance_ratio is not None:
            cum = np.cumsum(ratios)
            k = int(np.searchsorted(cum, self.variance_ratio) + 1)
            k = min(k, X.shape[1])
        else:
            k = X.shape[1]

        self.components_ = eigvecs[:, :k].T
        self.explained_variance_ = eigvals[:k]
        self.explained_variance_ratio_ = ratios[:k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xc = X - self.mean_
        return Xc @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.components_ + self.mean_

    def reconstruction_mse(self, X: np.ndarray) -> float:
        """Sai số tái tạo trung bình bình phương (MSE) trên một tập dữ liệu."""
        X_hat = self.inverse_transform(self.transform(X))
        return float(np.mean((X - X_hat) ** 2))

    def anomaly_scores(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Trả về (Hotelling T^2, SPE / Q-statistic) theo R4:
            T^2 = sum_{j=1}^k (z_j^2 / lambda_j)
            SPE = ||(X - mu) - Z P^T||_2^2
        """
        Xc = X - self.mean_
        Z = Xc @ self.components_.T
        X_hat_c = Z @ self.components_
        t2 = np.sum((Z ** 2) / self.explained_variance_, axis=1)
        spe = np.sum((Xc - X_hat_c) ** 2, axis=1)
        return t2, spe


def compute_pca_reconstruction_curve(
    X_train: np.ndarray, X_val: np.ndarray, k_values: list[int] | None = None
) -> pd.DataFrame:
    """B6.3: Tính sai số tái tạo MSE và phương sai tích lũy theo số thành phần chính k."""
    d = X_train.shape[1]
    if k_values is None:
        k_values = sorted(list({1, 2, 5, 10, 15, 20, 25, 28, 30, min(33, d), d}))
        k_values = [k for k in k_values if 1 <= k <= d]

    pca_full = PCANumpy(n_components=d).fit(X_train)
    Xc_tr = X_train - pca_full.mean_
    Xc_va = X_val - pca_full.mean_
    Z_tr_full = Xc_tr @ pca_full.components_.T
    Z_va_full = Xc_va @ pca_full.components_.T

    rows = []
    for k in k_values:
        P_k = pca_full.components_[:k]
        Xhat_tr = Z_tr_full[:, :k] @ P_k
        Xhat_va = Z_va_full[:, :k] @ P_k
        mse_tr = float(np.mean((Xc_tr - Xhat_tr) ** 2))
        mse_va = float(np.mean((Xc_va - Xhat_va) ** 2))
        cum_evr = float(np.sum(pca_full.explained_variance_ratio_[:k]))
        rows.append(
            {
                "k_Components": k,
                "Cumulative_EVR": round(cum_evr, 6),
                "Train_Recon_MSE": round(mse_tr, 6),
                "Val_Recon_MSE": round(mse_va, 6),
            }
        )
    return pd.DataFrame(rows)


def extract_pca_loadings_table(
    pca_model: PCANumpy, feature_names: list[str], top_n: int = 12
) -> pd.DataFrame:
    """B6.3: Trích xuất hệ số tải (loadings) của PC1 và PC2 để diễn giải ý nghĩa thành phần chính."""
    pc1 = pca_model.components_[0]
    pc2 = pca_model.components_[1]
    df_load = pd.DataFrame(
        {
            "Feature": feature_names,
            "PC1_Loading": np.round(pc1, 5),
            "PC2_Loading": np.round(pc2, 5),
            "Abs_PC1": np.round(np.abs(pc1), 5),
            "Abs_PC2": np.round(np.abs(pc2), 5),
            "Max_Abs_PC1_PC2": np.round(np.maximum(np.abs(pc1), np.abs(pc2)), 5),
        }
    ).sort_values("Max_Abs_PC1_PC2", ascending=False)
    return df_load.head(top_n).reset_index(drop=True)


class LDANumpy:
    """
    Tự cài đặt Fisher Linear Discriminant Analysis (2 lớp -> tối đa C - 1 = 1 chiều):
    Tính tường minh S_W = S_0 + S_1 và S_B = (N_0 N_1 / N) (mu_1 - mu_0)(mu_1 - mu_0)^T,
    giải nghiệm giải tích Fisher w = S_W^{-1}(mu_1 - mu_0) (tương đương vector riêng chính của S_W^{-1} S_B).
    """

    def __init__(self, reg: float = 1e-4) -> None:
        self.reg = reg
        self.w_: np.ndarray | None = None
        self.mean_proj_: float = 0.0
        self.S_W_: np.ndarray | None = None
        self.S_B_: np.ndarray | None = None
        self.fisher_ratio_proj_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LDANumpy":
        X0 = X[y == 0]
        X1 = X[y == 1]
        n0, n1 = len(X0), len(X1)
        mu0 = np.mean(X0, axis=0)
        mu1 = np.mean(X1, axis=0)
        diff = (mu1 - mu0).reshape(-1, 1)

        S0 = (X0 - mu0).T @ (X0 - mu0)
        S1 = (X1 - mu1).T @ (X1 - mu1)
        S_W = S0 + S1
        cond_sw = float(np.linalg.cond(S_W))
        if cond_sw > 1e10 or abs(float(np.linalg.det(S_W))) < 1e-12:
            S_W = S_W + self.reg * np.eye(X.shape[1])

        S_B = (float(n0 * n1) / max(n0 + n1, 1)) * (diff @ diff.T)
        self.S_W_ = S_W
        self.S_B_ = S_B

        w = np.linalg.solve(S_W, mu1 - mu0)
        norm = float(np.linalg.norm(w))
        self.w_ = w / (norm if norm > 1e-12 else 1.0)
        self.mean_proj_ = float(0.5 * ((mu0 + mu1) @ self.w_))
        num = float(self.w_.T @ S_B @ self.w_)
        den = float(self.w_.T @ S_W @ self.w_)
        self.fisher_ratio_proj_ = num / max(den, 1e-12)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X @ self.w_).reshape(-1, 1)


def check_v1_v28_orthogonality(df_train: pd.DataFrame, df_full: pd.DataFrame | None = None) -> dict:
    """
    B6.3: Kiểm chứng V1..V28 là kết quả của PCA:
    - Tương quan chéo ngoài đường chéo ~ 0
    - Trung bình xấp xỉ 0
    - Phương sai giảm dần từ V1 đến V28.
    """
    v_cols = [f"V{i}" for i in range(1, 29)]
    V_tr = df_train[v_cols].to_numpy(dtype=np.float64)
    corr_tr = np.corrcoef(V_tr, rowvar=False)
    off_diag_tr = corr_tr - np.eye(28)
    vars_tr = np.var(V_tr, axis=0)
    means_tr = np.mean(V_tr, axis=0)

    res = {
        "max_abs_offdiag_corr": float(np.max(np.abs(off_diag_tr))),
        "mean_abs_offdiag_corr": float(np.mean(np.abs(off_diag_tr))),
        "max_abs_mean_train": float(np.max(np.abs(means_tr))),
        "v1_var": float(vars_tr[0]),
        "v28_var": float(vars_tr[-1]),
        "monotonic_pairs_train": int(np.sum(np.diff(vars_tr) < 0)),
    }
    if df_full is not None:
        V_all = df_full[v_cols].to_numpy(dtype=np.float64)
        corr_all = np.corrcoef(V_all, rowvar=False)
        vars_all = np.var(V_all, axis=0)
        res["full_max_abs_offdiag_corr"] = float(np.max(np.abs(corr_all - np.eye(28))))
        res["full_max_abs_mean"] = float(np.max(np.abs(np.mean(V_all, axis=0))))
        res["full_monotonic_pairs"] = int(np.sum(np.diff(vars_all) < 0))
    return res


def _fit_l1_logistic_ista(
    X: np.ndarray,
    y: np.ndarray,
    l1_reg: float = 4e-3,
    lr: float = 0.08,
    epochs: int = 120,
    pos_weight: float = 10.0,
) -> np.ndarray:
    """
    Họ Embedded (Nhúng): Hồi quy Logistic phạt L1 (Lasso) giải bằng Proximal Gradient (ISTA)
    tự cài đặt bằng NumPy trên tập Train để chọn đặc trưng thưa:
        w^{(t+1)} = S_{lr * l1_reg}( w^{(t)} - lr * grad_w(w^{(t)}) )
    """
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    sw = np.where(y == 1, pos_weight, 1.0).astype(np.float64)
    thresh = lr * l1_reg

    for _ in range(epochs):
        z = np.clip(X @ w + b, -500.0, 500.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = sw * (p - y)
        gw = (X.T @ err) / n
        gb = float(np.mean(err))
        w_tent = w - lr * gw
        # Toán tử co ngưỡng mềm (Soft-thresholding)
        w = np.sign(w_tent) * np.maximum(np.abs(w_tent) - thresh, 0.0)
        b = b - lr * gb
    return w


def select_features_three_families(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    seed: int = 2027,
) -> dict:
    """
    B6.4: Thực hiện chọn đặc trưng từ đủ 3 họ phương pháp (Chương 4 Slide 40–55),
    chỉ khớp trên Train và đánh giá chọn tập con trên Validation (tuyệt đối không chạm Test):
      1. Filter (Lọc): Xếp hạng Fisher Ratio trên Train + khử cặp dư thừa |r_ij| > 0.75 (giữ k=18).
      2. Wrapper (Bao bọc – Sequential Forward Selection / SFS): Chọn tham lam từng bước
         tối đa hóa AP trên Validation từ tập ứng viên Fisher hàng đầu (tối đa 16 bước).
      3. Embedded (Nhúng – L1 Proximal Logistic / ISTA): Phạt chuẩn L1 trên Train, giữ |w_j| > 1e-3.
    """
    from sklearn.metrics import average_precision_score
    from src.optim_linear import LogisticRegressionGD

    fisher = compute_fisher_scores(X_train, y_train)
    corr = np.abs(np.corrcoef(X_train, rowvar=False))
    ranked_idx = np.argsort(fisher)[::-1].tolist()

    # 1) Họ Filter: Khử tương quan cao |r| > 0.75 theo thứ tự ưu tiên Fisher, lấy top 18
    filter_idx: list[int] = []
    for idx in ranked_idx:
        if all(corr[idx, kept] <= 0.75 for kept in filter_idx):
            filter_idx.append(idx)
        if len(filter_idx) == 18:
            break

    # Tạo tập con cân bằng từ Train để huấn luyện nhanh bộ đánh giá cơ sở trong Wrapper SFS
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = rng.choice(np.where(y_train == 0)[0], size=min(len(pos_idx) * 15, len(y_train)), replace=False)
    sub_idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(sub_idx)
    X_sub, y_sub = X_train[sub_idx], y_train[sub_idx]

    # 2) Họ Wrapper (Sequential Forward Selection trên top-22 ứng viên để chạy nhanh & chuẩn)
    candidate_pool = ranked_idx[: min(22, len(feature_names))]
    sfs_selected: list[int] = []
    sfs_val_aps: list[float] = []
    for _ in range(min(16, len(candidate_pool))):
        best_feat = -1
        best_ap = -1.0
        for cand in candidate_pool:
            if cand in sfs_selected:
                continue
            trial_cols = sfs_selected + [cand]
            clf = LogisticRegressionGD(
                optimizer="adam", lr=0.04, epochs=22, batch_size=512, l2_reg=1e-4, pos_weight=5.0, seed=seed
            ).fit(X_sub[:, trial_cols], y_sub)
            ap_va = float(average_precision_score(y_val, clf.predict_proba(X_val[:, trial_cols])))
            if ap_va > best_ap:
                best_ap = ap_va
                best_feat = cand
        if best_feat < 0:
            break
        sfs_selected.append(best_feat)
        sfs_val_aps.append(best_ap)

    best_sfs_step = int(np.argmax(sfs_val_aps))
    # Đảm bảo giữ ít nhất 10 đặc trưng có thông tin nếu đỉnh đến quá sớm
    opt_k_sfs = max(best_sfs_step + 1, min(12, len(sfs_selected)))
    # Chọn điểm có Val AP cao nhất trong đoạn [10..len(sfs_selected)]
    start_k = min(9, len(sfs_selected) - 1)
    opt_k_sfs = start_k + 1 + int(np.argmax(sfs_val_aps[start_k:]))
    wrapper_idx = sfs_selected[:opt_k_sfs]

    # 3) Họ Embedded (L1 Proximal Gradient ISTA trên X_sub)
    w_l1 = _fit_l1_logistic_ista(X_sub, y_sub, l1_reg=4.5e-3, lr=0.08, epochs=130, pos_weight=5.0)
    embedded_idx = np.where(np.abs(w_l1) > 1e-3)[0].tolist()
    if len(embedded_idx) < 8:
        embedded_idx = np.argsort(np.abs(w_l1))[::-1][:15].tolist()
    else:
        embedded_idx = sorted(embedded_idx, key=lambda j: abs(w_l1[j]), reverse=True)

    # Đánh giá công bằng cả 3 tập đặc trưng trên Validation bằng cùng mô hình LogisticRegressionGD (full Train)
    summary_rows = []
    method_map = {
        "Filter_Fisher_CorrPruned": filter_idx,
        "Wrapper_SFS_Validation": wrapper_idx,
        "Embedded_L1_ISTA": embedded_idx,
    }
    best_family_name = "Embedded_L1_ISTA"
    best_family_ap = -1.0
    for m_name, cols_idx in method_map.items():
        m_eval = LogisticRegressionGD(
            optimizer="adam", lr=0.02, epochs=35, batch_size=2048, l2_reg=1e-4, seed=seed
        ).fit(X_train[:, cols_idx], y_train)
        val_ap = float(average_precision_score(y_val, m_eval.predict_proba(X_val[:, cols_idx])))
        names_kept = [feature_names[j] for j in cols_idx]
        summary_rows.append(
            {
                "Family": m_name,
                "N_Selected": len(cols_idx),
                "Val_AP_LogReg": round(val_ap, 5),
                "Selected_Features": ", ".join(names_kept),
            }
        )
        if val_ap > best_family_ap:
            best_family_ap = val_ap
            best_family_name = m_name

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "filter_idx": filter_idx,
        "wrapper_idx": wrapper_idx,
        "embedded_idx": embedded_idx,
        "sfs_curve_aps": sfs_val_aps,
        "sfs_ordered_features": [feature_names[j] for j in sfs_selected],
        "l1_weights": w_l1,
        "best_family": best_family_name,
        "best_selected_idx": method_map[best_family_name],
        "best_selected_names": [feature_names[j] for j in method_map[best_family_name]],
    }
