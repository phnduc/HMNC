"""
src/plotting.py
Hệ thống trực quan hóa chuẩn báo cáo khoa học cho Đề 1 (HMNC 004295):
16 biểu đồ chất lượng xuất bản (180 DPI), tiếng Việt có dấu đầy đủ, nhãn trục và đơn vị rõ ràng,
bao phủ trọn vẹn Khối B1–B9, Yêu cầu riêng R1–R4:
  - fig01, fig13: Khối B1 (>= 4 biểu đồ EDA định lượng, chu kỳ ngày/đêm xác nhận Time=0 ≈ 0h00)
  - fig02, fig03, fig14: Khối B6 (Fisher, đặc trưng miền, PCA/LDA, Loadings, Chọn đặc trưng 3 họ & Hughes B6.5)
  - fig04, fig05: Khối B3 (GD vs Momentum cùng khởi tạo/cùng eta theo số cập nhật, khảo sát eta, Z-score vs Raw & Hessian kappa)
  - fig06, fig15: Khối B4 (Pocket đa seed vs PLA J_P, bất biến eta, và Vùng quyết định 2D Pocket vs Logistic vs MLP)
  - fig07, fig16: Khối B5 (Phá vỡ đối xứng, Vanishing Gradient từng tầng Sigmoid vs ReLU, Độ rộng/sâu & Chống quá khớp)
  - fig08..fig12: Khối B8 & B9 (R1 PR/ROC toàn bộ mô hình, R2 Cost(tau), R3 Calibration [4] & SMOTE, R4 PCA & 5-seed Label Efficiency, Bootstrap CI + PSI + 4 nhóm lỗi).
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


PALETTE = {
    "legit": "#2563EB",      # Royal Blue
    "fraud": "#DC2626",      # Crimson Red
    "emerald": "#059669",    # Emerald
    "violet": "#7C3AED",     # Violet
    "amber": "#D97706",      # Amber
    "teal": "#0D9488",       # Teal
    "slate": "#475569",      # Slate
    "pink": "#DB2777",       # Pink
    "navy": "#1E3A8A",       # Navy
}


def setup_plot_style() -> None:
    """Thiết lập style Matplotlib chuẩn báo cáo học thuật, hỗ trợ Unicode tiếng Việt."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#E2E8F0",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
    })


def _save_fig(fig: plt.Figure, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig01_b1_eda(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    split_stats: dict,
    out_path: str,
) -> None:
    """Hình 1.1 (Khối B1): Timeline chia tập theo thời gian 60/20/20, phân phối Amount & tỉ lệ Fraud theo giờ."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 4.9))

    df_all = pd.concat(
        [
            df_train.assign(Split="Train"),
            df_val.assign(Split="Val"),
            df_test.assign(Split="Test"),
        ],
        ignore_index=True,
    )
    hours_all = df_all["Time"].to_numpy() / 3600.0
    bins_h = np.linspace(0.0, max(48.0, float(np.max(hours_all))), 49)
    counts_all, edges = np.histogram(hours_all, bins=bins_h)
    counts_frd, _ = np.histogram(hours_all[df_all["Class"] == 1], bins=bins_h)
    centers = 0.5 * (edges[:-1] + edges[1:])

    t_val_start = float(df_val["Time"].min()) / 3600.0
    t_test_start = float(df_test["Time"].min()) / 3600.0
    t_end = float(df_test["Time"].max()) / 3600.0

    ax0 = axes[0]
    ax0.axvspan(0, t_val_start, color="#DBEAFE", alpha=0.40, label=f"Train 60% ({split_stats['train_fraud_pct']:.3f}% fraud)")
    ax0.axvspan(t_val_start, t_test_start, color="#FEF3C7", alpha=0.48, label=f"Val 20% ({split_stats['val_fraud_pct']:.3f}% fraud)")
    ax0.axvspan(t_test_start, t_end, color="#DCFCE7", alpha=0.48, label=f"Test 20% ({split_stats['test_fraud_pct']:.3f}% fraud)")
    ax0.bar(centers, counts_all, width=0.82, color=PALETTE["slate"], alpha=0.55)
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.plot(centers, counts_frd, color=PALETTE["fraud"], marker="o", markersize=3.0, linewidth=1.5, label="Số ca Fraud / giờ")
    ax0_r.set_ylabel("Số giao dịch Gian lận / giờ", color=PALETTE["fraud"])
    ax0.set_ylim(0, max(counts_all) * 1.28)
    ax0_r.set_ylim(0, max(max(counts_frd) * 1.28, 10))
    ax0.set_title("A. Phân chia theo thời gian 60/20/20 (48 giờ)")
    ax0.set_xlabel("Thời gian giao dịch (giờ từ mốc t = 0)")
    ax0.set_ylabel("Tổng số giao dịch / giờ")
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6)

    ax1 = axes[1]
    amt_leg = np.log10(df_all.loc[df_all["Class"] == 0, "Amount"].to_numpy() + 1.0)
    amt_frd = np.log10(df_all.loc[df_all["Class"] == 1, "Amount"].to_numpy() + 1.0)
    med_leg = float(df_all.loc[df_all["Class"] == 0, "Amount"].median())
    med_frd = float(df_all.loc[df_all["Class"] == 1, "Amount"].median())
    ax1.hist(amt_leg, bins=40, density=True, alpha=0.55, color=PALETTE["legit"], label=f"Hợp lệ (trung vị={med_leg:.2f}€)")
    ax1.hist(amt_frd, bins=30, density=True, alpha=0.65, color=PALETTE["fraud"], label=f"Gian lận (trung vị={med_frd:.2f}€)")
    ax1.axvline(np.median(amt_leg), color=PALETTE["navy"], linestyle="--", linewidth=1.3)
    ax1.axvline(np.median(amt_frd), color="#991B1B", linestyle="--", linewidth=1.3)
    ax1.set_title("B. Phân phối số tiền giao dịch log10(Amount + 1)")
    ax1.set_xlabel("log10(Amount + 1) [Amount tính bằng €]")
    ax1.set_ylabel("Mật độ xác suất")
    ax1.legend(fontsize=8.2)

    ax2 = axes[2]
    hod = ((df_all["Time"].to_numpy() / 3600.0) % 24.0).astype(int)
    df_hod = pd.DataFrame({"hour": hod, "Class": df_all["Class"].to_numpy()})
    hod_stats = df_hod.groupby("hour")["Class"].agg(["mean", "count", "sum"]).reindex(range(24), fill_value=0)
    colors_h = [PALETTE["amber"] if h < 6 else PALETTE["legit"] for h in range(24)]
    ax2.bar(range(24), hod_stats["mean"] * 100.0, color=colors_h, alpha=0.85, edgecolor="white")
    ax2.axvspan(-0.5, 5.5, color="#FEF3C7", alpha=0.35, label="Khung giờ đêm (0h–6h)")
    ax2.axhline(df_all["Class"].mean() * 100.0, color=PALETTE["fraud"], linestyle="--", linewidth=1.2, label="Trung bình toàn tập")
    ax2.set_title("C. Tỉ lệ Gian lận theo khung giờ trong ngày")
    ax2.set_xlabel("Giờ quy ước trong ngày (0–23h)")
    ax2.set_ylabel("Tỉ lệ Gian lận (%)")
    ax2.set_xticks(range(0, 24, 2))
    ax2.legend(fontsize=8.0)

    fig.suptitle("Hình 1.1 – Phân chia dữ liệu theo thời gian 60/20/20, phân phối số tiền & tỉ lệ gian lận theo giờ", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig13_b1_diurnal_and_topv(
    df_train: pd.DataFrame,
    split_stats: dict,
    out_path: str,
) -> None:
    """Hình 1.2 (Khối B1.3 bổ sung để đủ >= 4 biểu đồ EDA): Chu kỳ mật độ ngày/đêm, phân phối V14/V17/V12/V4 & tương quan."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 4.9))

    # Panel A: Hourly volume confirming Time = 0 ~ 00:00 midnight
    ax0 = axes[0]
    hod_tr = ((df_train["Time"].to_numpy() / 3600.0) % 24.0).astype(int)
    h_counts = pd.Series(hod_tr).value_counts().reindex(range(24), fill_value=0)
    cols = [PALETTE["amber"] if h < 6 else PALETTE["teal"] for h in range(24)]
    ax0.bar(range(24), h_counts.to_numpy(), color=cols, alpha=0.86, edgecolor="white")
    ax0.set_title(f"A. Mật độ giao dịch theo giờ (Ngày/Đêm = {split_stats.get('diurnal_day_to_night_ratio', 4.6)}x)")
    ax0.set_xlabel("Giờ trong ngày (Time/3600 mod 24)")
    ax0.set_ylabel("Số lượng giao dịch (Train)")
    ax0.set_xticks(range(0, 24, 2))
    ax0.annotate(
        f"Đáy {split_stats.get('diurnal_min_hour', 4)}h sáng\n(xác nhận t=0 ≈ 0h00)",
        xy=(split_stats.get("diurnal_min_hour", 4), h_counts.min()),
        xytext=(1.5, h_counts.max() * 0.72),
        arrowprops=dict(arrowstyle="->", color=PALETTE["fraud"], lw=1.3),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
    )

    # Panel B: Violin/Boxplot of top 4 original PCA features V14, V17, V12, V4
    ax1 = axes[1]
    top_v = ["V14", "V17", "V12", "V4"]
    leg = df_train[df_train["Class"] == 0]
    frd = df_train[df_train["Class"] == 1]
    pos_x = np.arange(len(top_v))
    bp_leg = ax1.boxplot(
        [leg[c].to_numpy() for c in top_v],
        positions=pos_x - 0.17,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
    )
    bp_frd = ax1.boxplot(
        [frd[c].to_numpy() for c in top_v],
        positions=pos_x + 0.17,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
    )
    for b in bp_leg["boxes"]:
        b.set_facecolor(PALETTE["legit"])
        b.set_alpha(0.75)
    for b in bp_frd["boxes"]:
        b.set_facecolor(PALETTE["fraud"])
        b.set_alpha(0.78)
    ax1.set_xticks(pos_x)
    ax1.set_xticklabels(top_v)
    ax1.set_title("B. Phân phối 4 đặc trưng PCA phân biệt mạnh nhất")
    ax1.set_ylabel("Giá trị đặc trưng gốc")
    ax1.legend(
        handles=[Patch(color=PALETTE["legit"], label="Hợp lệ (Class=0)"), Patch(color=PALETTE["fraud"], label="Gian lận (Class=1)")],
        loc="upper left",
        fontsize=8.2,
    )

    # Panel C: Correlation matrix on [Time, V1..V8, V12, V14, V17, Amount]
    ax2 = axes[2]
    sel_c = ["Time", "V1", "V2", "V3", "V4", "V10", "V11", "V12", "V14", "V17", "Amount"]
    corr_m = np.corrcoef(df_train[sel_c].to_numpy(dtype=np.float64), rowvar=False)
    im = ax2.imshow(corr_m, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax2.grid(False)
    ax2.set_xticks(range(len(sel_c)))
    ax2.set_xticklabels(sel_c, rotation=45, ha="right", fontsize=8)
    ax2.set_yticks(range(len(sel_c)))
    ax2.set_yticklabels(sel_c, fontsize=8)
    ax2.set_title("C. Ma trận tương quan Pearson trên tập Train")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Hệ số r")

    fig.suptitle("Hình 1.2 – Kiểm chứng giả định mốc thời gian 0h00, phân phối đặc trưng chủ chốt & ma trận tương quan", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig02_b2_fisher_domain(
    df_fisher: pd.DataFrame,
    df_train_fe: pd.DataFrame,
    domain_names: list[str],
    out_path: str,
) -> None:
    """Hình 3.1 (Khối B6.1–B6.2): Top 15 Fisher Ratio, phân phối đặc trưng miền & phương sai V1..V28."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.0))

    ax0 = axes[0]
    top15 = df_fisher.head(15).iloc[::-1]
    colors = [PALETTE["amber"] if f in domain_names else PALETTE["legit"] for f in top15["Feature"]]
    bars = ax0.barh(top15["Feature"], top15["Fisher_Score"], color=colors, alpha=0.9, edgecolor="white")
    for bar, val in zip(bars, top15["Fisher_Score"]):
        ax0.text(val + 0.04, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)
    ax0.set_xlim(0, top15["Fisher_Score"].max() * 1.20)
    ax0.set_title("A. Top 15 đặc trưng theo tỉ số Fisher (Train)")
    ax0.set_xlabel("Fisher Discriminant Ratio F_j")
    ax0.legend(
        handles=[
            Patch(color=PALETTE["amber"], label="Đặc trưng miền mới (B6.2)"),
            Patch(color=PALETTE["legit"], label="Đặc trưng gốc"),
        ],
        loc="lower right",
        fontsize=8.2,
    )

    ax1 = axes[1]
    rng = np.random.default_rng(2027)
    leg_idx = rng.choice(np.where(df_train_fe["Class"] == 0)[0], size=min(4000, int((df_train_fe["Class"] == 0).sum())), replace=False)
    frd_idx = np.where(df_train_fe["Class"] == 1)[0]
    m_leg = np.log1p(df_train_fe.iloc[leg_idx]["Mahal_V_dist"].to_numpy())
    m_frd = np.log1p(df_train_fe.iloc[frd_idx]["Mahal_V_dist"].to_numpy())
    a_leg = df_train_fe.iloc[leg_idx]["log_Amount"].to_numpy()
    a_frd = df_train_fe.iloc[frd_idx]["log_Amount"].to_numpy()
    d_leg = np.log1p(df_train_fe.iloc[leg_idx]["tx_density_60s"].to_numpy())
    d_frd = np.log1p(df_train_fe.iloc[frd_idx]["tx_density_60s"].to_numpy())

    bp = ax1.boxplot(
        [m_leg, m_frd, a_leg, a_frd, d_leg, d_frd],
        tick_labels=["Mahal\n(Hợp lệ)", "Mahal\n(Fraud)", "log_Amt\n(Hợp lệ)", "log_Amt\n(Fraud)", "Dens60s\n(Hợp lệ)", "Dens60s\n(Fraud)"],
        patch_artist=True,
        showfliers=False,
        widths=0.52,
    )
    box_colors = [PALETTE["legit"], PALETTE["fraud"], PALETTE["teal"], PALETTE["pink"], PALETTE["slate"], PALETTE["amber"]]
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.76)
    for median in bp["medians"]:
        median.set_color("#0F172A")
        median.set_linewidth(1.8)
    ax1.set_title("B. Phân phối các đặc trưng miền không rò rỉ")
    ax1.set_ylabel("Giá trị (thang log1p)")

    ax2 = axes[2]
    v_cols = [f"V{i}" for i in range(1, 29)]
    vars_v = np.var(df_train_fe[v_cols].to_numpy(dtype=np.float64), axis=0)
    corr_v = np.corrcoef(df_train_fe[v_cols].to_numpy(dtype=np.float64), rowvar=False)
    off_max = float(np.max(np.abs(corr_v - np.eye(28))))
    ax2.bar(range(1, 29), vars_v, color=PALETTE["violet"], alpha=0.85)
    ax2.set_title(f"C. Phương sai giảm dần V1..V28 (max |r_ij| = {off_max:.4f})")
    ax2.set_xlabel("Chỉ số thành phần V_j (j = 1..28)")
    ax2.set_ylabel("Phương sai mẫu trên tập Train")
    ax2.set_xticks([1, 5, 10, 14, 20, 24, 28])

    fig.suptitle("Hình 3.1 – Xếp hạng Fisher Ratio, phân phối đặc trưng miền & kiểm chứng tính chất PCA của V1..V28", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig03_b2_pca_lda(
    pca_df: pd.DataFrame,
    df_recon: pd.DataFrame,
    Z_pca_2d: np.ndarray,
    Z_lda_1d: np.ndarray,
    y_train: np.ndarray,
    pca_evr_2d: np.ndarray,
    seed: int,
    out_path: str,
) -> None:
    """Hình 3.2 (Khối B6.3–B6.4): Scree Plot & MSE tái tạo PCA, PCA 2D & Fisher LDA 1D."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 4.9))

    ax0 = axes[0]
    pcs = np.arange(1, len(pca_df) + 1)
    ax0.bar(pcs, pca_df["NumPy_EVR"] * 100, color=PALETTE["teal"], alpha=0.78, label="NumPy EVR riêng lẻ (%)")
    ax0.plot(pcs, pca_df["Cumulative_EVR"] * 100, "o-", color=PALETTE["amber"], linewidth=2.0, markersize=4.2, label="Phương sai tích lũy (%)")
    ax0.plot(pcs, np.cumsum(pca_df["Sklearn_EVR"]) * 100, "x--", color=PALETTE["navy"], linewidth=1.2, markersize=5, label="Sklearn PCA (đối chứng)")
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    df_rc_sub = df_recon[df_recon["k_Components"] <= len(pca_df)]
    ax0_r.plot(df_rc_sub["k_Components"], df_rc_sub["Val_Recon_MSE"], "s:", color=PALETTE["fraud"], linewidth=1.6, markersize=4.5, label="MSE tái tạo (Val)")
    ax0_r.set_ylabel("Sai số tái tạo MSE (Val)", color=PALETTE["fraud"])
    ax0.set_title(f"A. Scree Plot & MSE tái tạo (Δλ max = {pca_df['Eigenvalue_Abs_Diff'].max():.1e})")
    ax0.set_xlabel("Số thành phần chính k")
    ax0.set_ylabel("Phương sai giải thích (%)")
    ax0.set_ylim(0, 105)
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.5)

    ax1 = axes[1]
    rng = np.random.default_rng(seed)
    leg_vis = rng.choice(np.where(y_train == 0)[0], size=min(2500, int(np.sum(y_train == 0))), replace=False)
    frd_vis = np.where(y_train == 1)[0]
    ax1.scatter(Z_pca_2d[leg_vis, 0], Z_pca_2d[leg_vis, 1], s=10, alpha=0.35, color=PALETTE["legit"], label="Hợp lệ (0)")
    ax1.scatter(Z_pca_2d[frd_vis, 0], Z_pca_2d[frd_vis, 1], s=18, alpha=0.82, color=PALETTE["fraud"], edgecolor="white", linewidth=0.3, label="Gian lận (1)")
    ax1.set_title("B. Không gian chiếu PCA 2D tự cài đặt (Train)")
    ax1.set_xlabel(f"PC1 ({pca_evr_2d[0]*100:.2f}% phương sai)")
    ax1.set_ylabel(f"PC2 ({pca_evr_2d[1]*100:.2f}% phương sai)")
    ax1.legend(fontsize=8.4)

    ax2 = axes[2]
    all_lda = np.concatenate([Z_lda_1d[leg_vis], Z_lda_1d[frd_vis]])
    lo, hi = np.percentile(all_lda, [0.2, 99.8])
    bins = np.linspace(lo, hi, 45)
    ax2.hist(Z_lda_1d[leg_vis], bins=bins, density=True, alpha=0.55, color=PALETTE["legit"], label=f"Hợp lệ (mean={Z_lda_1d[y_train==0].mean():.2f})")
    ax2.hist(Z_lda_1d[frd_vis], bins=bins, density=True, alpha=0.70, color=PALETTE["fraud"], label=f"Gian lận (mean={Z_lda_1d[y_train==1].mean():.2f})")
    ax2.set_yscale("log")
    ax2.set_title("C. Phân phối chiếu Fisher LDA 1 chiều (C - 1 = 1)")
    ax2.set_xlabel("Tọa độ chiếu có giám sát z = w_LDA^T x")
    ax2.set_ylabel("Mật độ xác suất (thang log)")
    ax2.legend(fontsize=8.2)

    fig.suptitle("Hình 3.2 – Giảm chiều dữ liệu bằng PCA và Fisher LDA tự cài đặt bằng NumPy", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig14_b6_feature_selection_hughes(
    df_loadings: pd.DataFrame,
    fs_result: dict,
    df_b65: pd.DataFrame,
    out_path: str,
) -> None:
    """Hình 3.3 (Khối B6.3–B6.5): Hệ số tải PC1/PC2, Chọn đặc trưng 3 họ & So sánh 4 tập đặc trưng (Hughes)."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.0))

    # Panel A: PC1 & PC2 Loadings
    ax0 = axes[0]
    dl = df_loadings.head(10).iloc[::-1]
    y_pos = np.arange(len(dl))
    h = 0.36
    ax0.barh(y_pos + h / 2, dl["PC1_Loading"], height=h, color=PALETTE["legit"], alpha=0.88, label="Hệ số tải PC1")
    ax0.barh(y_pos - h / 2, dl["PC2_Loading"], height=h, color=PALETTE["amber"], alpha=0.88, label="Hệ số tải PC2")
    ax0.axvline(0, color="#0F172A", linewidth=0.9)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(dl["Feature"], fontsize=8.5)
    ax0.set_title("A. Hệ số tải (Loadings) của PC1 và PC2")
    ax0.set_xlabel("Trọng số vector riêng p_{j}")
    ax0.legend(fontsize=8.0)

    # Panel B: Wrapper SFS Validation curve & 3-family comparison
    ax1 = axes[1]
    sfs_aps = fs_result["sfs_curve_aps"]
    steps = np.arange(1, len(sfs_aps) + 1)
    ax1.plot(steps, sfs_aps, "o-", color=PALETTE["emerald"], linewidth=2.1, markersize=5.5, label="Wrapper SFS (Val AP)")
    df_fs = fs_result["summary_df"]
    markers_fs = {"Filter_Fisher_CorrPruned": ("s", PALETTE["legit"]), "Embedded_L1_ISTA": ("D", PALETTE["violet"])}
    for _, r in df_fs.iterrows():
        fam = r["Family"]
        if fam in markers_fs:
            mk, cl = markers_fs[fam]
            ax1.scatter([r["N_Selected"]], [r["Val_AP_LogReg"]], marker=mk, s=90, color=cl, zorder=6, label=f"{fam.split('_')[0]} (k={r['N_Selected']}, AP={r['Val_AP_LogReg']:.3f})")
    ax1.set_title("B. Chọn đặc trưng 3 họ trên Validation (B6.4)")
    ax1.set_xlabel("Số lượng đặc trưng được chọn k")
    ax1.set_ylabel("Validation AP (PR-AUC)")
    ax1.legend(loc="lower right", fontsize=7.6)

    # Panel C: 4 Feature Sets comparison (B6.5 Hughes Analysis) on Validation
    ax2 = axes[2]
    sets_order = df_b65["Feature_Set"].unique().tolist()
    x = np.arange(len(sets_order))
    w = 0.35
    lr_sub = df_b65[df_b65["Model_Family"] == "Logistic_B3"].set_index("Feature_Set").loc[sets_order]
    mlp_sub = df_b65[df_b65["Model_Family"] == "MLP_B5"].set_index("Feature_Set").loc[sets_order]

    b1 = ax2.bar(x - w / 2, lr_sub["Val_AP_Mean"], width=w, yerr=lr_sub["Val_AP_Std"], capsize=3.5, color=PALETTE["legit"], alpha=0.88, label="Logistic GD (B3)")
    b2 = ax2.bar(x + w / 2, mlp_sub["Val_AP_Mean"], width=w, yerr=mlp_sub["Val_AP_Std"], capsize=3.5, color=PALETTE["emerald"], alpha=0.88, label="MLP NumPy (B5)")
    for bar in list(b1) + list(b2):
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.012, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace(" (", "\n(") for s in sets_order], fontsize=7.8)
    ax2.set_ylim(0, min(1.05, max(mlp_sub["Val_AP_Mean"].max(), lr_sub["Val_AP_Mean"].max()) * 1.22))
    ax2.set_title("C. Đối chiếu 4 tập đặc trưng trên Validation (B6.5)")
    ax2.set_ylabel("Validation AP (mean ± std, 3 seeds)")
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Hình 3.3 – Hệ số tải PCA, chọn đặc trưng (Filter / Wrapper / Embedded) & phân tích hiện tượng Hughes", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig04_b3_optimizers(
    same_init_res: dict,
    opt_histories: dict[str, dict],
    df_opt: pd.DataFrame,
    out_path: str,
) -> None:
    """Hình 4.1 (Khối B3.2 & B3.4): Cùng khởi tạo/cùng eta theo số lần cập nhật, thời gian chạy & đối chiếu trên Validation."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.0))

    # Panel A: Exact B3.2 requirement - Loss vs Number of Updates from SAME init and SAME lr
    ax0 = axes[0]
    c_map = {
        "GD thường (Batch)": (PALETTE["slate"], "-"),
        "Momentum (γ=0.9)": (PALETTE["fraud"], "-"),
        "Nesterov NAG (γ=0.9)": (PALETTE["violet"], "--"),
        "Adam (β1=0.9, β2=0.999)": (PALETTE["emerald"], "-."),
    }
    for lbl, uloss in same_init_res["curves"].items():
        col, ls = c_map.get(lbl, ("black", "-"))
        ax0.plot(np.arange(len(uloss)), uloss, color=col, linestyle=ls, linewidth=2.1, label=lbl)
    ax0.axhline(same_init_res["target_loss"], color=PALETTE["amber"], linestyle=":", linewidth=1.4, label=f"Mức mục tiêu J = {same_init_res['target_loss']}")
    ax0.set_title(f"A. Cùng khởi tạo & cùng η = {same_init_res['eta']} theo số cập nhật")
    ax0.set_xlabel("Số lần cập nhật tham số (Updates)")
    ax0.set_ylabel("Weighted BCE + L2")
    ax0.legend(loc="upper right", fontsize=7.6)

    # Panel B: 6 GD variants Loss vs Wall-clock time
    ax1 = axes[1]
    styles = {
        "batch_gd": (PALETTE["slate"], "-"),
        "sgd": (PALETTE["amber"], "--"),
        "minibatch": (PALETTE["legit"], "-."),
        "momentum": (PALETTE["fraud"], "-"),
        "nag": (PALETTE["violet"], "--"),
        "adam": (PALETTE["emerald"], "-"),
    }
    for name, hist in opt_histories.items():
        col, ls = styles.get(name, ("black", "-"))
        ax1.plot(hist["time"], hist["loss"], color=col, linestyle=ls, linewidth=2.0, label=f"{name} (η={hist['lr']})")
    ax1.set_title("B. Tốc độ hội tụ 6 thuật toán GD theo thời gian thực")
    ax1.set_xlabel("Thời gian huấn luyện (giây)")
    ax1.set_ylabel("Weighted BCE + L2")
    ax1.legend(fontsize=7.8)

    # Panel C: Validation AP bar chart (No Test leakage!)
    ax2 = axes[2]
    val_col = "Val_AP" if "Val_AP" in df_opt.columns else "AP_PR_AUC"
    df_p = df_opt.sort_values(val_col, ascending=True)
    bar_cols = [
        PALETTE["navy"] if "sklearn" in o else PALETTE["emerald"] if o in ("adam", "nag", "momentum", "Logistic_Full_Adam") else PALETTE["legit"]
        for o in df_p["Optimizer"]
    ]
    bars = ax2.barh(df_p["Optimizer"], df_p[val_col], color=bar_cols, alpha=0.9)
    for b, v in zip(bars, df_p[val_col]):
        ax2.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.1)
    ax2.set_xlim(0, max(df_p[val_col].max() * 1.16, 0.90))
    ax2.set_title("C. Hiệu năng AP (PR-AUC) trên tập Validation")
    ax2.set_xlabel("Validation AP (PR-AUC)")

    fig.suptitle("Hình 4.1 – So sánh các thuật toán tối ưu Gradient Descent và đối chiếu với scikit-learn", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig05_b3_lr_and_weights(
    lr_histories: dict[float, list[float]],
    norm_vs_raw: dict,
    df_weights: pd.DataFrame,
    grad_err_lr: float,
    out_path: str,
) -> None:
    """Hình 4.2 (Khối B3.3 & B3.4): Khảo sát eta (chậm/tốt/dao động/phân kỳ), Z-score vs Raw (Hessian kappa) & Trọng số."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.0))

    # Panel A: LR sweep showing slow, good, oscillation, divergence
    ax0 = axes[0]
    lr_colors = [PALETTE["slate"], PALETTE["legit"], PALETTE["emerald"], PALETTE["amber"], PALETTE["fraud"]]
    for (eta, losses), col in zip(lr_histories.items(), lr_colors):
        ep = np.arange(1, len(losses) + 1)
        y_clipped = np.minimum(np.array(losses, dtype=np.float64), 4.5)
        ax0.plot(ep, y_clipped, color=col, linewidth=2.0, label=f"η = {eta}")
    ax0.set_ylim(0.05, 3.2)
    ax0.set_title("A. Khảo sát tốc độ học η theo thang log (Batch GD)")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Weighted BCE + L2 (cắt trần hiển thị tại 3,2)")
    ax0.legend(fontsize=8.0)

    # Panel B: Z-score normalized vs Raw unnormalized + Hessian condition number kappa
    ax1 = axes[1]
    ax1.plot(
        np.arange(1, len(norm_vs_raw["zscore_loss"]) + 1),
        norm_vs_raw["zscore_loss"],
        color=PALETTE["emerald"],
        linewidth=2.2,
        label=f"Có chuẩn hóa Z-score (κ ≈ {norm_vs_raw['kappa_zscore']:.1e})",
    )
    ax1.plot(
        np.arange(1, len(norm_vs_raw["raw_loss"]) + 1),
        np.minimum(norm_vs_raw["raw_loss"], 6.0),
        color=PALETTE["fraud"],
        linestyle="--",
        linewidth=2.0,
        label=f"Không chuẩn hóa Raw (κ ≈ {norm_vs_raw['kappa_raw']:.1e})",
    )
    ax1.set_title(f"B. Z-score vs Raw & Số điều kiện Hessian (grad_err={grad_err_lr:.1e})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Weighted BCE + L2")
    ax1.legend(loc="upper right", fontsize=7.9)

    # Panel C: Top 12 Logistic Weights
    ax2 = axes[2]
    top_w = df_weights.head(12).iloc[::-1]
    w_cols = [PALETTE["fraud"] if w >= 0 else PALETTE["legit"] for w in top_w["Weight_w"]]
    bars = ax2.barh(top_w["Feature"], top_w["Weight_w"], color=w_cols, alpha=0.88)
    ax2.axvline(0.0, color="#0F172A", linewidth=1.0)
    for b, wv in zip(bars, top_w["Weight_w"]):
        offset = 0.03 if wv >= 0 else -0.03
        ha = "left" if wv >= 0 else "right"
        ax2.text(wv + offset, b.get_y() + b.get_height() / 2, f"{wv:+.2f}", va="center", ha=ha, fontsize=8)
    xlim_max = max(np.abs(top_w["Weight_w"]).max() * 1.30, 1.0)
    ax2.set_xlim(-xlim_max, xlim_max)
    ax2.set_title("C. Top 12 trọng số w_j có ảnh hưởng lớn nhất")
    ax2.set_xlabel("Trọng số w_j (dương = tăng nguy cơ gian lận)")

    fig.suptitle("Hình 4.2 – Ảnh hưởng của tốc độ học η, số điều kiện Hessian khi chuẩn hóa Z-score & diễn giải trọng số", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig06_b4_perceptron(
    pocket_models: list,
    pocket_seeds: list[int],
    pla_model,
    eta_inv: dict,
    lp_check: dict,
    out_path: str,
) -> None:
    """Hình 4.3 (Khối B4.2 & B4.3): Hội tụ Pocket đa seed vs dao động PLA & Chứng minh bất biến theo eta."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0))

    ax0 = axes[0]
    w_errs = np.array([pk.best_weighted_error_history_ for pk in pocket_models]) * 100.0
    ep = np.arange(1, w_errs.shape[1] + 1)
    mean_we = np.mean(w_errs, axis=0)
    min_we = np.min(w_errs, axis=0)
    max_we = np.max(w_errs, axis=0)

    for idx, (pk, sd) in enumerate(zip(pocket_models, pocket_seeds)):
        ax0.plot(ep, w_errs[idx], alpha=0.50, linewidth=1.2, linestyle="--", label=f"Pocket seed={sd} ({w_errs[idx,-1]:.2f}%)")
    ax0.fill_between(ep, min_we, max_we, color=PALETTE["emerald"], alpha=0.15)
    ax0.plot(ep, mean_we, color=PALETTE["emerald"], linewidth=2.5, label="Trung bình Pocket (đơn điệu giảm)")

    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    pla_ep = np.arange(1, len(pla_model.error_history_) + 1)
    ax0_r.plot(pla_ep, pla_model.error_history_, color=PALETTE["fraud"], alpha=0.65, linestyle=":", linewidth=1.6, label="PLA thuần (số lỗi dao động)")
    ax0_r.set_ylabel("Số mẫu sai của PLA thuần (không hội tụ)", color=PALETTE["fraud"])

    lp_txt = "LP vô nghiệm -> Không tách tuyến tính" if not lp_check["is_linearly_separable"] else "Tách tuyến tính"
    ax0.set_title(f"A. Hội tụ Pocket 5 seed vs PLA ({lp_txt})")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Tỉ lệ lỗi cân bằng tốt nhất trong Pocket (%)")
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5)

    ax1 = axes[1]
    w1 = eta_inv["w_eta1"]
    w10_scaled = eta_inv["w_eta10"] / 10.0
    lim_lo = min(float(np.min(w1)), float(np.min(w10_scaled))) * 1.12
    lim_hi = max(float(np.max(w1)), float(np.max(w10_scaled))) * 1.12
    ax1.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", linewidth=1.3, label="Đường đồng nhất y = x")
    ax1.scatter(w1, w10_scaled, s=55, color=PALETTE["legit"], edgecolor="white", zorder=5, label="Thành phần w̃ = (w, b) khi w̃⁽⁰⁾ = 0")
    ax1.set_title("B. Chứng minh bất biến theo tốc độ học η của PLA")
    ax1.set_xlabel("Trọng số mở rộng w̃(η = 1)")
    ax1.set_ylabel("Trọng số chuẩn hóa w̃(η = 10) / 10")
    info_box = (
        f"||w̃(10) - 10·w̃(1)||₂ = {eta_inv['weight_scale_diff_norm']:.2e}\n"
        f"Tỉ lệ chuẩn ||w̃(10)|| / ||w̃(1)|| = {eta_inv['norm_ratio']:.6f}\n"
        f"Cosine similarity = {eta_inv['cosine_similarity']:.6f}\n"
        f"Tỉ lệ khớp dự đoán = {eta_inv['prediction_agreement']*100:.2f}%"
    )
    ax1.text(
        0.05,
        0.70,
        info_box,
        transform=ax1.transAxes,
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#93C5FD"),
    )
    ax1.legend(loc="lower right", fontsize=8.4)

    fig.suptitle("Hình 4.3 – Thuật toán Perceptron (PLA) vs Pocket đa seed & kiểm chứng tính bất biến theo tốc độ học η", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig15_b4_decision_boundaries_2d(
    X2d_vis: np.ndarray,
    y2d_vis: np.ndarray,
    f2_names: list[str],
    models_2d: dict[str, object],
    val_aps_2d: dict[str, float],
    out_path: str,
) -> None:
    """Hình 4.4 (Khối B4.4 bắt buộc): Vùng quyết định trên mặt phẳng 2 đặc trưng giữa Pocket vs Logistic vs MLP."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.0))

    x_min, x_max = float(np.percentile(X2d_vis[:, 0], 0.5)) - 0.8, float(np.percentile(X2d_vis[:, 0], 99.5)) + 0.8
    y_min, y_max = float(np.percentile(X2d_vis[:, 1], 0.5)) - 0.8, float(np.percentile(X2d_vis[:, 1], 99.5)) + 0.8
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
    grid = np.c_[xx.ravel(), yy.ravel()]

    leg_m = y2d_vis == 0
    frd_m = y2d_vis == 1

    titles = [
        ("Pocket_2D", "A. Pocket Perceptron (Biên tuyến tính J_P)"),
        ("Logistic_2D", "B. Hồi quy Logistic (Biên tuyến tính BCE)"),
        ("MLP_2D", "C. Mạng MLP 2 tầng ẩn (Biên cong phi tuyến)"),
    ]
    for ax, (key, title_str) in zip(axes, titles):
        mdl = models_2d[key]
        zz = mdl.predict_proba(grid).reshape(xx.shape)
        cf = ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 15), cmap="RdYlBu_r", alpha=0.45)
        ax.contour(xx, yy, zz, levels=[0.5], colors=["#0F172A"], linewidths=2.0, linestyles="--")
        ax.scatter(X2d_vis[leg_m, 0], X2d_vis[leg_m, 1], s=10, alpha=0.35, color=PALETTE["legit"], label="Hợp lệ (0)")
        ax.scatter(X2d_vis[frd_m, 0], X2d_vis[frd_m, 1], s=22, alpha=0.85, color=PALETTE["fraud"], edgecolor="white", linewidth=0.3, label="Gian lận (1)")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_title(f"{title_str}\n(Val 2D AP = {val_aps_2d[key]:.4f})")
        ax.set_xlabel(f"{f2_names[0]} (Z-score)")
        ax.set_ylabel(f"{f2_names[1]} (Z-score)")
        ax.legend(loc="lower right", fontsize=8.0)

    plt.colorbar(cf, ax=axes[-1], fraction=0.046, pad=0.04, label="Xác suất / Điểm nghi ngờ")
    fig.suptitle("Hình 4.4 – Trực quan hóa vùng quyết định 2D: Siêu phẳng tuyến tính (Pocket, Logistic) vs Biên phi tuyến (MLP)", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig07_b5_mlp(
    init_models: dict[str, object],
    df_abl: pd.DataFrame,
    mlp_main,
    grad_err_mlp: float,
    out_path: str,
) -> None:
    """Hình 5.1 (Khối B5.2–B5.4): Phá vỡ đối xứng, đa dạng neuron ẩn W^(1) & Early Stopping trên Validation."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.0))

    init_styles = {
        "zero": (PALETTE["slate"], "--"),
        "const": (PALETTE["amber"], "-."),
        "xavier": (PALETTE["legit"], "-"),
        "he": (PALETTE["emerald"], "-"),
    }

    ax0 = axes[0]
    for name, m in init_models.items():
        col, ls = init_styles[name]
        ax0.plot(np.arange(1, len(m.train_loss_history_) + 1), m.train_loss_history_, color=col, linestyle=ls, linewidth=2.1, label=f"init = {name}")
    ax0.set_title("A. Phá vỡ đối xứng: Train Loss theo khởi tạo")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Weighted BCE + L2")
    ax0.legend(fontsize=8.4)

    ax1 = axes[1]
    for name, m in init_models.items():
        col, ls = init_styles[name]
        ep = np.arange(0, len(m.hidden_diversity_history_))
        ax1.plot(ep, m.hidden_diversity_history_, color=col, linestyle=ls, linewidth=2.1, label=f"{name} (cuối={m.hidden_diversity_history_[-1]:.4f})")
    ax1.set_title("B. Độ đa dạng neuron ẩn W⁽¹⁾ (std giữa các hàng)")
    ax1.set_xlabel("Epoch (0 = tại thời điểm khởi tạo)")
    ax1.set_ylabel("Độ lệch chuẩn trung bình giữa các neuron")
    ax1.legend(fontsize=8.1)

    ax2 = axes[2]
    ep_m = np.arange(1, len(mlp_main.train_loss_history_) + 1)
    ax2.plot(ep_m, mlp_main.train_loss_history_, color=PALETTE["legit"], linewidth=2.0, label="Train Loss (MLP chính)")
    ax2.plot(ep_m, mlp_main.val_loss_history_, color=PALETTE["fraud"], linewidth=2.0, label="Validation Loss")
    if mlp_main.best_epoch_ > 0:
        ax2.axvline(mlp_main.best_epoch_, color=PALETTE["emerald"], linestyle="--", linewidth=1.6, label=f"Dừng sớm tối ưu (epoch {mlp_main.best_epoch_})")
    ax2.set_title(f"C. Đường cong học MLP chính (grad_check = {grad_err_mlp:.2e})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Weighted BCE + L2")
    ax2.legend(loc="upper right", fontsize=7.9)

    val_col = "Val_AP" if "Val_AP" in df_abl.columns else "AP_PR_AUC"
    abl_lines = ["Ablation Validation AP (PR-AUC):"]
    for _, row in df_abl.iterrows():
        abl_lines.append(f"• {row['Variant']}: Val AP = {row[val_col]:.4f}")
    ax2.text(
        0.30,
        0.44,
        "\n".join(abl_lines),
        transform=ax2.transAxes,
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )

    fig.suptitle("Hình 5.1 – Mạng MLP NumPy: Phá vỡ đối xứng trọng số, khảo sát kích hoạt/tối ưu & dừng sớm", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig16_b5_arch_vanishing_regularization(
    vanish_res: dict,
    df_arch: pd.DataFrame,
    reg_curves: dict[str, dict],
    out_path: str,
) -> None:
    """Hình 5.2 (Khối B5.3 & B5.4): Triệt tiêu đạo hàm từng tầng (Sigmoid vs ReLU), Kiến trúc độ rộng/sâu & Chống quá khớp."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.0))

    # Panel A: Per-layer gradient norm ||dW^(l)||_F in 4-hidden-layer network (Sigmoid vs ReLU)
    ax0 = axes[0]
    layers = [f"Tầng {i+1}" for i in range(len(vanish_res["sigmoid_grad_norms"]))]
    x_l = np.arange(len(layers))
    ax0.plot(x_l, vanish_res["relu_grad_norms"], "o-", color=PALETTE["emerald"], linewidth=2.2, markersize=7, label="ReLU + He (4 tầng ẩn)")
    ax0.plot(x_l, vanish_res["tanh_grad_norms"], "s--", color=PALETTE["legit"], linewidth=1.9, markersize=6, label="Tanh + Xavier (4 tầng ẩn)")
    ax0.plot(x_l, vanish_res["sigmoid_grad_norms"], "D-", color=PALETTE["fraud"], linewidth=2.2, markersize=6.5, label="Sigmoid + Xavier (4 tầng ẩn)")
    ax0.set_yscale("log")
    ax0.set_xticks(x_l)
    ax0.set_xticklabels(layers)
    ax0.set_title("A. Chuẩn gradient từng tầng ||∇W⁽ˡ⁾J||_F (Vanishing Gradient)")
    ax0.set_xlabel("Tầng mạng (Tầng 1 gần đầu vào -> Tầng 5 đầu ra)")
    ax0.set_ylabel("Chuẩn Frobenius trung bình (thang log)")
    ax0.legend(fontsize=8.0)

    # Panel B: Width & Depth architecture ablation on Validation
    ax1 = axes[1]
    da = df_arch.sort_values("Val_AP", ascending=True)
    bars = ax1.barh(da["Architecture"], da["Val_AP"], color=PALETTE["violet"], alpha=0.86)
    for b, v in zip(bars, da["Val_AP"]):
        ax1.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.1)
    ax1.set_xlim(0, max(da["Val_AP"].max() * 1.16, 0.90))
    ax1.set_title("B. Khảo sát độ rộng & độ sâu kiến trúc (Validation AP)")
    ax1.set_xlabel("Validation AP (PR-AUC)")

    # Panel C: Regularization comparison (No Reg vs L2 vs Dropout+L2+ES)
    ax2 = axes[2]
    reg_styles = {
        "Không chính quy (λ=0, p=0)": (PALETTE["fraud"], "--"),
        "Chỉ L2 (λ=1e-3)": (PALETTE["legit"], "-."),
        "Inverted Dropout (p=0.2) + L2 + ES": (PALETTE["emerald"], "-"),
    }
    for r_name, r_hist in reg_curves.items():
        col, ls = reg_styles.get(r_name, (PALETTE["slate"], "-"))
        ep = np.arange(1, len(r_hist["val_loss"]) + 1)
        ax2.plot(ep, r_hist["val_loss"], color=col, linestyle=ls, linewidth=2.1, label=f"{r_name} (Val AP={r_hist['val_ap']:.3f})")
    ax2.set_title("C. So sánh các kỹ thuật chống quá khớp (Validation Loss)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Weighted BCE")
    ax2.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Hình 5.2 – Minh chứng triệt tiêu đạo hàm trên Sigmoid nhiều tầng, khảo sát kiến trúc & chống quá khớp", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig08_r1_comparison(
    y_test: np.ndarray,
    model_scores: dict[str, np.ndarray],
    df_r1: pd.DataFrame,
    out_path: str,
) -> None:
    """Hình 6.1 (Khối B8 R1 & B9.1): PR Curve & ROC Curve của TOÀN BỘ các mô hình trên một hình + Đa chỉ số."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.3))

    show_models = [
        ("MLP_Numpy_FE", PALETTE["emerald"], "-", 2.3),
        ("MLP_Calibrated_FE", PALETTE["teal"], "--", 2.0),
        ("MLP_Numpy_Base", PALETTE["legit"], "-", 1.7),
        ("sklearn_MLP", PALETTE["violet"], "-.", 1.6),
        ("Logistic_GD_FE", PALETTE["amber"], "-", 2.0),
        ("Logistic_GD_Base", "#64748B", "--", 1.5),
        ("sklearn_LogReg", PALETTE["navy"], ":", 1.6),
        ("Pocket_Perceptron", PALETTE["pink"], "-", 1.5),
        ("PCA_SPE_Anomaly", "#B45309", "-.", 1.4),
        ("PLA", "#94A3B8", ":", 1.2),
    ]
    ap_map = dict(zip(df_r1["Model"], df_r1["AP_PR_AUC"]))
    roc_map = dict(zip(df_r1["Model"], df_r1["ROC_AUC"]))

    ax0 = axes[0]
    baseline = float(np.mean(y_test))
    for name, col, ls, lw in show_models:
        if name in model_scores:
            prec, rec, _ = precision_recall_curve(y_test, model_scores[name])
            ax0.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{name} ({ap_map.get(name, 0):.3f})")
    ax0.axhline(baseline, color="#64748B", linestyle=":", linewidth=1.1, label=f"Baseline ngẫu nhiên ({baseline:.4f})")
    ax0.set_title("A. Đường cong Precision–Recall (Tất cả mô hình)")
    ax0.set_xlabel("Recall (Độ phủ giao dịch gian lận)")
    ax0.set_ylabel("Precision (Độ chính xác cảnh báo)")
    ax0.legend(loc="lower left", fontsize=6.9, ncol=1)

    ax1 = axes[1]
    for name, col, ls, lw in show_models:
        if name in model_scores:
            fpr, tpr, _ = roc_curve(y_test, model_scores[name])
            ax1.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{name} ({roc_map.get(name, 0):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax1.set_title("B. Đường cong ROC & Phóng to vùng FPR ≤ 5%")
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR / Recall)")
    ax1.legend(loc="lower right", fontsize=6.8)

    ax2 = axes[2]
    df_top = df_r1[~df_r1["Model"].str.contains("Baseline")].head(7).iloc[::-1]
    y_pos = np.arange(len(df_top))
    h = 0.25
    ax2.barh(y_pos + h, df_top["AP_PR_AUC"], height=h, color=PALETTE["emerald"], label="AP (PR-AUC)")
    ax2.barh(y_pos, df_top["P@0.1%"], height=h, color=PALETTE["legit"], label="Precision@0.1%")
    ax2.barh(y_pos - h, df_top["R@0.5%"], height=h, color=PALETTE["amber"], label="Recall@0.5%")
    for yp, ap_v in zip(y_pos, df_top["AP_PR_AUC"]):
        ax2.text(ap_v + 0.01, yp + h, f"{ap_v:.3f}", va="center", fontsize=7.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(df_top["Model"], fontsize=8.3)
    ax2.set_xlim(0, 1.10)
    ax2.set_title("C. Đối chiếu đa độ đo R1 trên tập Test")
    ax2.set_xlabel("Giá trị độ đo")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7.8)

    fig.suptitle("Hình 6.1 – Đánh giá tổng hợp toàn bộ mô hình trên tập Test theo bộ chỉ số mất cân bằng R1", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()

    axins = ax1.inset_axes([0.38, 0.42, 0.56, 0.40])
    for name, col, ls, lw in show_models[:7]:
        if name in model_scores:
            fpr, tpr, _ = roc_curve(y_test, model_scores[name])
            axins.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw)
    axins.set_xlim(-0.002, 0.05)
    axins.set_ylim(0.75, 1.01)
    axins.set_title("Zoom FPR ≤ 5%", fontsize=7.5)
    axins.tick_params(labelsize=6.8)
    axins.grid(True, linestyle=":", alpha=0.5)

    _save_fig(fig, out_path)


def plot_fig09_r2_cost_sensitive(
    val_sweeps: dict[float, pd.DataFrame],
    best_taus: dict[float, float],
    df_r2: pd.DataFrame,
    out_path: str,
) -> None:
    """Hình 6.2 (Yêu cầu R2): Đường cong Cost(tau) trên Validation & Phân rã chi phí trên Test."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.1))

    ax0 = axes[0]
    c_colors = {2.0: PALETTE["legit"], 5.0: PALETTE["amber"], 10.0: PALETTE["fraud"]}
    for c_val, df_sw in val_sweeps.items():
        col = c_colors[c_val]
        ax0.plot(df_sw["tau"], df_sw["total_cost"], color=col, linewidth=2.1, label=f"c = {int(c_val)}€ (τ* = {best_taus[c_val]:.3f})")
        best_row = df_sw.loc[df_sw["total_cost"].idxmin()]
        ax0.scatter([best_row["tau"]], [best_row["total_cost"]], color=col, s=80, marker="*", zorder=6, edgecolor="#0F172A")
    ax0.set_title("A. Đường cong Cost(τ) trên tập Validation (MLP Calibrated [4])")
    ax0.set_xlabel("Ngưỡng phân loại τ")
    ax0.set_ylabel("Tổng chi phí Cost(τ) [€]")
    ax0.set_yscale("log")
    ax0.legend(fontsize=8.6)

    ax1 = axes[1]
    labels, missed, inspect = [], [], []
    for c_val in [2.0, 5.0, 10.0]:
        for mod_name, pol, short in [
            ("MLP_Calibrated_[4]", "tau=0.50", "τ=0.50"),
            ("MLP_Calibrated_[4]", "tau_maxF1", "τ_maxF1"),
            ("MLP_Calibrated_[4]", "tau_cost_opt", "τ*_cost"),
        ]:
            r = df_r2[(df_r2["Model"] == mod_name) & (df_r2["c_inspect"] == c_val) & (df_r2["Policy"] == pol)]
            if not r.empty:
                labels.append(f"c={int(c_val)}€\n{short}")
                missed.append(float(r["missed_fraud_loss"].iloc[0]))
                inspect.append(float(r["inspection_cost"].iloc[0]))

    x = np.arange(len(labels))
    ax1.bar(x, missed, color=PALETTE["fraud"], alpha=0.85, label="Thiệt hại bỏ sót gian lận (∑ Amount_FN)")
    ax1.bar(x, inspect, bottom=missed, color=PALETTE["legit"], alpha=0.85, label="Chi phí thẩm tra (c × N_flagged)")
    totals = np.array(missed) + np.array(inspect)
    for xi, tot in zip(x, totals):
        ax1.text(xi, tot + max(totals) * 0.015, f"{tot:,.0f}€", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, max(totals) * 1.22)
    ax1.set_title("B. Đối chiếu 3 chính sách ngưỡng trên tập Test (c ∈ {2, 5, 10}€)")
    ax1.set_ylabel("Tổng chi phí nghiệp vụ (€)")
    ax1.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("Hình 6.2 – Tối ưu ngưỡng quyết định nhạy chi phí Cost(τ) và phân tích độ nhạy theo c", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig10_r3_calibration(
    cal_curves: list[dict],
    probs_uncal: np.ndarray,
    probs_cal: np.ndarray,
    out_path: str,
) -> None:
    """Hình 6.3 (Yêu cầu R3): Reliability Diagram (Weighted BCE, Undersampling, Bayes [4], Oversampling, SMOTE) & Dịch chuyển xác suất."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))

    ax0 = axes[0]
    ax0.plot([0, 1], [0, 1], "k--", linewidth=1.4, label="Hiệu chỉnh hoàn hảo (y = x)")
    style_map = {
        "Weighted_BCE (MLP)": (PALETTE["legit"], "o-"),
        "Undersampling_Uncalibrated": (PALETTE["amber"], "s--"),
        "Undersampling_Calibrated_[4]": (PALETTE["emerald"], "D-"),
        "Oversampling": (PALETTE["fraud"], "^-."),
        "SMOTE_k5": (PALETTE["violet"], "v:"),
    }
    for item in cal_curves:
        name = item["name"]
        col, fmt = style_map.get(name, (PALETTE["slate"], "o-"))
        bdf = item["bins_df"]
        valid = bdf[bdf["count"] >= 3]
        ax0.plot(
            valid["mean_pred"],
            valid["frac_pos"],
            fmt,
            color=col,
            linewidth=2.0,
            markersize=5.8,
            label=f"{name} (Brier={item['brier']:.4f}, ECE={item['ece']:.4f})",
        )
    ax0.set_title("A. Biểu đồ độ tin cậy xác suất (Reliability Diagram)")
    ax0.set_xlabel("Xác suất dự đoán trung bình trong bin")
    ax0.set_ylabel("Tần suất Gian lận thực tế")
    ax0.set_xlim(-0.02, 1.02)
    ax0.set_ylim(-0.02, 1.05)
    ax0.legend(loc="upper left", fontsize=7.5)

    ax1 = axes[1]
    bins = np.linspace(0, 1, 35)
    ax1.hist(probs_uncal, bins=bins, density=True, alpha=0.55, color=PALETTE["amber"], label=f"Trước hiệu chỉnh p_s (mean={probs_uncal.mean():.4f})")
    ax1.hist(probs_cal, bins=bins, density=True, alpha=0.65, color=PALETTE["emerald"], label=f"Sau hiệu chỉnh Bayes [4] p (mean={probs_cal.mean():.4f})")
    ax1.axvline(0.5, color=PALETTE["fraud"], linestyle="--", linewidth=1.4, label="Ngưỡng mặc định τ = 0,50")
    ax1.set_yscale("log")
    ax1.set_title("B. Dịch chuyển phân phối xác suất theo Dal Pozzolo et al. [4]")
    ax1.set_xlabel("Xác suất dự đoán P(y = 1 | x)")
    ax1.set_ylabel("Mật độ mẫu (thang log)")
    ax1.legend(fontsize=8.3)

    fig.suptitle("Hình 6.3 – So sánh các chiến lược xử lý mất cân bằng & hiệu chỉnh xác suất hậu nghiệm Bayes [4]", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig11_r4_anomaly_and_label_eff(
    spe_te: np.ndarray,
    y_test: np.ndarray,
    r4_anom_df: pd.DataFrame,
    df_lbl: pd.DataFrame,
    out_path: str,
) -> None:
    """Hình 6.4 (Yêu cầu R4): PCA SPE/Q Anomaly Detection (0% nhãn) & Đường cong hiệu quả nhãn (5 seeds mean ± std)."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0))

    ax0 = axes[0]
    spe_leg = np.log1p(spe_te[y_test == 0])
    spe_frd = np.log1p(spe_te[y_test == 1])
    bins = np.linspace(0, max(float(np.percentile(spe_frd, 99)), float(np.percentile(spe_leg, 99.5))), 45)
    ax0.hist(spe_leg, bins=bins, density=True, alpha=0.55, color=PALETTE["legit"], label="Hợp lệ (Test)")
    ax0.hist(spe_frd, bins=bins, density=True, alpha=0.68, color=PALETTE["fraud"], label="Gian lận (Test)")
    spe_row = r4_anom_df.loc[r4_anom_df["Detector"] == "PCA_SPE_Q"].iloc[0]
    spe_ap = float(spe_row["AP_PR_AUC"])
    spe_roc = float(spe_row["ROC_AUC"])
    k_opt = int(spe_row["N_Components"])
    ax0.set_title(f"A. PCA SPE/Q không nhãn (k*={k_opt} từ Val: AP={spe_ap:.4f}, ROC={spe_roc:.4f})")
    ax0.set_xlabel("log1p(SPE / Q-statistic)")
    ax0.set_ylabel("Mật độ xác suất")
    ax0.legend(fontsize=8.5)

    ax1 = axes[1]
    yerr_mlp = df_lbl["MLP_AP_Std"].to_numpy() if "MLP_AP_Std" in df_lbl.columns else None
    yerr_lr = df_lbl["LogReg_AP_Std"].to_numpy() if "LogReg_AP_Std" in df_lbl.columns else None
    ax1.errorbar(
        df_lbl["Fraud_Label_Pct"],
        df_lbl["MLP_AP"],
        yerr=yerr_mlp,
        fmt="o-",
        capsize=4,
        color=PALETTE["emerald"],
        linewidth=2.2,
        markersize=6.5,
        label="MLP NumPy (mean ± std, 5 seeds)",
    )
    if "LogReg_AP" in df_lbl.columns:
        ax1.errorbar(
            df_lbl["Fraud_Label_Pct"],
            df_lbl["LogReg_AP"],
            yerr=yerr_lr,
            fmt="s--",
            capsize=3.5,
            color=PALETTE["legit"],
            linewidth=1.8,
            markersize=5.5,
            label="Logistic GD (mean ± std, 5 seeds)",
        )
    for _, row in df_lbl.iterrows():
        ax1.annotate(
            f"{row['MLP_AP']:.3f}",
            (row["Fraud_Label_Pct"], row["MLP_AP"]),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.0,
            color=PALETTE["emerald"],
            fontweight="bold",
        )
    ax1.axhline(spe_ap, color=PALETTE["fraud"], linestyle=":", linewidth=1.8, label=f"PCA SPE/Q (0% nhãn Fraud: AP={spe_ap:.3f})")
    ax1.set_title("B. Đường cong hiệu quả nhãn (10%, 25%, 50%, 100% × 5 seeds)")
    ax1.set_xlabel("Tỉ lệ nhãn Gian lận giữ lại trong tập Train (%)")
    ax1.set_ylabel("AP (PR-AUC) trên tập Test")
    ax1.set_xticks(df_lbl["Fraud_Label_Pct"].tolist())
    ax1.set_ylim(max(0.0, spe_ap - 0.10), 0.94)
    ax1.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Hình 6.4 – Phát hiện bất thường không giám sát bằng PCA & khảo sát khan hiếm nhãn đa hạt giống", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)


def plot_fig12_b8_robustness(
    df_ci: pd.DataFrame,
    df_psi: pd.DataFrame,
    df_err: pd.DataFrame,
    out_path: str,
) -> None:
    """Hình 6.5 (Khối B9): Bootstrap 95% CI (1.000 lần), Trôi dữ liệu PSI & Phân tích 10 mẫu lỗi theo nhóm."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.2))

    ax0 = axes[0]
    y_pos = np.arange(len(df_ci))
    h = 0.30
    ap_err_low = df_ci["AP_mean"] - df_ci["AP_ci_low"]
    ap_err_high = df_ci["AP_ci_high"] - df_ci["AP_mean"]
    roc_err_low = df_ci["ROC_mean"] - df_ci["ROC_ci_low"]
    roc_err_high = df_ci["ROC_ci_high"] - df_ci["ROC_mean"]

    ax0.barh(y_pos + h / 2, df_ci["AP_mean"], height=h, xerr=[ap_err_low, ap_err_high], capsize=3.5, color=PALETTE["emerald"], alpha=0.88, label="AP (PR-AUC) 95% CI")
    ax0.barh(y_pos - h / 2, df_ci["ROC_mean"], height=h, xerr=[roc_err_low, roc_err_high], capsize=3.5, color=PALETTE["legit"], alpha=0.88, label="ROC-AUC 95% CI")
    for yp, row in zip(y_pos, df_ci.itertuples()):
        ax0.text(row.AP_ci_high + 0.01, yp + h / 2, f"{row.AP_mean:.3f} [{row.AP_ci_low:.3f}, {row.AP_ci_high:.3f}]", va="center", fontsize=7.2)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(df_ci["Model"], fontsize=8.2)
    ax0.set_xlim(0.0, 1.38)
    ax0.set_title("A. Khoảng tin cậy Bootstrap 95% (1.000 lần)")
    ax0.set_xlabel("Giá trị độ đo trên tập Test")
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.9)

    ax1 = axes[1]
    df_psi_plot = df_psi[df_psi["Feature"] != "Time"].sort_values("PSI_Train_vs_Test", ascending=True)
    psi_cols = [
        PALETTE["fraud"] if v >= 0.25 else PALETTE["amber"] if v >= 0.10 else PALETTE["emerald"]
        for v in df_psi_plot["PSI_Train_vs_Test"]
    ]
    bars = ax1.barh(df_psi_plot["Feature"], df_psi_plot["PSI_Train_vs_Test"], color=psi_cols, alpha=0.88)
    ax1.axvline(0.10, color=PALETTE["amber"], linestyle="--", linewidth=1.3, label="Biến động nhẹ (0,10)")
    ax1.axvline(0.25, color=PALETTE["fraud"], linestyle="--", linewidth=1.3, label="Trôi rõ rệt (0,25)")
    for b, v in zip(bars, df_psi_plot["PSI_Train_vs_Test"]):
        ax1.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.7)
    ax1.set_xlim(0, max(df_psi_plot["PSI_Train_vs_Test"].max() * 1.22, 0.35))
    ax1.set_title("B. Chỉ số ổn định quần thể PSI (Train → Test)")
    ax1.set_xlabel("Population Stability Index (PSI)")
    ax1.legend(loc="lower right", fontsize=7.9)

    ax2 = axes[2]
    fp_df = df_err[df_err["Error_Type"] == "FP"].reset_index(drop=True)
    fn_df = df_err[df_err["Error_Type"] == "FN"].reset_index(drop=True)
    if not fp_df.empty:
        ax2.scatter(np.log10(fp_df["Amount"] + 1), fp_df["Mahal_V_dist"], s=95, color=PALETTE["amber"], marker="X", edgecolor="#0F172A", label="5 False Positive (G1–G2: Báo nhầm)")
        fp_offsets = [(8, -8), (8, 4), (8, -10), (-36, 6), (8, 8)]
        for k_i, (_, r) in enumerate(fp_df.iterrows()):
            ox, oy = fp_offsets[k_i % len(fp_offsets)]
            ax2.annotate(f"#{int(r['Test_Index'])}", (np.log10(r["Amount"] + 1), r["Mahal_V_dist"]), xytext=(ox, oy), textcoords="offset points", fontsize=7.5)
    if not fn_df.empty:
        ax2.scatter(np.log10(fn_df["Amount"] + 1), fn_df["Mahal_V_dist"], s=95, color=PALETTE["fraud"], marker="o", edgecolor="#0F172A", label="5 False Negative (G3–G4: Bỏ sót)")
        fn_offsets = [(-12, -12), (8, 5), (8, -10), (8, 6), (-36, 5)]
        for k_i, (_, r) in enumerate(fn_df.iterrows()):
            ox, oy = fn_offsets[k_i % len(fn_offsets)]
            ax2.annotate(f"#{int(r['Test_Index'])}", (np.log10(r["Amount"] + 1), r["Mahal_V_dist"]), xytext=(ox, oy), textcoords="offset points", fontsize=7.5)
    ax2.set_xlim(-0.2, 3.5)
    ax2.set_title("C. Không gian 10 mẫu lỗi điển hình (G1–G4)")
    ax2.set_xlabel("log10(Amount + 1)")
    ax2.set_ylabel("Khoảng cách Mahalanobis (V1..V28)")
    ax2.legend(loc="upper right", fontsize=7.9)

    fig.suptitle("Hình 6.5 – Khoảng tin cậy Bootstrap 95%, giám sát trôi phân phối PSI & chẩn đoán 10 mẫu lỗi trên tập Test", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save_fig(fig, out_path)
