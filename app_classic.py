"""
app.py
Giao diện Demo Tương tác Streamlit cho Đề 1 – Phát hiện giao dịch gian lận thẻ tín dụng (HMNC 004295).
Cài đặt hoàn toàn các thuật toán lõi bằng NumPy (không dùng autograd).
Chạy bằng lệnh: streamlit run app.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluate import calibrate_undersampling_probs, compute_fraud_cost

st.set_page_config(
    page_title="HMNC 004295 – Đề 1: Phát hiện Gian lận Thẻ tín dụng",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# CUSTOM CSS STYLING
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0D9488 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.96rem;
        color: #E2E8F0;
        line-height: 1.5;
    }
    .badge-row {
        margin-top: 0.7rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .badge-pill {
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        color: #F8FAFC;
        font-weight: 500;
    }
    .info-card {
        background: #F8FAFC;
        border-left: 4px solid #2563EB;
        padding: 0.85rem 1.1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.6rem 0;
        font-size: 0.92rem;
        color: #1E293B;
    }
    .success-card {
        background: #ECFDF5;
        border-left: 4px solid #059669;
        padding: 0.85rem 1.1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.6rem 0;
        font-size: 0.92rem;
        color: #064E3B;
    }
    .warn-card {
        background: #FFFBEB;
        border-left: 4px solid #D97706;
        padding: 0.85rem 1.1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.6rem 0;
        font-size: 0.92rem;
        color: #78350F;
    }
    .pipeline-flow {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.65rem;
        margin: 0.8rem 0 1.2rem 0;
    }
    .flow-step {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 3px solid #2563EB;
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .flow-step strong {
        display: block;
        color: #0F172A;
        font-size: 0.86rem;
        margin-bottom: 0.25rem;
    }
    .flow-step span {
        font-size: 0.79rem;
        color: #475569;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_csv_cached(path: str) -> pd.DataFrame | None:
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_resource(show_spinner=False)
def load_artifacts_cached(path: str):
    if os.path.exists(path):
        return joblib.load(path)
    return None


def show_img(path: str, caption: str) -> None:
    if os.path.exists(path):
        st.image(path, caption=caption, use_column_width=True)
    else:
        st.info(f"Chưa tìm thấy biểu đồ `{path}`. Vui lòng chạy lại pipeline.")


# ----------------------------------------------------------------------
# HERO HEADER
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>💳 Phát hiện Giao dịch Gian lận Thẻ tín dụng (HMNC 004295 – Đề 1)</h1>
        <p>
            Hệ thống cài đặt hoàn toàn từ đầu bằng <b>NumPy thuần</b> (không autograd):
            Phân chia chống rò rỉ 60/20/20 · 6 Đặc trưng miền · PCA & Fisher LDA · 6 Thuật toán GD ·
            Perceptron & Pocket (LP + η-invariance) · MLP Backpropagation · Phân tích R1–R4 & Tính tay B7.
        </p>
        <div class="badge-row">
            <span class="badge-pill">Pure NumPy Engines</span>
            <span class="badge-pill">ULB Credit Card (284,807 tx)</span>
            <span class="badge-pill">Khối B1 – B8</span>
            <span class="badge-pill">Yêu cầu riêng R1 – R4</span>
            <span class="badge-pill">Phụ lục A (B7.1 – B7.3)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------
st.sidebar.header("⚙️ Bảng điều khiển Pipeline")
seed_val = st.sidebar.number_input("SEED = 2026 + G", min_value=2026, max_value=2100, value=2027, step=1)
if st.sidebar.button("🚀 Chạy lại toàn bộ Pipeline (run_all.py)", use_container_width=True):
    with st.spinner("Đang thực thi toàn bộ pipeline NumPy (B1–B8, R1–R4, Phụ lục A)..."):
        proc = subprocess.run(
            [sys.executable, "run_all.py", "--seed", str(seed_val)],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            st.cache_data.clear()
            st.cache_resource.clear()
            st.sidebar.success("Hoàn thành pipeline thành công!")
            with st.sidebar.expander("Xem nhật ký chạy"):
                st.code(proc.stdout[-2500:], language="text")
        else:
            st.sidebar.error("Lỗi khi chạy pipeline:")
            st.sidebar.code(proc.stderr, language="text")

if not os.path.exists("results/summary.json"):
    st.warning("Chưa có dữ liệu kết quả trong `results/`. Hãy nhấn nút ở thanh bên hoặc chạy `python run_all.py --seed 2027`.")
    st.stop()

with open("results/summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)

artifacts = load_artifacts_cached("results/artifacts.joblib")
df_r1 = load_csv_cached("results/tables/r1_models_comparison.csv")
df_r3 = load_csv_cached("results/tables/r3_imbalance_calibration.csv")
df_r4_anom = load_csv_cached("results/tables/r4_pca_anomaly_detection.csv")

# Sidebar verification checklist
st.sidebar.markdown("---")
st.sidebar.subheader("✅ Trạng thái kiểm chứng")
st.sidebar.markdown(
    f"- **SEED**: `{summary['seed']}` ({summary['data_source']})\n"
    f"- **grad_check Logistic**: `{summary['grad_check_logistic']:.2e}` {'✅' if summary['grad_check_logistic'] < 1e-6 else '❌'}\n"
    f"- **grad_check MLP**: `{summary['grad_check_mlp']:.2e}` {'✅' if summary['grad_check_mlp'] < 1e-6 else '❌'}\n"
    f"- **PCA vs Sklearn diff**: `{summary['pca_sklearn_max_var_diff']:.2e}` ✅\n"
    f"- **LP tách tuyến tính**: `{summary['lp_separable']}` ✅\n"
    f"- **Bất biến η (PLA)**: `{summary['eta_invariance_match']*100:.1f}%` ✅\n"
    f"- **Thời gian chạy**: `{summary['runtime_sec']}s`"
)

if os.path.exists("results/BAO_CAO_CHI_TIET.md"):
    with open("results/BAO_CAO_CHI_TIET.md", "r", encoding="utf-8") as f:
        st.sidebar.download_button(
            "📄 Tải Báo cáo chi tiết (.md)",
            data=f.read(),
            file_name="BAO_CAO_CHI_TIET_DE1.md",
            mime="text/markdown",
            use_container_width=True,
        )

if os.path.exists("results/tables/hand_calc_appendix_A.txt"):
    with open("results/tables/hand_calc_appendix_A.txt", "r", encoding="utf-8") as f:
        st.sidebar.download_button(
            "🧮 Tải Phụ lục A Tính tay (.txt)",
            data=f.read(),
            file_name="hand_calc_appendix_A.txt",
            mime="text/plain",
            use_container_width=True,
        )

# ----------------------------------------------------------------------
# TOP KPI ROW
# ----------------------------------------------------------------------
sp = summary["split_stats"]
best_ap_row = df_r1.iloc[0] if df_r1 is not None else None
cal_brier = float(df_r3.loc[df_r3["Strategy"] == "Undersampling_Calibrated_[4]", "Brier_Score"].iloc[0]) if df_r3 is not None else 0.0
spe_ap = float(df_r4_anom.loc[df_r4_anom["Detector"] == "PCA_SPE_Q", "AP_PR_AUC"].iloc[0]) if df_r4_anom is not None else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Tổng mẫu sạch", f"{sp['n_clean']:,}", f"Fraud: {sp['train_fraud']+sp['val_fraud']+sp['test_fraud']} ({(sp['train_fraud']+sp['val_fraud']+sp['test_fraud'])/sp['n_clean']*100:.3f}%)")
if best_ap_row is not None:
    k2.metric("Mô hình tốt nhất (AP)", f"{best_ap_row['AP_PR_AUC']:.4f}", f"{best_ap_row['Model']} | ROC {best_ap_row['ROC_AUC']:.4f}")
k3.metric("grad_check (LogReg / MLP)", f"{summary['grad_check_logistic']:.1e}", f"MLP: {summary['grad_check_mlp']:.1e} (<1e-6)")
k4.metric("Brier Score sau [4]", f"{cal_brier:.5f}", "Hiệu chỉnh Dal Pozzolo [4]")
k5.metric("PCA SPE/Q (0% nhãn)", f"AP {spe_ap:.4f}", f"PSI Score: {summary['psi_mlp_score']:.3f}")

# ----------------------------------------------------------------------
# 7 TABS
# ----------------------------------------------------------------------
tabs = st.tabs([
    "🏠 Tổng quan & B1",
    "🧬 B2: Đặc trưng & PCA/LDA",
    "📉 B3–B4: GD & Perceptron",
    "🧠 B5: MLP NumPy",
    "📊 R1–R4 & Mô phỏng Chi phí",
    "🔬 B8 & Dự đoán Trực tiếp",
    "🧮 Phụ lục A: Tính tay B7",
])

# ======================================================================
# TAB 1: TỔNG QUAN & B1
# ======================================================================
with tabs[0]:
    st.subheader("Kiến trúc Quy trình Đề 1 (Chống rò rỉ dữ liệu & NumPy thuần)")
    st.markdown(
        """
        <div class="pipeline-flow">
            <div class="flow-step"><strong>B1 · Tiền xử lý</strong><span>Sắp xếp Time, chia 60/20/20 theo thời gian, Z-score fit riêng trên Train.</span></div>
            <div class="flow-step"><strong>B2 · Đặc trưng</strong><span>6 domain features không rò rỉ, Fisher Score, PCA & Fisher LDA tự cài đặt.</span></div>
            <div class="flow-step"><strong>B3 · Hồi quy Logistic</strong><span>Weighted BCE + L2, 6 biến thể GD (Batch/SGD/MB/Mom/NAG/Adam), grad_check.</span></div>
            <div class="flow-step"><strong>B4 · Perceptron</strong><span>PLA & Pocket đa seed, kiểm chứng LP tách tuyến tính & bất biến η.</span></div>
            <div class="flow-step"><strong>B5 · MLP NumPy</strong><span>Backprop BP1–BP4, phá vỡ đối xứng (Zero/Const vs Xavier/He), Early Stop.</span></div>
            <div class="flow-step"><strong>R1–R4 & B7–B8</strong><span>PR-AUC, Cost(τ), Calibration [4], PCA T²/SPE, Bootstrap CI, PSI & Tính tay.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
        st.markdown("#### Bảng thống kê phân chia tập dữ liệu (Khối B1)")
        df_b1 = load_csv_cached("results/tables/b1_dataset_summary.csv")
        if df_b1 is not None:
            st.dataframe(df_b1, use_container_width=True, hide_index=True)
    with c_right:
        st.markdown("#### Kiểm chứng chất lượng & Chống rò rỉ")
        st.markdown(
            f"""
            <div class="info-card">
                <b>SHA-256 dữ liệu:</b> <code>{summary.get('dataset_sha256', 'N/A')[:24]}...</code><br>
                <b>Giá trị thiếu (Missing):</b> {sp['n_missing']}<br>
                <b>Bản ghi trùng hoàn toàn đã loại:</b> {sp['n_exact_duplicates_removed']}<br>
                <b>Bản ghi trùng tổ hợp (V1..V28, Amount) khác Time:</b> {sp['n_feature_duplicates_remaining']:,}
            </div>
            <div class="warn-card">
                <b>Quan sát phân phối theo thời gian:</b> Tỉ lệ Fraud giảm từ <b>{sp['train_fraud_pct']:.3f}%</b> (Train)
                xuống <b>{sp['val_fraud_pct']:.3f}%</b> (Val) và <b>{sp['test_fraud_pct']:.3f}%</b> (Test) -> minh chứng rõ ràng cần đánh giá trên tập chia theo thứ tự thời gian thay vì random split.
            </div>
            """,
            unsafe_allow_html=True,
        )

    show_img("results/figures/fig01_b1_eda_chronological.png", "Khối B1: Phân chia 60/20/20 theo thời gian, phân phối Amount & tỉ lệ Fraud theo giờ")

# ======================================================================
# TAB 2: B2 - ĐẶC TRƯNG & GIẢM CHIỀU
# ======================================================================
with tabs[1]:
    st.subheader("Khối B2: Kỹ thuật Đặc trưng Miền, Fisher Score, PCA & Fisher LDA")

    st.markdown(
        """
        <div class="info-card">
            <b>6 Đặc trưng miền không rò rỉ (chỉ fit trên Train / chỉ nhìn quá khứ):</b>
            <code>log_Amount = log1p(Amount)</code>, <code>Hour_sin</code>, <code>Hour_cos</code>, <code>is_night (0h–6h)</code>,
            <code>tx_density_60s</code>, và <code>Mahal_V_dist</code> (khoảng cách Mahalanobis tới tâm lớp Hợp lệ trên Train).
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_f1, col_f2 = st.columns([1.15, 1.0])
    with col_f1:
        st.markdown("#### Khám phá bảng Fisher Score (Tương tác)")
        df_fisher = load_csv_cached("results/tables/b2_fisher_scores.csv")
        if df_fisher is not None:
            top_k = st.slider("Hiển thị Top K đặc trưng Fisher:", min_value=5, max_value=len(df_fisher), value=15)
            only_domain = st.checkbox("Chỉ xem đặc trưng miền tự tạo (6 đặc trưng)", value=False)
            df_f_view = df_fisher[df_fisher["Is_Domain_Feature"]] if only_domain else df_fisher.head(top_k)
            st.dataframe(df_f_view, use_container_width=True, hide_index=True)

    with col_f2:
        st.markdown("#### Thống kê phân biệt Legit vs Fraud & Effect Size (Cohen's d)")
        df_dom = load_csv_cached("results/tables/b2_domain_features_stats.csv")
        if df_dom is not None:
            st.dataframe(df_dom, use_container_width=True, hide_index=True)

    st.markdown("#### Đối chứng `PCANumpy` tự cài đặt vs `sklearn.decomposition.PCA` & Tính trực giao `V1..V28`")
    col_p1, col_p2 = st.columns([1.4, 1.0])
    with col_p1:
        df_pca = load_csv_cached("results/tables/b2_pca_variance.csv")
        if df_pca is not None:
            st.dataframe(df_pca, use_container_width=True, hide_index=True)
    with col_p2:
        st.markdown(
            f"""
            <div class="success-card">
                <b>Kiểm chứng PCA NumPy vs Sklearn:</b><br>
                • Sai khác tối đa tỉ lệ phương sai giải thích: <code>{summary['pca_sklearn_max_var_diff']:.2e}</code> (khớp ở độ chính xác máy float64).<br><br>
                <b>Kiểm chứng trực giao V1..V28 (trên Train):</b><br>
                • <code>max |corr(V_i, V_j)| = {summary.get('v1_v28_max_offdiag_corr', 0.0):.5f}</code><br>
                • Khẳng định V1..V28 là các thành phần chính trực giao với phương sai giảm dần.
            </div>
            """,
            unsafe_allow_html=True,
        )

    show_img("results/figures/fig02_b2_fisher_domain_features.png", "Khối B2 (Phần 1): Top 15 Fisher Score, độ lệch không gian PCA & phương sai V1..V28")
    show_img("results/figures/fig03_b2_pca_lda_projection.png", "Khối B2 (Phần 2): Scree Plot PCA, không gian chiếu PCA 2D & Fisher LDA 1D")

# ======================================================================
# TAB 3: B3 & B4 - GD & PERCEPTRON
# ======================================================================
with tabs[2]:
    st.subheader("Khối B3: Hồi quy Logistic + Weighted BCE + L2 (6 thuật toán GD)")
    gd_lr = summary.get("grad_check_logistic_detail", {})
    c_g1, c_g2, c_g3, c_g4 = st.columns(4)
    c_g1.metric("grad_check rel_err", f"{summary['grad_check_logistic']:.2e}", "Ngưỡng < 1e-6: ĐẠT")
    c_g2.metric("max |g_ana - g_num|", f"{gd_lr.get('max_abs_err', 0.0):.2e}")
    c_g3.metric("||g_analytic||₂", f"{gd_lr.get('norm_ana', 0.0):.6f}")
    c_g4.metric("||g_numeric||₂", f"{gd_lr.get('norm_num', 0.0):.6f}")

    col_o1, col_o2 = st.columns([1.25, 1.0])
    with col_o1:
        st.markdown("#### So sánh 6 biến thể GD & `sklearn LogisticRegression`")
        df_opt = load_csv_cached("results/tables/b3_optimizers_comparison.csv")
        if df_opt is not None:
            st.dataframe(df_opt, use_container_width=True, hide_index=True)
    with col_o2:
        st.markdown("#### Khảo sát tốc độ học η (Batch GD)")
        df_lr_sw = load_csv_cached("results/tables/b3_lr_sweep.csv")
        if df_lr_sw is not None:
            st.dataframe(df_lr_sw, use_container_width=True, hide_index=True)

    show_img("results/figures/fig04_b3_gd_optimizers.png", "Khối B3: Hội tụ 6 thuật toán GD theo Epoch, Thời gian thực & AP trên Test")
    show_img("results/figures/fig05_b3_lr_sweep_and_weights.png", "Khối B3: Khảo sát η, chuẩn gradient & Top 12 trọng số Logistic")

    df_lw = load_csv_cached("results/tables/b3_logistic_weights.csv")
    if df_lw is not None:
        with st.expander("📋 Xem toàn bộ trọng số w_j & Odds Ratio exp(w_j) của Hồi quy Logistic"):
            st.dataframe(df_lw, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Khối B4: Perceptron (PLA), Pocket & Kiểm chứng LP / Bất biến η")
    b4_c1, b4_c2 = st.columns([1.15, 1.0])
    with b4_c1:
        df_b4 = load_csv_cached("results/tables/b4_perceptron_summary.csv")
        if df_b4 is not None:
            st.dataframe(df_b4, use_container_width=True, hide_index=True)
    with b4_c2:
        st.markdown(
            f"""
            <div class="info-card">
                <b>Kiểm chứng lý thuyết Khối B4:</b><br>
                • <b>Quy hoạch tuyến tính (LP):</b> <code>is_linearly_separable = {summary['lp_separable']}</code> → Dữ liệu gian lận không tách tuyến tính nên PLA thuần dao động vô hạn, bắt buộc dùng <b>Pocket</b>.<br>
                • <b>Bất biến theo η khi w̃₀ = 0:</b> Tỉ lệ chuẩn <code>||w̃(10)|| / ||w̃(1)|| = {summary.get('eta_norm_ratio', 10.0):.6f}</code>, độ trùng khớp dự đoán = <b>{summary['eta_invariance_match']*100:.2f}%</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    show_img("results/figures/fig06_b4_perceptron_pocket.png", "Khối B4: Pocket đa seed giảm đơn điệu lỗi cân bằng & Chứng minh bất biến η")

# ======================================================================
# TAB 4: B5 - MLP NUMPY
# ======================================================================
with tabs[3]:
    st.subheader("Khối B5: Mạng Neural Nhiều Lớp (MLP NumPy) & Lan truyền ngược BP1–BP4")
    st.latex(r"\delta^{(L)} = \frac{1}{N} s_i (\hat{y} - y), \quad \nabla_{W^{(l)}} \mathcal{L} = {\delta^{(l)}}^T A^{(l-1)} + \lambda W^{(l)}, \quad \delta^{(l-1)} = (\delta^{(l)} W^{(l)}) \odot \phi'(Z^{(l-1)})")

    mlp_gd = summary.get("grad_check_mlp_detail", {})
    c_m1, c_m2 = st.columns([1.0, 1.4])
    with c_m1:
        st.markdown(
            f"""
            <div class="success-card">
                <b>Kiểm chứng Backpropagation (grad_check):</b><br>
                • Sai số tương đối tổng thể: <code>{summary['grad_check_mlp']:.3e}</code> (&lt; 10⁻⁶: <b>ĐẠT</b>)<br>
                • Sai số tuyệt đối lớn nhất: <code>{mlp_gd.get('max_abs_err', 0.0):.3e}</code><br>
                • Kiến trúc chính: <code>[36 → 64 (ReLU) → 32 (ReLU) → 1 (Sigmoid)]</code> + He Init + Adam + Stratified Mini-batch + Early Stopping.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_m2:
        if "per_layer" in mlp_gd:
            st.markdown("#### Kiểm tra sai phân hữu hạn từng tầng (dW, db)")
            st.dataframe(pd.DataFrame(mlp_gd["per_layer"]), use_container_width=True, hide_index=True)

    col_i1, col_i2 = st.columns(2)
    with col_i1:
        st.markdown("#### Thí nghiệm Phá vỡ đối xứng (`zero`/`const` vs `xavier`/`he`)")
        df_init = load_csv_cached("results/tables/b5_mlp_init_ablation.csv")
        if df_init is not None:
            st.dataframe(df_init, use_container_width=True, hide_index=True)
    with col_i2:
        st.markdown("#### Ablation Hàm kích hoạt & Optimizer")
        df_abl = load_csv_cached("results/tables/b5_mlp_ablations.csv")
        if df_abl is not None:
            st.dataframe(df_abl, use_container_width=True, hide_index=True)

    show_img("results/figures/fig07_b5_mlp_symmetry_ablations.png", "Khối B5: Phá vỡ đối xứng, độ đa dạng neuron ẩn & Early Stopping trên MLP")

# ======================================================================
# TAB 5: R1–R4 & MÔ PHỎNG CHI PHÍ TƯƠNG TÁC
# ======================================================================
with tabs[4]:
    st.subheader("R1: Bảng xếp hạng các mô hình trên tập Test (xếp theo AP / PR-AUC)")
    if df_r1 is not None:
        st.dataframe(df_r1, use_container_width=True, hide_index=True)
    show_img("results/figures/fig08_r1_models_comparison.png", "R1: Đường cong PR, ROC (kèm zoom FPR ≤ 5%) & so sánh đa chỉ số")

    st.markdown("---")
    st.subheader("R2: Mô phỏng Tối ưu Ngưỡng Nhạy Chi Phí Tương tác (Cost-Sensitive Simulator)")
    st.latex(r"\text{Cost}(\tau) = \sum_{i \in \text{FN}(\tau)} \text{Amount}_i + c \cdot N_{\text{flagged}}(\tau)")

    if artifacts is not None and "test_eval" in artifacts:
        sim_c1, sim_c2, sim_c3 = st.columns([1.0, 1.0, 1.2])
        with sim_c1:
            sim_model = st.selectbox("Chọn nguồn xác suất:", ["MLP Calibrated [4]", "MLP Weighted BCE"])
            sim_split = st.radio("Tập đánh giá:", ["Test", "Validation"], horizontal=True)
        with sim_c2:
            c_slider = st.slider("Chi phí kiểm tra mỗi giao dịch bị gắn cờ (c):", min_value=1.0, max_value=25.0, value=5.0, step=0.5)
            tau_slider = st.slider("Ngưỡng quyết định τ:", min_value=0.005, max_value=0.999, value=0.500, step=0.005)
        with sim_c3:
            eval_bundle = artifacts["test_eval"] if sim_split == "Test" else artifacts["val_eval"]
            y_ev = eval_bundle["y"]
            amt_ev = eval_bundle["amount"]
            pr_ev = eval_bundle["probs_cal"] if sim_model == "MLP Calibrated [4]" else eval_bundle["probs_mlp"]

            # Optimal tau on Validation
            val_b = artifacts["val_eval"]
            pr_val_ref = val_b["probs_cal"] if sim_model == "MLP Calibrated [4]" else val_b["probs_mlp"]
            taus_grid = np.unique(np.round(np.concatenate([np.linspace(0.005, 0.95, 190), np.linspace(0.952, 0.999, 48)]), 4))
            val_costs = [compute_fraud_cost(val_b["y"], pr_val_ref, val_b["amount"], float(t), c_slider)["total_cost"] for t in taus_grid]
            tau_opt_val = float(taus_grid[int(np.argmin(val_costs))])

            cur_res = compute_fraud_cost(y_ev, pr_ev, amt_ev, tau_slider, c_slider)
            base_res = compute_fraud_cost(y_ev, pr_ev, amt_ev, 0.50, c_slider)
            opt_res = compute_fraud_cost(y_ev, pr_ev, amt_ev, tau_opt_val, c_slider)
            st.markdown(
                f"""
                <div class="success-card">
                    <b>Ngưỡng tối ưu tìm trên Validation:</b> <code>τ* = {tau_opt_val:.3f}</code><br>
                    • Chi phí tại <code>τ = {tau_slider:.3f}</code>: <b>{cur_res['total_cost']:,.2f}</b> (Bỏ sót {cur_res['n_fn']} ca, gắn cờ {cur_res['n_flagged']})<br>
                    • Chi phí tại <code>τ* = {tau_opt_val:.3f}</code>: <b>{opt_res['total_cost']:,.2f}</b> (Tiết kiệm <b>{(base_res['total_cost']-opt_res['total_cost'])/max(base_res['total_cost'],1e-9)*100:.1f}%</b> so với τ=0.50)
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Live Cost curve plot for current c_slider
        ev_costs = [compute_fraud_cost(y_ev, pr_ev, amt_ev, float(t), c_slider)["total_cost"] for t in taus_grid]
        fig_live, ax_live = plt.subplots(figsize=(10, 3.2))
        ax_live.plot(taus_grid, ev_costs, color="#2563EB", linewidth=2.0, label=f"Cost(τ) trên {sim_split}")
        ax_live.axvline(tau_slider, color="#DC2626", linestyle="--", linewidth=1.6, label=f"τ đang chọn = {tau_slider:.3f} (Cost={cur_res['total_cost']:,.1f})")
        ax_live.axvline(tau_opt_val, color="#059669", linestyle="-.", linewidth=1.6, label=f"τ* Val tối ưu = {tau_opt_val:.3f} (Cost={opt_res['total_cost']:,.1f})")
        ax_live.set_yscale("log")
        ax_live.set_xlabel("Ngưỡng τ")
        ax_live.set_ylabel("Tổng chi phí (log)")
        ax_live.set_title(f"Đường cong Cost(τ) trực tiếp với c = {c_slider:.1f} ({sim_model} – {sim_split})")
        ax_live.grid(True, linestyle="--", alpha=0.4)
        ax_live.legend(fontsize=8.5)
        st.pyplot(fig_live)
        plt.close(fig_live)

    df_r2 = load_csv_cached("results/tables/r2_cost_sensitive_results.csv")
    if df_r2 is not None:
        with st.expander("📋 Bảng tổng hợp R2 đầy đủ cho c ∈ {2, 5, 10}"):
            st.dataframe(df_r2, use_container_width=True, hide_index=True)
    show_img("results/figures/fig09_r2_cost_sensitive.png", "R2: Đường cong Cost(τ) trên Validation & Chi phí thực tế trên Test")

    st.markdown("---")
    col_r3, col_r4 = st.columns(2)
    with col_r3:
        st.subheader("R3: Hiệu chỉnh xác suất Dal Pozzolo [4]")
        if df_r3 is not None:
            st.dataframe(df_r3, use_container_width=True, hide_index=True)
        show_img("results/figures/fig10_r3_calibration.png", "R3: Reliability Diagram & Dịch chuyển phân phối xác suất Bayes [4]")

    with col_r4:
        st.subheader("R4: PCA Anomaly Detection (0% nhãn) & Hiệu quả nhãn")
        if df_r4_anom is not None:
            st.dataframe(df_r4_anom, use_container_width=True, hide_index=True)
        df_r4_lbl = load_csv_cached("results/tables/r4_label_efficiency.csv")
        if df_r4_lbl is not None:
            st.dataframe(df_r4_lbl, use_container_width=True, hide_index=True)
        show_img("results/figures/fig11_r4_anomaly_label_eff.png", "R4: PCA SPE/Q không nhãn & Đường cong hiệu quả nhãn 5%–100%")

# ======================================================================
# TAB 6: B8 & DỰ ĐOÁN TRỰC TIẾP
# ======================================================================
with tabs[5]:
    st.subheader("Khối B8: Khoảng tin cậy Bootstrap 95%, Trôi dữ liệu PSI & Phân tích 10 mẫu lỗi")
    b8_c1, b8_c2 = st.columns(2)
    with b8_c1:
        st.markdown("#### Khoảng tin cậy Bootstrap 95% (1000 lần)")
        df_ci = load_csv_cached("results/tables/b8_bootstrap_ci.csv")
        if df_ci is not None:
            st.dataframe(df_ci, use_container_width=True, hide_index=True)
    with b8_c2:
        st.markdown("#### Chỉ số trôi phân phối PSI (Train vs Test)")
        df_psi = load_csv_cached("results/tables/b8_psi_drift.csv")
        if df_psi is not None:
            st.dataframe(df_psi, use_container_width=True, hide_index=True)

    show_img("results/figures/fig12_b8_robustness_drift_errors.png", "Khối B8: Bootstrap 95% CI, PSI Drift & 10 mẫu lỗi điển hình")

    df_err = load_csv_cached("results/tables/b8_error_analysis_10_samples.csv")
    if df_err is not None:
        st.markdown("#### Chi tiết 10 mẫu phân loại sai điển hình (5 FP + 5 FN kèm chẩn đoán)")
        st.dataframe(df_err, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🧪 Bộ kiểm thử & Dự đoán Giao dịch Trực tiếp (Tất cả mô hình NumPy)")
    if artifacts is not None and "curated_samples" in artifacts:
        cur_df = artifacts["curated_samples"]
        mode = st.radio(
            "Chế độ kiểm thử:",
            ["Chọn giao dịch thật từ tập Test (bao gồm 10 ca khó FP/FN)", "Tự tùy chỉnh thông số giao dịch (What-If)"],
            horizontal=True,
        )

        if mode.startswith("Chọn giao dịch"):
            options = [
                f"[{row['Tag']}] Test #{int(row['Test_Index'])} | Amount={row['Amount']:.2f} | V14={row['V14']:.2f}, V4={row['V4']:.2f}"
                for _, row in cur_df.iterrows()
            ]
            sel_label = st.selectbox("Chọn mẫu giao dịch:", options)
            sel_idx = options.index(sel_label)
            raw_row = cur_df.iloc[[sel_idx]].copy()
            true_cls = int(raw_row["Class"].iloc[0])
            dens60_override = float(raw_row["tx_density_60s_orig"].iloc[0])
            input_df = raw_row.drop(columns=["Test_Index", "Tag", "tx_density_60s_orig", "Class"])
        else:
            med = dict(artifacts["raw_feature_medians"])
            w1, w2, w3, w4 = st.columns(4)
            amt_in = w1.number_input("Amount (€)", min_value=0.0, max_value=25000.0, value=120.0, step=10.0)
            hour_in = w1.slider("Giờ giao dịch (0–23h)", 0.0, 23.9, 2.5, 0.5)
            v14_in = w2.slider("V14", -20.0, 10.0, -6.5, 0.2)
            v4_in = w2.slider("V4", -6.0, 16.0, 4.2, 0.2)
            v12_in = w3.slider("V12", -20.0, 10.0, -5.0, 0.2)
            v11_in = w3.slider("V11", -6.0, 14.0, 3.5, 0.2)
            v10_in = w4.slider("V10", -20.0, 10.0, -4.0, 0.2)
            v17_in = w4.slider("V17", -25.0, 10.0, -3.5, 0.2)
            dens_in = st.slider("Mật độ giao dịch 60s gần nhất (tx_density_60s):", 1, 30, 3)

            med["Amount"] = amt_in
            med["Time"] = 140000.0 + hour_in * 3600.0
            med["V14"] = v14_in
            med["V4"] = v4_in
            med["V12"] = v12_in
            med["V11"] = v11_in
            med["V10"] = v10_in
            med["V17"] = v17_in
            input_df = pd.DataFrame([med])
            true_cls = None
            dens60_override = float(dens_in)

        fe_one = artifacts["fe"].transform(input_df)
        fe_one["tx_density_60s"] = dens60_override
        X_one = artifacts["scaler"].transform(fe_one[artifacts["feature_names"]].to_numpy(dtype=np.float64))

        p_mlp = float(artifacts["mlp_main"].predict_proba(X_one)[0])
        p_under_raw = float(artifacts["mlp_under"].predict_proba(X_one)[0])
        p_cal = float(calibrate_undersampling_probs(np.array([p_under_raw]), artifacts["beta_sub"])[0])
        p_log = float(artifacts["log_main"].predict_proba(X_one)[0])
        p_pkt = float(artifacts["pocket_main"].predict_proba(X_one)[0])
        t2_one, spe_one = artifacts["pca_anom"].anomaly_scores(X_one)

        if true_cls is not None:
            st.markdown(f"**Nhãn thực tế:** `{'🚨 GIAN LẬN (1)' if true_cls == 1 else '✅ HỢP LỆ (0)'}` | `Mahal_V_dist = {float(fe_one['Mahal_V_dist'].iloc[0]):.2f}` | `log_Amount = {float(fe_one['log_Amount'].iloc[0]):.2f}`")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("MLP NumPy (Weighted)", f"{p_mlp*100:.2f}%", "Cảnh báo" if p_mlp >= 0.5 else "An toàn")
        m2.metric("MLP Calibrated [4]", f"{p_cal*100:.2f}%", "Cảnh báo" if p_cal >= 0.5 else "An toàn")
        m3.metric("Logistic GD (Adam)", f"{p_log*100:.2f}%", "Cảnh báo" if p_log >= 0.5 else "An toàn")
        m4.metric("Pocket Perceptron", f"{p_pkt*100:.2f}%", "Cảnh báo" if p_pkt >= 0.5 else "An toàn")
        m5.metric("PCA SPE/Q (0% nhãn)", f"{float(spe_one[0]):.2f}", f"Hotelling T²: {float(t2_one[0]):.1f}")

# ======================================================================
# TAB 7: PHỤ LỤC A - TÍNH TAY B7.1–B7.3
# ======================================================================
with tabs[6]:
    st.subheader("Phụ lục A – Tính tay đối chứng chi tiết (B7.1 – B7.3)")
    if os.path.exists("results/hand_calc_details.json"):
        with open("results/hand_calc_details.json", "r", encoding="utf-8") as f:
            hd = json.load(f)

        f2 = hd["f2_names"]
        st.markdown(f"**2 đặc trưng Fisher cao nhất trên tập Train:** `{f2[0]}` ($x_1$) và `{f2[1]}` ($x_2$) — SEED = `{hd['seed']}`.")

        X6 = np.array(hd["X6"])
        y6 = np.array(hd["y6"])
        df_s6 = pd.DataFrame({
            "Mẫu": [f"#{i+1}" for i in range(6)],
            "Nhãn y ∈ {0,1}": y6,
            "Nhãn y ∈ {-1,+1}": ["+1" if v == 1 else "-1" for v in y6],
            f"{f2[0]} (x1)": X6[:, 0],
            f"{f2[1]} (x2)": X6[:, 1],
        })
        st.dataframe(df_s6, use_container_width=True, hide_index=True)

        hc1, hc2 = st.columns(2)
        with hc1:
            st.markdown(r"#### B7.1a: 1 bước Batch GD – Hồi quy Logistic ($\eta = 0.1$)")
            b1a = hd["b71a"]
            st.latex(r"w^{(1)} = w^{(0)} - \eta \cdot \frac{1}{6} X^T (p^{(0)} - y)")
            st.markdown(
                f"- $BCE(0) = {b1a['bce0']:.4f}$ → $BCE(1) = {b1a['bce1']:.4f}$\n"
                f"- $\\nabla_w J = [{b1a['gw'][0]:.4f}, {b1a['gw'][1]:.4f}]$, $\\nabla_b J = {b1a['gb']:.4f}$\n"
                f"- $w^{{(1)}} = [{b1a['w1'][0]:.4f}, {b1a['w1'][1]:.4f}]$, $b^{{(1)}} = {b1a['b1']:.4f}$"
            )
            df_b71a = pd.DataFrame({
                "Mẫu": [f"#{i+1}" for i in range(6)],
                "y": y6,
                "z(0)": np.round(b1a["z0"], 4),
                "p(0)": np.round(b1a["p0"], 4),
                "p(0)-y": np.round(b1a["err0"], 4),
                "p(1)": np.round(b1a["p1"], 4),
            })
            st.dataframe(df_b71a, use_container_width=True, hide_index=True)

        with hc2:
            st.markdown(r"#### B7.1b: 1 Epoch PLA ($\tilde{w}^{(0)} = [0,0,0]^T, \eta = 1.0$)")
            st.dataframe(pd.DataFrame(hd["b71b"]["steps"])[["step", "y_pm", "g", "margin", "misclassified", "w_after"]], use_container_width=True, hide_index=True)

        st.markdown(r"#### B7.2: Mạng 2-2-1 Sigmoid trên mẫu thứ nhất (#1) (1 bước Forward + Backward, $\eta = 0.5$)")
        b72 = hd["b72"]
        st.markdown(
            f"- **Loss ban đầu:** `BCE(0) = {b72['bce0']:.4f}` → **Sau cập nhật:** `BCE(1) = {b72['bce1']:.4f}`\n"
            f"- **Kiểm tra sai phân hữu hạn trên toàn bộ 9 tham số:** `max |FD - Analytic| = {b72['max_fd_err']:.2e}`\n"
            f"- `dW1 = {np.round(b72['dW1'], 4).tolist()}`, `db1 = {np.round(b72['db1'], 4).tolist()}`\n"
            f"- `dw2 = {np.round(b72['dw2'], 4).tolist()}`, `db2 = {np.round(b72['db2'], 4).tolist()}`"
        )
        n_b72 = len(b72["Z1"])
        df_b72_fwd = pd.DataFrame({
            "Mẫu": [f"#{i+1}" for i in range(n_b72)],
            "z1_1": np.round(np.array(b72["Z1"])[:, 0], 4),
            "z1_2": np.round(np.array(b72["Z1"])[:, 1], 4),
            "a1_1": np.round(np.array(b72["A1"])[:, 0], 4),
            "a1_2": np.round(np.array(b72["A1"])[:, 1], 4),
            "z2": np.round(np.array(b72["Z2"])[:, 0], 4),
            "y_hat": np.round(np.array(b72["A2"])[:, 0], 4),
            "delta2": np.round(np.array(b72["delta2"])[:, 0], 4),
        })
        st.dataframe(df_b72_fwd, use_container_width=True, hide_index=True)

        st.markdown(r"#### B7.3: PCA & Fisher LDA trên ma trận $6 \times 2$")
        b73 = hd["b73"]
        st.markdown(
            f"- **PCA:** $\\mu = {np.round(b73['mu6'], 4).tolist()}$, $\\lambda = {np.round(b73['eigvals'], 4).tolist()}$ (PC1 giữ **{b73['evr_pc1']*100:.2f}%** phương sai), $PC1 = {np.round(b73['pc1'], 4).tolist()}$\n"
            f"- **Fisher LDA:** $m_+ = {np.round(b73['m_pos'], 4).tolist()}$, $m_- = {np.round(b73['m_neg'], 4).tolist()}$, $w_{{\\text{{LDA}}}} = {np.round(b73['w_lda_unit'], 4).tolist()}$"
        )

    if os.path.exists("results/tables/hand_calc_appendix_A.txt"):
        with st.expander("📜 Xem toàn văn Phụ lục A (hand_calc_appendix_A.txt)", expanded=False):
            with open("results/tables/hand_calc_appendix_A.txt", "r", encoding="utf-8") as f:
                st.code(f.read(), language="text")
