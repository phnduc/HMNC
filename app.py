"""
app.py – FraudShield AI Dashboard
Giao diện Dark Premium cho Đề 1 – Phát hiện giao dịch gian lận thẻ tín dụng (HMNC 004295).
Biểu đồ tương tác Plotly (zoom / hover), mô phỏng chi phí trực tiếp, dự đoán real-time bằng các mô hình NumPy.

Chạy:  streamlit run app.py
(Giao diện cũ được giữ tại app_classic.py)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve

from src.evaluate import calibrate_undersampling_probs, compute_calibration_metrics, compute_fraud_cost

st.set_page_config(
    page_title="FraudShield AI · HMNC 004295",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ======================================================================
# DESIGN SYSTEM
# ======================================================================
C = {
    "cyan": "#22D3EE",
    "violet": "#A78BFA",
    "pink": "#F472B6",
    "emerald": "#34D399",
    "amber": "#FBBF24",
    "red": "#F87171",
    "blue": "#60A5FA",
    "slate": "#94A3B8",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
}
COLORWAY = [C["cyan"], C["violet"], C["pink"], C["emerald"], C["amber"], C["blue"], C["red"], C["slate"]]

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"], .stMarkdown, .stText, p, span, div, label {
        font-family: 'Inter', system-ui, sans-serif;
    }
    code, pre { font-family: 'JetBrains Mono', monospace !important; }

    /* Background aurora */
    .stApp {
        background:
            radial-gradient(1200px 600px at 10% -10%, rgba(34,211,238,0.10), transparent 60%),
            radial-gradient(900px 500px at 100% 0%, rgba(167,139,250,0.12), transparent 60%),
            radial-gradient(800px 600px at 50% 110%, rgba(244,114,182,0.08), transparent 60%),
            #070B18;
    }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15,23,42,0.96) 0%, rgba(7,11,24,0.98) 100%);
        border-right: 1px solid rgba(148,163,184,0.10);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.18rem; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 0.55rem 0.8rem;
        border-radius: 10px;
        border: 1px solid transparent;
        transition: all 0.18s ease;
        width: 100%;
        cursor: pointer;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(34,211,238,0.07);
        border-color: rgba(34,211,238,0.18);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(34,211,238,0.18), rgba(167,139,250,0.10));
        border-color: rgba(34,211,238,0.35);
        box-shadow: 0 0 18px rgba(34,211,238,0.10);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p { font-size: 0.92rem; font-weight: 500; }

    .brand { display:flex; align-items:center; gap:0.7rem; margin: 0.2rem 0 1.1rem 0; }
    .brand-logo {
        width: 42px; height: 42px; border-radius: 12px;
        background: conic-gradient(from 200deg, #22D3EE, #A78BFA, #F472B6, #22D3EE);
        display:flex; align-items:center; justify-content:center; font-size: 1.3rem;
        box-shadow: 0 0 24px rgba(34,211,238,0.35);
    }
    .brand-title { font-weight: 800; font-size: 1.15rem; letter-spacing: -0.02em; color: #F8FAFC; line-height:1.1; }
    .brand-sub { font-size: 0.72rem; color: #94A3B8; letter-spacing: 0.08em; text-transform: uppercase; }

    /* Page header */
    .page-head { margin-bottom: 1.2rem; }
    .eyebrow {
        display:inline-block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase;
        color: #22D3EE; background: rgba(34,211,238,0.08); border: 1px solid rgba(34,211,238,0.25);
        padding: 0.22rem 0.6rem; border-radius: 999px; margin-bottom: 0.55rem;
    }
    .page-title {
        font-size: 2.05rem; font-weight: 800; letter-spacing: -0.03em; margin: 0; line-height: 1.15;
        background: linear-gradient(90deg, #F8FAFC 0%, #A5F3FC 45%, #C4B5FD 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .page-desc { color: #94A3B8; font-size: 0.98rem; margin-top: 0.45rem; max-width: 980px; line-height: 1.55; }

    /* Glass cards */
    .glass {
        background: linear-gradient(160deg, rgba(30,41,59,0.55) 0%, rgba(15,23,42,0.55) 100%);
        border: 1px solid rgba(148,163,184,0.12);
        border-radius: 16px; padding: 1.05rem 1.2rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
    }
    .kpi {
        position: relative; overflow: hidden;
        background: linear-gradient(160deg, rgba(30,41,59,0.65) 0%, rgba(15,23,42,0.6) 100%);
        border: 1px solid rgba(148,163,184,0.12);
        border-radius: 16px; padding: 1rem 1.1rem 0.95rem 1.1rem; height: 100%;
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .kpi:hover { transform: translateY(-2px); border-color: rgba(34,211,238,0.35); }
    .kpi::before {
        content:""; position:absolute; inset:0 0 auto 0; height: 3px;
        background: var(--accent, linear-gradient(90deg,#22D3EE,#A78BFA));
    }
    .kpi-label { font-size: 0.74rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.09em; font-weight: 600; }
    .kpi-value { font-size: 1.75rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.02em; margin-top: 0.25rem; }
    .kpi-sub { font-size: 0.8rem; color: #94A3B8; margin-top: 0.15rem; }
    .kpi-icon { position:absolute; right: 0.9rem; top: 0.8rem; font-size: 1.35rem; opacity: 0.85; }

    .section-title {
        font-size: 1.08rem; font-weight: 700; color: #F1F5F9; margin: 1.4rem 0 0.6rem 0;
        display:flex; align-items:center; gap: 0.5rem;
    }
    .section-title::before {
        content:""; width: 4px; height: 18px; border-radius: 4px;
        background: linear-gradient(180deg, #22D3EE, #A78BFA);
    }

    .chip { display:inline-block; font-size:0.75rem; font-weight:600; padding:0.18rem 0.55rem; border-radius:999px; margin: 0 0.3rem 0.3rem 0; }
    .chip-ok { color:#34D399; background: rgba(52,211,153,0.1); border:1px solid rgba(52,211,153,0.3); }
    .chip-warn { color:#FBBF24; background: rgba(251,191,36,0.1); border:1px solid rgba(251,191,36,0.3); }
    .chip-bad { color:#F87171; background: rgba(248,113,113,0.1); border:1px solid rgba(248,113,113,0.3); }
    .chip-info { color:#22D3EE; background: rgba(34,211,238,0.08); border:1px solid rgba(34,211,238,0.28); }

    .insight {
        border-left: 3px solid #22D3EE; background: rgba(34,211,238,0.05);
        padding: 0.75rem 1rem; border-radius: 0 12px 12px 0; color: #CBD5E1; font-size: 0.92rem; line-height: 1.55;
        margin: 0.4rem 0 0.8rem 0;
    }
    .insight b { color: #F8FAFC; }
    .insight.violet { border-color:#A78BFA; background: rgba(167,139,250,0.06); }
    .insight.amber { border-color:#FBBF24; background: rgba(251,191,36,0.06); }
    .insight.emerald { border-color:#34D399; background: rgba(52,211,153,0.06); }

    .flow { display:grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 0.7rem; }
    .flow-item {
        background: rgba(15,23,42,0.6); border:1px solid rgba(148,163,184,0.12); border-radius: 14px; padding: 0.85rem;
        position: relative;
    }
    .flow-num { font-family:'JetBrains Mono', monospace; font-size: 0.72rem; color:#22D3EE; font-weight:600; }
    .flow-name { font-weight: 700; color:#F1F5F9; font-size: 0.92rem; margin: 0.15rem 0 0.25rem 0; }
    .flow-desc { font-size: 0.78rem; color:#94A3B8; line-height: 1.45; }

    .verdict {
        border-radius: 18px; padding: 1.2rem 1.4rem; text-align:center; font-weight: 800; font-size: 1.35rem;
        letter-spacing: -0.01em;
    }
    .verdict.fraud { background: linear-gradient(135deg, rgba(248,113,113,0.22), rgba(244,114,182,0.12)); border:1px solid rgba(248,113,113,0.45); color:#FECACA; box-shadow: 0 0 40px rgba(248,113,113,0.18); }
    .verdict.safe { background: linear-gradient(135deg, rgba(52,211,153,0.2), rgba(34,211,238,0.1)); border:1px solid rgba(52,211,153,0.45); color:#A7F3D0; box-shadow: 0 0 40px rgba(52,211,153,0.15); }
    .verdict small { display:block; font-size: 0.82rem; font-weight: 500; color:#CBD5E1; margin-top: 0.3rem; }

    /* Streamlit widgets */
    div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid rgba(148,163,184,0.12); }
    div[data-testid="stExpander"] { border: 1px solid rgba(148,163,184,0.12) !important; border-radius: 12px !important; background: rgba(15,23,42,0.4); }
    .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(15,23,42,0.6); border-radius: 10px; padding: 0.45rem 0.95rem; border: 1px solid rgba(148,163,184,0.12);
    }
    .stTabs [aria-selected="true"] { background: rgba(34,211,238,0.12) !important; border-color: rgba(34,211,238,0.4) !important; }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px; border: 1px solid rgba(34,211,238,0.35);
        background: linear-gradient(90deg, rgba(34,211,238,0.15), rgba(167,139,250,0.15));
        color: #F8FAFC; font-weight: 600;
    }
    .stButton > button:hover, .stDownloadButton > button:hover { border-color: #22D3EE; box-shadow: 0 0 16px rgba(34,211,238,0.25); }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ======================================================================
# HELPERS
# ======================================================================
def style_fig(fig: go.Figure, height: int = 380, title: str | None = None, legend_bottom: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=C["text"], size=12),
        colorway=COLORWAY,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        title=dict(text=title, font=dict(size=15, color="#F1F5F9"), x=0.01) if title else None,
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#22D3EE", font=dict(family="Inter", color="#F8FAFC")),
        legend=dict(
            bgcolor="rgba(15,23,42,0.6)", bordercolor="rgba(148,163,184,0.15)", borderwidth=1,
            orientation="h" if legend_bottom else "v",
            y=-0.18 if legend_bottom else 1, x=0 if legend_bottom else 1.0,
            xanchor="left" if legend_bottom else "right", yanchor="top",
            font=dict(size=11),
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.18)", linecolor="rgba(148,163,184,0.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.18)", linecolor="rgba(148,163,184,0.2)")
    return fig


def plot(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def page_header(eyebrow: str, title: str, desc: str) -> None:
    st.markdown(
        f"""<div class="page-head"><span class="eyebrow">{eyebrow}</span>
        <h1 class="page-title">{title}</h1><div class="page-desc">{desc}</div></div>""",
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "", icon: str = "", accent: str | None = None) -> None:
    acc = f"--accent:{accent};" if accent else ""
    col.markdown(
        f"""<div class="kpi" style="{acc}"><div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


def insight(html: str, tone: str = "") -> None:
    st.markdown(f'<div class="insight {tone}">{html}</div>', unsafe_allow_html=True)


def table(df: pd.DataFrame | None, height: int | None = None, fmt: str = "{:.4f}") -> None:
    if df is None:
        st.info("Chưa có dữ liệu. Hãy chạy lại pipeline.")
        return
    num_cols = df.select_dtypes(include=["float", "float64", "float32"]).columns
    styled = df.style.format({c: fmt for c in num_cols}, na_rep="—")
    kwargs = {"use_container_width": True, "hide_index": True}
    if height:
        kwargs["height"] = height
    st.dataframe(styled, **kwargs)


def report_figure(path: str, caption: str) -> None:
    if os.path.exists(path):
        with st.expander(f"🖼️ Biểu đồ báo cáo (PNG): {caption}"):
            st.image(path, use_column_width=True)


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame | None:
    p = f"results/tables/{name}"
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict | None:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_resource(show_spinner=False)
def load_artifacts():
    p = "results/artifacts.joblib"
    return joblib.load(p) if os.path.exists(p) else None


@st.cache_data(show_spinner=False)
def cost_sweep(y: np.ndarray, p: np.ndarray, amt: np.ndarray, c: float) -> pd.DataFrame:
    taus = np.unique(np.round(np.concatenate([np.linspace(0.005, 0.95, 190), np.linspace(0.952, 0.999, 48)]), 4))
    return pd.DataFrame([compute_fraud_cost(y, p, amt, float(t), c) for t in taus])


# ======================================================================
# SIDEBAR
# ======================================================================
PAGES = [
    "🏠  Tổng quan",
    "🗂️  B1 · Dữ liệu & Chia tập",
    "🧬  B2 · Đặc trưng & PCA/LDA",
    "📉  B3–B4 · GD & Perceptron",
    "🧠  B5 · Mạng MLP NumPy",
    "🏆  R1 · So sánh mô hình",
    "💰  R2–R3 · Chi phí & Hiệu chỉnh",
    "🔍  R4–B8 · Bất thường & Tin cậy",
    "⚡  Dự đoán trực tiếp",
    "🧮  Phụ lục A · Tính tay",
]

with st.sidebar:
    st.markdown(
        """<div class="brand"><div class="brand-logo">🛡️</div>
        <div><div class="brand-title">FraudShield AI</div><div class="brand-sub">HMNC 004295 · Đề 1</div></div></div>""",
        unsafe_allow_html=True,
    )
    page = st.radio("Điều hướng", PAGES, label_visibility="collapsed")

    st.markdown("<hr style='border-color:rgba(148,163,184,0.12); margin:1rem 0;'>", unsafe_allow_html=True)
    with st.expander("⚙️ Chạy lại Pipeline"):
        seed_val = st.number_input("SEED = 2026 + G", min_value=2026, max_value=2100, value=2027, step=1)
        if st.button("🚀 Chạy run_all.py", use_container_width=True):
            with st.spinner("Đang huấn luyện toàn bộ mô hình NumPy (~3 phút)..."):
                proc = subprocess.run([sys.executable, "run_all.py", "--seed", str(seed_val)], capture_output=True, text=True)
            if proc.returncode == 0:
                st.cache_data.clear()
                st.cache_resource.clear()
                st.success("Hoàn thành! Đang tải lại...")
                st.rerun()
            else:
                st.error("Lỗi khi chạy pipeline")
                st.code(proc.stderr[-2000:], language="text")

summary = load_json("results/summary.json")
if summary is None:
    page_header("Chưa có dữ liệu", "Chưa có kết quả thực nghiệm", "Hãy mở mục <b>⚙️ Chạy lại Pipeline</b> ở thanh bên hoặc chạy <code>python run_all.py --seed 2027</code>.")
    st.stop()

art = load_artifacts()
sp = summary["split_stats"]
df_r1 = load_csv("r1_models_comparison.csv")
df_r3 = load_csv("r3_imbalance_calibration.csv")
df_r4a = load_csv("r4_pca_anomaly_detection.csv")

with st.sidebar:
    ok = lambda v: "chip-ok" if v else "chip-bad"
    st.markdown(
        f"""<div class="glass" style="padding:0.85rem 0.95rem;">
        <div class="kpi-label" style="margin-bottom:0.5rem;">Trạng thái kiểm chứng</div>
        <span class="chip {ok(summary['grad_check_logistic'] < 1e-6)}">grad LogReg {summary['grad_check_logistic']:.0e}</span>
        <span class="chip {ok(summary['grad_check_mlp'] < 1e-6)}">grad MLP {summary['grad_check_mlp']:.0e}</span>
        <span class="chip chip-ok">PCA Δ {summary['pca_sklearn_max_var_diff']:.0e}</span>
        <span class="chip chip-info">LP tách: {summary['lp_separable']}</span>
        <span class="chip chip-ok">η-invariance {summary['eta_invariance_match']*100:.0f}%</span>
        <div class="kpi-sub" style="margin-top:0.4rem;">SEED <b>{summary['seed']}</b> · {summary['runtime_sec']}s · {summary['data_source']}</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.write("")
    if os.path.exists("results/BAO_CAO_CHI_TIET.md"):
        with open("results/BAO_CAO_CHI_TIET.md", "r", encoding="utf-8") as f:
            st.download_button("📄 Tải báo cáo (.md)", f.read(), "BAO_CAO_CHI_TIET_DE1.md", "text/markdown", use_container_width=True)


# ======================================================================
# PAGE: TỔNG QUAN
# ======================================================================
if page == PAGES[0]:
    page_header(
        "Credit Card Fraud Detection · ULB",
        "Hệ thống phát hiện gian lận thẻ tín dụng",
        "Toàn bộ thuật toán lõi được cài đặt từ đầu bằng <b>NumPy thuần</b> (không autograd): PCA, Fisher LDA, "
        "6 biến thể Gradient Descent, Perceptron/Pocket, MLP Backprop — kèm phân tích chi phí, hiệu chỉnh xác suất và độ tin cậy.",
    )

    best = df_r1.iloc[0]
    n_fraud = sp["train_fraud"] + sp["val_fraud"] + sp["test_fraud"]
    cal_row = df_r3[df_r3["Strategy"] == "Undersampling_Calibrated_[4]"].iloc[0]
    spe_ap = float(df_r4a.loc[df_r4a["Detector"] == "PCA_SPE_Q", "AP_PR_AUC"].iloc[0])
    ci = summary["bootstrap_ci_mlp"]

    k = st.columns(5)
    kpi(k[0], "Giao dịch", f"{sp['n_clean']:,}", f"{n_fraud} gian lận · {n_fraud/sp['n_clean']*100:.3f}%", "💳")
    kpi(k[1], "Best AP (PR-AUC)", f"{best['AP_PR_AUC']:.4f}", best["Model"], "🏆", "linear-gradient(90deg,#34D399,#22D3EE)")
    kpi(k[2], "Precision @ top 0.1%", f"{best['P@0.1%']*100:.1f}%", f"Recall@0.5%: {best['R@0.5%']*100:.1f}%", "🎯", "linear-gradient(90deg,#A78BFA,#F472B6)")
    kpi(k[3], "Brier sau hiệu chỉnh", f"{cal_row['Brier_Score']:.5f}", f"ECE {cal_row['ECE']:.5f} · Dal Pozzolo [4]", "📐", "linear-gradient(90deg,#FBBF24,#F472B6)")
    kpi(k[4], "PCA SPE (0% nhãn)", f"AP {spe_ap:.3f}", f"Bootstrap AP MLP [{ci['AP_ci_low']:.2f}, {ci['AP_ci_high']:.2f}]", "🔍", "linear-gradient(90deg,#60A5FA,#A78BFA)")

    section("Kiến trúc quy trình")
    st.markdown(
        """<div class="flow">
        <div class="flow-item"><div class="flow-num">01 · B1</div><div class="flow-name">Tiền xử lý</div><div class="flow-desc">Sắp xếp theo Time, chia 60/20/20 không xáo trộn, Z-score fit trên Train.</div></div>
        <div class="flow-item"><div class="flow-num">02 · B2</div><div class="flow-name">Đặc trưng</div><div class="flow-desc">6 domain features, Fisher Score, PCA & Fisher LDA tự cài đặt.</div></div>
        <div class="flow-item"><div class="flow-num">03 · B3</div><div class="flow-name">Logistic + GD</div><div class="flow-desc">Weighted BCE + L2 với Batch/SGD/Mini-batch/Momentum/NAG/Adam.</div></div>
        <div class="flow-item"><div class="flow-num">04 · B4</div><div class="flow-name">Perceptron</div><div class="flow-desc">PLA & Pocket, kiểm chứng LP tách tuyến tính, bất biến η.</div></div>
        <div class="flow-item"><div class="flow-num">05 · B5</div><div class="flow-name">MLP NumPy</div><div class="flow-desc">Backprop BP1–BP4, He/Xavier, Adam, Early Stopping.</div></div>
        <div class="flow-item"><div class="flow-num">06 · R1–R4</div><div class="flow-name">Đánh giá</div><div class="flow-desc">PR-AUC, Cost(τ), Calibration [4], PCA T²/SPE, hiệu quả nhãn.</div></div>
        <div class="flow-item"><div class="flow-num">07 · B7–B8</div><div class="flow-name">Kiểm chứng</div><div class="flow-desc">Tính tay 6 mẫu, Bootstrap CI, PSI drift, phân tích lỗi.</div></div>
        </div>""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.35, 1])
    with c1:
        section("Bảng xếp hạng mô hình (AP / PR-AUC trên Test)")
        d = df_r1.sort_values("AP_PR_AUC")
        colors = [C["emerald"] if i == len(d) - 1 else (C["cyan"] if v > 0.7 else C["slate"]) for i, v in enumerate(d["AP_PR_AUC"])]
        fig = go.Figure(go.Bar(
            x=d["AP_PR_AUC"], y=d["Model"], orientation="h", marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.4f}" for v in d["AP_PR_AUC"]], textposition="outside",
            customdata=np.stack([d["ROC_AUC"], d["P@0.1%"], d["R@0.5%"]], axis=1),
            hovertemplate="<b>%{y}</b><br>AP=%{x:.4f}<br>ROC=%{customdata[0]:.4f}<br>P@0.1%%=%{customdata[1]:.3f}<br>R@0.5%%=%{customdata[2]:.3f}<extra></extra>",
        ))
        fig.update_xaxes(range=[0, 1.0], title="AP (PR-AUC)")
        plot(style_fig(fig, 400))
    with c2:
        section("Đường cong Precision–Recall (live)")
        if art is not None:
            te = art["test_eval"]
            fig = go.Figure()
            for name, key, col in [("MLP Calibrated [4]", "probs_cal", C["emerald"]), ("MLP Weighted BCE", "probs_mlp", C["violet"])]:
                pr, rc, _ = precision_recall_curve(te["y"], te[key])
                fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", name=name, line=dict(color=col, width=2.6), fill="tozeroy", fillcolor=col.replace(")", ",0.06)").replace("#", "rgba(") if False else None))
            fig.add_hline(y=float(np.mean(te["y"])), line=dict(color=C["slate"], dash="dot"), annotation_text="Ngẫu nhiên")
            fig.update_xaxes(title="Recall", range=[0, 1.02])
            fig.update_yaxes(title="Precision", range=[0, 1.05])
            plot(style_fig(fig, 400, legend_bottom=True))

    insight(
        f"<b>Điểm nổi bật:</b> Dữ liệu cực kỳ mất cân bằng (chỉ {n_fraud/sp['n_clean']*100:.3f}% gian lận), nên Accuracy vô nghĩa — "
        f"dự án đánh giá bằng <b>AP (PR-AUC)</b> và <b>Precision/Recall@k%</b>. Mô hình tốt nhất <b>{best['Model']}</b> bắt được "
        f"<b>{best['R@0.5%']*100:.1f}%</b> ca gian lận chỉ bằng cách kiểm tra <b>0.5%</b> giao dịch có điểm nghi ngờ cao nhất."
    )


# ======================================================================
# PAGE: B1
# ======================================================================
elif page == PAGES[1]:
    page_header("Khối B1", "Dữ liệu, làm sạch & chia tập theo thời gian",
                "Chia <b>chronological 60/20/20</b> (không shuffle) để mô phỏng triển khai thực tế: huấn luyện trên quá khứ, đánh giá trên tương lai. Scaler chỉ fit trên Train.")
    df_b1 = load_csv("b1_dataset_summary.csv")
    k = st.columns(4)
    kpi(k[0], "Mẫu thô", f"{sp['n_raw']:,}", f"Missing: {sp['n_missing']}", "📦")
    kpi(k[1], "Trùng lặp đã loại", f"{sp['n_exact_duplicates_removed']}", f"Trùng tổ hợp V,Amount: {sp['n_feature_duplicates_remaining']:,}", "🧹")
    kpi(k[2], "Train / Val / Test", f"{sp['train_shape'][0]//1000}k / {sp['val_shape'][0]//1000}k / {sp['test_shape'][0]//1000}k", "60% / 20% / 20%", "✂️")
    kpi(k[3], "Fraud Train → Test", f"{sp['train_fraud_pct']:.3f}% → {sp['test_fraud_pct']:.3f}%", "Phân phối trôi theo thời gian", "📉", "linear-gradient(90deg,#FBBF24,#F87171)")

    c1, c2 = st.columns(2)
    with c1:
        section("Dòng thời gian chia tập (giờ)")
        fig = go.Figure()
        spans = [("Train", sp["train_time_range"], C["cyan"]), ("Validation", sp["val_time_range"], C["amber"]), ("Test", sp["test_time_range"], C["pink"])]
        for name, (a, b), col in spans:
            fig.add_trace(go.Bar(x=[(b - a) / 3600], y=["Timeline"], base=[a / 3600], orientation="h", name=name, marker_color=col,
                                 hovertemplate=f"<b>{name}</b><br>%{{base:.1f}}h → %{{x:.1f}}h dài<extra></extra>"))
        fig.update_layout(barmode="stack", bargap=0.5)
        fig.update_xaxes(title="Thời gian (giờ kể từ giao dịch đầu tiên)")
        fig.update_yaxes(showticklabels=False)
        plot(style_fig(fig, 220, legend_bottom=True))

        section("Tỉ lệ gian lận theo tập")
        d = df_b1[~df_b1["Split"].str.contains("Tổng")]
        fig = go.Figure(go.Bar(x=d["Split"], y=d["Fraud_Pct"], marker_color=[C["cyan"], C["amber"], C["pink"]],
                               text=[f"{v:.3f}%<br>{n} ca" for v, n in zip(d["Fraud_Pct"], d["N_Fraud"])], textposition="outside"))
        fig.update_yaxes(title="% Gian lận", range=[0, d["Fraud_Pct"].max() * 1.35])
        plot(style_fig(fig, 300))
    with c2:
        section("Số tiền giao dịch: Hợp lệ vs Gian lận")
        d = df_b1.copy()
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Hợp lệ · Mean", x=d["Split"], y=d["Amount_Legit_Mean"], marker_color=C["blue"]))
        fig.add_trace(go.Bar(name="Gian lận · Mean", x=d["Split"], y=d["Amount_Fraud_Mean"], marker_color=C["red"]))
        fig.add_trace(go.Scatter(name="Hợp lệ · Median", x=d["Split"], y=d["Amount_Legit_Median"], mode="markers+lines", marker=dict(size=10, symbol="diamond"), line=dict(color=C["cyan"], dash="dot")))
        fig.add_trace(go.Scatter(name="Gian lận · Median", x=d["Split"], y=d["Amount_Fraud_Median"], mode="markers+lines", marker=dict(size=10, symbol="diamond"), line=dict(color=C["pink"], dash="dot")))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Amount (€)")
        plot(style_fig(fig, 560, legend_bottom=True))

    insight("<b>Quan sát:</b> Trung vị số tiền gian lận <b>thấp hơn</b> giao dịch hợp lệ (kẻ gian thường thử thẻ bằng giao dịch nhỏ), "
            "nhưng trung bình lại cao hơn do một số vụ rút lớn → phân phối lệch mạnh, cần biến đổi <code>log1p(Amount)</code>.", "amber")
    section("Bảng thống kê chi tiết")
    table(df_b1, fmt="{:.2f}")
    report_figure("results/figures/fig01_b1_eda_chronological.png", "Khối B1 – EDA & Timeline")


# ======================================================================
# PAGE: B2
# ======================================================================
elif page == PAGES[2]:
    page_header("Khối B2", "Kỹ thuật đặc trưng, Fisher Score & giảm chiều",
                "Đặc trưng miền chỉ dùng thông tin quá khứ / fit trên Train. PCA và Fisher LDA được cài đặt bằng phân rã trị riêng NumPy và đối chứng với scikit-learn.")
    df_f = load_csv("b2_fisher_scores.csv")
    df_pca = load_csv("b2_pca_variance.csv")
    df_dom = load_csv("b2_domain_features_stats.csv")

    k = st.columns(4)
    kpi(k[0], "Top-1 Fisher", df_f.iloc[0]["Feature"], f"F = {df_f.iloc[0]['Fisher_Score']:.3f}", "🥇")
    dom_best = df_f[df_f["Is_Domain_Feature"]].iloc[0]
    kpi(k[1], "Đặc trưng miền tốt nhất", dom_best["Feature"], f"F = {dom_best['Fisher_Score']:.3f} (hạng {int(df_f.index[df_f['Feature']==dom_best['Feature']][0])+1})", "🧪", "linear-gradient(90deg,#FBBF24,#F472B6)")
    kpi(k[2], "max |corr(Vi, Vj)|", f"{summary['v1_v28_max_offdiag_corr']:.4f}", "V1..V28 gần trực giao", "⟂")
    kpi(k[3], "PCA NumPy vs sklearn", f"{summary['pca_sklearn_max_var_diff']:.1e}", "Sai khác EVR tối đa", "✅", "linear-gradient(90deg,#34D399,#22D3EE)")

    tab1, tab2, tab3 = st.tabs(["📊 Fisher Score", "🌀 PCA Scree", "🧪 Đặc trưng miền"])
    with tab1:
        topk = st.slider("Số đặc trưng hiển thị", 5, len(df_f), 20)
        d = df_f.head(topk).iloc[::-1]
        fig = go.Figure(go.Bar(
            x=d["Fisher_Score"], y=d["Feature"], orientation="h",
            marker=dict(color=[C["amber"] if b else C["cyan"] for b in d["Is_Domain_Feature"]]),
            text=[f"{v:.3f}" for v in d["Fisher_Score"]], textposition="outside",
            hovertemplate="<b>%{y}</b><br>Fisher = %{x:.4f}<extra></extra>",
        ))
        fig.update_xaxes(title="Fisher Discriminant Ratio  F = (μ₁−μ₀)² / (σ₁² + σ₀²)")
        plot(style_fig(fig, max(380, topk * 22)))
        st.markdown('<span class="chip chip-warn">■ Đặc trưng miền tự tạo</span><span class="chip chip-info">■ Đặc trưng gốc</span>', unsafe_allow_html=True)
    with tab2:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=df_pca["Component"], y=df_pca["NumPy_EVR"] * 100, name="EVR từng PC (NumPy)", marker_color=C["violet"]), secondary_y=False)
        fig.add_trace(go.Scatter(x=df_pca["Component"], y=df_pca["Cumulative_EVR"] * 100, name="Tích lũy (NumPy)", mode="lines+markers", line=dict(color=C["cyan"], width=3)), secondary_y=True)
        fig.add_trace(go.Scatter(x=df_pca["Component"], y=np.cumsum(df_pca["Sklearn_EVR"]) * 100, name="Tích lũy (sklearn)", mode="markers", marker=dict(symbol="x", size=10, color=C["pink"])), secondary_y=True)
        fig.update_yaxes(title_text="% phương sai từng PC", secondary_y=False)
        fig.update_yaxes(title_text="% tích lũy", secondary_y=True, gridcolor="rgba(0,0,0,0)")
        plot(style_fig(fig, 420, legend_bottom=True))
        insight("Dấu <b>×</b> (sklearn) trùng khít đường NumPy → PCA tự cài đặt chính xác tới độ chính xác máy float64.", "emerald")
        table(df_pca, fmt="{:.6f}")
    with tab3:
        d = df_dom.copy()
        fig = go.Figure(go.Bar(
            x=d["Feature"], y=d["Cohen_d"],
            marker_color=[C["amber"] if t == "Domain_Engineered" else C["cyan"] for t in d["Type"]],
            text=[f"{v:+.2f}" for v in d["Cohen_d"]], textposition="outside",
            hovertemplate="<b>%{x}</b><br>Cohen's d = %{y:.3f}<extra></extra>",
        ))
        fig.update_yaxes(title="Cohen's d (Fraud − Legit) / σ_pooled")
        plot(style_fig(fig, 380))
        table(d)
    report_figure("results/figures/fig02_b2_fisher_domain_features.png", "Fisher & Domain features")
    report_figure("results/figures/fig03_b2_pca_lda_projection.png", "PCA 2D & Fisher LDA 1D")


# ======================================================================
# PAGE: B3-B4
# ======================================================================
elif page == PAGES[3]:
    page_header("Khối B3 – B4", "Hồi quy Logistic, Gradient Descent & Perceptron",
                "Weighted BCE + L2 tối ưu bằng 6 thuật toán GD, kiểm chứng gradient bằng sai phân hữu hạn; PLA/Pocket kèm chứng minh LP không tách tuyến tính và bất biến theo η.")
    df_opt = load_csv("b3_optimizers_comparison.csv")
    df_lr = load_csv("b3_lr_sweep.csv")
    df_w = load_csv("b3_logistic_weights.csv")
    df_b4 = load_csv("b4_perceptron_summary.csv")
    gd = summary.get("grad_check_logistic_detail", {})

    k = st.columns(4)
    kpi(k[0], "grad_check rel_err", f"{summary['grad_check_logistic']:.2e}", "Ngưỡng < 1e-6 ✓", "∇", "linear-gradient(90deg,#34D399,#22D3EE)")
    bo = df_opt[df_opt["Optimizer"] != "sklearn_LogReg"].sort_values("AP_PR_AUC").iloc[-1]
    kpi(k[1], "Optimizer tốt nhất", bo["Optimizer"].upper(), f"AP = {bo['AP_PR_AUC']:.4f}", "🚀")
    kpi(k[2], "LP tách tuyến tính", "KHÔNG" if not summary["lp_separable"] else "CÓ", "→ PLA không hội tụ, cần Pocket", "⛔", "linear-gradient(90deg,#F87171,#FBBF24)")
    kpi(k[3], "‖w(η=10)‖ / ‖w(η=1)‖", f"{summary['eta_norm_ratio']:.6f}", f"Khớp dự đoán {summary['eta_invariance_match']*100:.0f}%", "η")

    tab1, tab2, tab3, tab4 = st.tabs(["🚀 6 thuật toán GD", "🎚️ Khảo sát η", "⚖️ Trọng số & Odds", "🧱 Perceptron / Pocket"])
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            d = df_opt.sort_values("AP_PR_AUC")
            fig = go.Figure(go.Bar(x=d["AP_PR_AUC"], y=d["Optimizer"], orientation="h",
                                   marker_color=[C["violet"] if o == "sklearn_LogReg" else C["cyan"] for o in d["Optimizer"]],
                                   text=[f"{v:.4f}" for v in d["AP_PR_AUC"]], textposition="outside"))
            fig.update_xaxes(range=[0, 1], title="AP trên Test")
            plot(style_fig(fig, 360, "AP (PR-AUC) theo optimizer"))
        with c2:
            d = df_opt.dropna(subset=["Final_Loss"])
            fig = go.Figure(go.Scatter(
                x=d["Train_Time_s"], y=d["Final_Loss"], mode="markers+text", text=d["Optimizer"], textposition="top center",
                marker=dict(size=d["AP_PR_AUC"] * 40, color=d["AP_PR_AUC"], colorscale=[[0, C["violet"]], [1, C["cyan"]]], showscale=True,
                            colorbar=dict(title="AP"), line=dict(width=1, color="#0F172A")),
                hovertemplate="<b>%{text}</b><br>Thời gian %{x:.3f}s<br>Loss %{y:.4f}<extra></extra>",
            ))
            fig.update_xaxes(title="Thời gian huấn luyện (s)")
            fig.update_yaxes(title="Loss cuối (Weighted BCE + L2)")
            plot(style_fig(fig, 360, "Đánh đổi tốc độ – hội tụ"))
        insight("<b>Momentum/NAG</b> hội tụ nhanh nhất về loss thấp nhờ quán tính; <b>Batch GD</b> và <b>SGD</b> với cùng 35 epoch vẫn chưa hội tụ hoàn toàn.", "violet")
        table(df_opt)
        report_figure("results/figures/fig04_b3_gd_optimizers.png", "Đường hội tụ 6 optimizer")
    with tab2:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        x = [str(e) for e in df_lr["Eta"]]
        fig.add_trace(go.Bar(x=x, y=df_lr["Final_Loss"], name="Loss cuối", marker_color=C["violet"]), secondary_y=False)
        fig.add_trace(go.Scatter(x=x, y=df_lr["AP_PR_AUC"], name="AP Test", mode="lines+markers", line=dict(color=C["cyan"], width=3), marker=dict(size=10)), secondary_y=True)
        fig.update_xaxes(title="Tốc độ học η (Batch GD, 35 epoch)", type="category")
        fig.update_yaxes(title_text="Loss cuối", secondary_y=False)
        fig.update_yaxes(title_text="AP Test", secondary_y=True, gridcolor="rgba(0,0,0,0)")
        plot(style_fig(fig, 400, legend_bottom=True))
        table(df_lr)
        report_figure("results/figures/fig05_b3_lr_sweep_and_weights.png", "Khảo sát η & trọng số")
    with tab3:
        n = st.slider("Số trọng số hiển thị", 6, len(df_w), 15)
        d = df_w.head(n).iloc[::-1]
        fig = go.Figure(go.Bar(x=d["Weight_w"], y=d["Feature"], orientation="h",
                               marker_color=[C["red"] if v >= 0 else C["blue"] for v in d["Weight_w"]],
                               customdata=d["Odds_Ratio"], text=[f"{v:+.2f}" for v in d["Weight_w"]], textposition="outside",
                               hovertemplate="<b>%{y}</b><br>w = %{x:+.4f}<br>Odds ratio e^w = %{customdata:.3f}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=C["slate"]))
        fig.update_xaxes(title="Trọng số w_j (đỏ = tăng nguy cơ, xanh = giảm nguy cơ)")
        plot(style_fig(fig, max(380, n * 24)))
    with tab4:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            d = df_b4[df_b4["Model"] == "Pocket_Perceptron"]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=[str(s) for s in d["Seed"]], y=d["Best_Weighted_Err_Pct"], name="Lỗi cân bằng tốt nhất (%)", marker_color=C["violet"],
                                 text=[f"{v:.2f}%" for v in d["Best_Weighted_Err_Pct"]], textposition="outside"))
            fig.update_xaxes(title="Seed xáo trộn", type="category")
            fig.update_yaxes(title="% lỗi cân bằng (tập con)")
            plot(style_fig(fig, 340, "Pocket đa seed"))
        with c2:
            insight(
                f"<b>Vì sao PLA thất bại?</b> Bài toán LP <code>y_i·w̃ᵀx̃_i ≥ 1</code> vô nghiệm → dữ liệu <b>không tách tuyến tính</b>, "
                f"PLA dao động mãi. <b>Pocket</b> giữ lại w̃ tốt nhất nên lỗi giảm đơn điệu.<br><br>"
                f"<b>Bất biến η:</b> với w̃₀ = 0, mọi cập nhật đều tỉ lệ với η nên w̃(η) = η·w̃(1) → "
                f"‖w̃(10)‖/‖w̃(1)‖ = <b>{summary['eta_norm_ratio']:.6f}</b>, dự đoán khớp <b>{summary['eta_invariance_match']*100:.0f}%</b>.",
                "amber",
            )
        table(df_b4)
        report_figure("results/figures/fig06_b4_perceptron_pocket.png", "Pocket & bất biến η")


# ======================================================================
# PAGE: B5
# ======================================================================
elif page == PAGES[4]:
    page_header("Khối B5", "Mạng neural nhiều lớp (MLP) bằng NumPy",
                "Lan truyền ngược BP1–BP4 viết tay, kiểm chứng gradient từng tầng, thí nghiệm phá vỡ đối xứng và ablation hàm kích hoạt / optimizer.")
    st.latex(r"\delta^{(L)}=\tfrac{1}{N}\,s\odot(\hat y-y),\quad \nabla_{W^{(l)}}=\delta^{(l)\top}A^{(l-1)}+\lambda W^{(l)},\quad \delta^{(l-1)}=(\delta^{(l)}W^{(l)})\odot\phi'(Z^{(l-1)})")
    df_init = load_csv("b5_mlp_init_ablation.csv")
    df_abl = load_csv("b5_mlp_ablations.csv")
    mg = summary.get("grad_check_mlp_detail", {})

    k = st.columns(4)
    kpi(k[0], "grad_check MLP", f"{summary['grad_check_mlp']:.2e}", "< 1e-6 ✓", "∇", "linear-gradient(90deg,#34D399,#22D3EE)")
    kpi(k[1], "Max |FD − Analytic|", f"{mg.get('max_abs_err', 0):.1e}", "Toàn bộ tham số", "🔬")
    kpi(k[2], "Kiến trúc", "36→64→32→1", "ReLU · He · Adam · Early stop", "🧠", "linear-gradient(90deg,#A78BFA,#F472B6)")
    ba = df_abl.sort_values("AP_PR_AUC").iloc[-1]
    kpi(k[3], "Ablation tốt nhất", ba["Variant"], f"AP = {ba['AP_PR_AUC']:.4f}", "🏅")

    c1, c2 = st.columns(2)
    with c1:
        section("Phá vỡ đối xứng: độ đa dạng neuron ẩn")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df_init["Init"], y=df_init["Final_Neuron_Std"], name="Std neuron sau train", marker_color=[C["red"], C["red"], C["cyan"], C["emerald"]],
                             text=[f"{v:.4f}" for v in df_init["Final_Neuron_Std"]], textposition="outside"))
        fig.add_trace(go.Scatter(x=df_init["Init"], y=df_init["AP_PR_AUC"], name="AP Test", mode="lines+markers", yaxis="y2",
                                 line=dict(color=C["amber"], width=3), marker=dict(size=11)))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 1], title="AP Test", gridcolor="rgba(0,0,0,0)"))
        fig.update_yaxes(title="Std giữa các neuron W⁽¹⁾")
        plot(style_fig(fig, 380, legend_bottom=True))
        insight("Khởi tạo <b>zero/const</b> khiến mọi neuron ẩn nhận cùng gradient → std = 0 mãi mãi, mạng suy biến thành 1 neuron (AP ≈ ngẫu nhiên).", "amber")
    with c2:
        section("Ablation hàm kích hoạt & optimizer")
        categories = ["AP_PR_AUC", "ROC_AUC", "P@0.1%", "R@0.5%", "R@1.0%"]
        fig = go.Figure()
        for i, (_, r) in enumerate(df_abl.iterrows()):
            vals = [r[c] for c in categories]
            fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=categories + [categories[0]], name=r["Variant"], fill="toself", opacity=0.55, line=dict(color=COLORWAY[i % len(COLORWAY)])))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0.4, 1], gridcolor="rgba(148,163,184,0.15)"), angularaxis=dict(gridcolor="rgba(148,163,184,0.15)")))
        plot(style_fig(fig, 420, legend_bottom=True))

    if "per_layer" in mg:
        section("Kiểm tra sai phân hữu hạn từng tầng")
        table(pd.DataFrame(mg["per_layer"]), fmt="{:.2e}")
    section("Bảng chi tiết")
    t1, t2 = st.tabs(["Khởi tạo", "Ablation"])
    with t1:
        table(df_init)
    with t2:
        table(df_abl)
    report_figure("results/figures/fig07_b5_mlp_symmetry_ablations.png", "MLP – đối xứng & early stopping")


# ======================================================================
# PAGE: R1
# ======================================================================
elif page == PAGES[5]:
    page_header("Yêu cầu R1 · Khối B6", "So sánh toàn diện các mô hình",
                "Đánh giá trên tập Test tương lai bằng các độ đo phù hợp dữ liệu mất cân bằng: AP (PR-AUC), ROC-AUC, Precision/Recall tại top k% giao dịch.")
    metric = st.selectbox("Chọn độ đo xếp hạng", ["AP_PR_AUC", "ROC_AUC", "P@0.1%", "P@0.5%", "R@0.5%", "R@1.0%", "F1_Val_Tuned"])
    d = df_r1.sort_values(metric, ascending=False)

    c1, c2 = st.columns([1.1, 1])
    with c1:
        dd = d.iloc[::-1]
        fig = go.Figure(go.Bar(x=dd[metric], y=dd["Model"], orientation="h",
                               marker=dict(color=dd[metric], colorscale=[[0, "#334155"], [0.5, C["violet"]], [1, C["cyan"]]]),
                               text=[f"{v:.4f}" for v in dd[metric]], textposition="outside"))
        fig.update_xaxes(range=[0, 1.08], title=metric)
        plot(style_fig(fig, 430, f"Xếp hạng theo {metric}"))
    with c2:
        sel = st.multiselect("Mô hình trên radar", list(df_r1["Model"]), default=list(df_r1["Model"].head(4)))
        cats = ["AP_PR_AUC", "ROC_AUC", "P@0.1%", "R@0.5%", "R@1.0%", "F1_Val_Tuned"]
        fig = go.Figure()
        for i, m in enumerate(sel):
            r = df_r1[df_r1["Model"] == m].iloc[0]
            vals = [r[c] for c in cats]
            fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], name=m, fill="toself", opacity=0.5, line=dict(color=COLORWAY[i % len(COLORWAY)], width=2)))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1], gridcolor="rgba(148,163,184,0.15)"), angularaxis=dict(gridcolor="rgba(148,163,184,0.15)")))
        plot(style_fig(fig, 430, legend_bottom=True))

    if art is not None:
        section("Đường cong ROC & PR (live, mô hình MLP)")
        te = art["test_eval"]
        fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC Curve", "Precision–Recall Curve"))
        for name, key, col in [("MLP Calibrated [4]", "probs_cal", C["emerald"]), ("MLP Weighted BCE", "probs_mlp", C["violet"])]:
            fpr, tpr, _ = roc_curve(te["y"], te[key])
            pr, rc, _ = precision_recall_curve(te["y"], te[key])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=name, line=dict(color=col, width=2.5)), row=1, col=1)
            fig.add_trace(go.Scatter(x=rc, y=pr, name=name, line=dict(color=col, width=2.5), showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=C["slate"], dash="dot"), name="Ngẫu nhiên"), row=1, col=1)
        fig.update_xaxes(title_text="FPR", type="log", range=[-4, 0], row=1, col=1)
        fig.update_yaxes(title_text="TPR", row=1, col=1)
        fig.update_xaxes(title_text="Recall", row=1, col=2)
        fig.update_yaxes(title_text="Precision", row=1, col=2)
        plot(style_fig(fig, 400, legend_bottom=True))
        insight("Trục FPR dùng <b>thang log</b> để thấy rõ vùng FPR rất thấp (≤ 0.1%) — đây mới là vùng vận hành thực tế của hệ thống chống gian lận.", "violet")

    section("Bảng đầy đủ")
    table(d)
    report_figure("results/figures/fig08_r1_models_comparison.png", "PR / ROC / đa chỉ số")


# ======================================================================
# PAGE: R2-R3
# ======================================================================
elif page == PAGES[6]:
    page_header("Yêu cầu R2 – R3", "Tối ưu chi phí nghiệp vụ & hiệu chỉnh xác suất",
                "Chọn ngưỡng τ tối thiểu hoá Cost(τ) = Σ Amount(FN) + c·N_flagged, và hiệu chỉnh xác suất sau undersampling bằng công thức Bayes của Dal Pozzolo [4].")
    tab1, tab2 = st.tabs(["💰 Mô phỏng chi phí (R2)", "📐 Hiệu chỉnh xác suất (R3)"])

    with tab1:
        if art is None:
            st.warning("Thiếu artifacts.joblib – hãy chạy lại pipeline.")
        else:
            c0, c1, c2 = st.columns([1, 1, 1])
            src = c0.radio("Nguồn xác suất", ["MLP Calibrated [4]", "MLP Weighted BCE"], horizontal=False)
            split = c0.radio("Tập đánh giá", ["Test", "Validation"], horizontal=True)
            c_val = c1.slider("Chi phí kiểm tra / giao dịch bị gắn cờ (c)", 1.0, 25.0, 5.0, 0.5)
            tau = c2.slider("Ngưỡng quyết định τ", 0.005, 0.999, 0.5, 0.005)
            key = "probs_cal" if src.startswith("MLP Cal") else "probs_mlp"
            ev = art["test_eval"] if split == "Test" else art["val_eval"]
            va = art["val_eval"]

            sw_val = cost_sweep(va["y"], va[key], va["amount"], c_val)
            tau_opt = float(sw_val.loc[sw_val["total_cost"].idxmin(), "tau"])
            sw_ev = cost_sweep(ev["y"], ev[key], ev["amount"], c_val)
            cur = compute_fraud_cost(ev["y"], ev[key], ev["amount"], tau, c_val)
            base = compute_fraud_cost(ev["y"], ev[key], ev["amount"], 0.5, c_val)
            opt = compute_fraud_cost(ev["y"], ev[key], ev["amount"], tau_opt, c_val)
            saving = (base["total_cost"] - opt["total_cost"]) / max(base["total_cost"], 1e-9) * 100

            k = st.columns(4)
            kpi(k[0], f"Chi phí tại τ = {tau:.3f}", f"{cur['total_cost']:,.0f}", f"Bỏ sót {cur['n_fn']} · Gắn cờ {cur['n_flagged']}", "💸")
            kpi(k[1], "τ* tối ưu (Validation)", f"{tau_opt:.3f}", f"Chi phí {opt['total_cost']:,.0f} trên {split}", "🎯", "linear-gradient(90deg,#34D399,#22D3EE)")
            kpi(k[2], "Tiết kiệm vs τ = 0.5", f"{saving:+.1f}%", f"{base['total_cost']:,.0f} → {opt['total_cost']:,.0f}", "📉", "linear-gradient(90deg,#FBBF24,#34D399)")
            kpi(k[3], "Bắt được gian lận", f"{cur['n_tp']}/{cur['n_tp'] + cur['n_fn']}", f"Recall {cur['n_tp']/max(cur['n_tp']+cur['n_fn'],1)*100:.1f}%", "🕵️")

            cc1, cc2 = st.columns([1.6, 1])
            with cc1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=sw_ev["tau"], y=sw_ev["missed_fraud_loss"], name="Thiệt hại bỏ sót", stackgroup="one", line=dict(color=C["red"], width=0.5), fillcolor="rgba(248,113,113,0.35)"))
                fig.add_trace(go.Scatter(x=sw_ev["tau"], y=sw_ev["inspection_cost"], name="Chi phí kiểm tra", stackgroup="one", line=dict(color=C["blue"], width=0.5), fillcolor="rgba(96,165,250,0.35)"))
                fig.add_trace(go.Scatter(x=sw_ev["tau"], y=sw_ev["total_cost"], name="Tổng Cost(τ)", line=dict(color=C["cyan"], width=3)))
                fig.add_vline(x=tau, line=dict(color=C["pink"], dash="dash", width=2), annotation_text=f"τ = {tau:.3f}", annotation_font_color=C["pink"])
                fig.add_vline(x=tau_opt, line=dict(color=C["emerald"], dash="dot", width=2), annotation_text=f"τ* = {tau_opt:.3f}", annotation_position="bottom right", annotation_font_color=C["emerald"])
                fig.update_xaxes(title="Ngưỡng τ")
                fig.update_yaxes(title="Chi phí", type="log")
                plot(style_fig(fig, 430, f"Phân rã Cost(τ) trên {split} · c = {c_val}", legend_bottom=True))
            with cc2:
                yv = ev["y"]
                pred = ev[key] >= tau
                tp = int(np.sum(pred & (yv == 1))); fp = int(np.sum(pred & (yv == 0)))
                fn = int(np.sum(~pred & (yv == 1))); tn = int(np.sum(~pred & (yv == 0)))
                z = [[tn, fp], [fn, tp]]
                fig = go.Figure(go.Heatmap(
                    z=np.log10(np.array(z) + 1), x=["Dự đoán: Hợp lệ", "Dự đoán: Gian lận"], y=["Thực tế: Hợp lệ", "Thực tế: Gian lận"],
                    text=[[f"TN<br><b>{tn:,}</b>", f"FP<br><b>{fp:,}</b>"], [f"FN<br><b>{fn:,}</b>", f"TP<br><b>{tp:,}</b>"]],
                    texttemplate="%{text}", textfont=dict(size=16), colorscale=[[0, "#0F172A"], [0.5, "#4C1D95"], [1, "#22D3EE"]], showscale=False,
                    hovertemplate="%{y} · %{x}<extra></extra>",
                ))
                fig.update_yaxes(autorange="reversed")
                plot(style_fig(fig, 430, f"Ma trận nhầm lẫn tại τ = {tau:.3f}"))

            df_r2 = load_csv("r2_cost_sensitive_results.csv")
            with st.expander("📋 Kết quả R2 cố định với c ∈ {2, 5, 10}"):
                table(df_r2, fmt="{:.3f}")
            report_figure("results/figures/fig09_r2_cost_sensitive.png", "Cost(τ) & phân rã chi phí")

    with tab2:
        st.latex(r"p=\frac{\beta\,p_s}{\beta\,p_s-p_s+1},\qquad \beta=\frac{N^{-}_{\text{sub}}}{N^{-}_{\text{orig}}}")
        k = st.columns(len(df_r3))
        acc_list = [None, "linear-gradient(90deg,#FBBF24,#F87171)", "linear-gradient(90deg,#34D399,#22D3EE)", "linear-gradient(90deg,#A78BFA,#F472B6)", "linear-gradient(90deg,#60A5FA,#34D399)"]
        for col, (_, r), acc in zip(k, df_r3.iterrows(), acc_list):
            kpi(col, r["Strategy"].replace("_", " "), f"{r['Brier_Score']:.5f}", f"ECE {r['ECE']:.5f} · F1@0.5 {r['F1']:.3f}", "", acc)

        c1, c2 = st.columns(2)
        with c1:
            if art is not None:
                te = art["test_eval"]
                p_raw_te = art["mlp_under"].predict_proba(np.zeros((1, len(art["feature_names"]))))  # warm check
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hoàn hảo", line=dict(color=C["slate"], dash="dash")))
                for name, key, col in [("MLP Weighted BCE", "probs_mlp", C["violet"]), ("MLP Calibrated [4]", "probs_cal", C["emerald"])]:
                    cm = compute_calibration_metrics(te["y"], te[key], n_bins=10)
                    b = cm["bins_df"]
                    fig.add_trace(go.Scatter(x=b["mean_pred"], y=b["frac_pos"], mode="lines+markers", name=f"{name} (ECE {cm['ece']:.4f})",
                                             marker=dict(size=np.clip(np.log10(b["count"] + 1) * 6, 6, 26), line=dict(width=1, color="#0F172A")),
                                             line=dict(color=col, width=2.5), customdata=b["count"],
                                             hovertemplate="Dự đoán TB %{x:.3f}<br>Thực tế %{y:.3f}<br>%{customdata} mẫu<extra></extra>"))
                fig.update_xaxes(title="Xác suất dự đoán trung bình", range=[0, 1])
                fig.update_yaxes(title="Tần suất gian lận thực tế", range=[0, 1.05])
                plot(style_fig(fig, 430, "Reliability diagram (kích thước điểm ∝ log số mẫu)", legend_bottom=True))
        with c2:
            d = df_r3.copy()
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Brier Score ↓", "ECE ↓"))
            names = [s.replace("_", " ").replace("Undersampling", "Under.") for s in d["Strategy"]]
            cols = [C["violet"], C["amber"], C["emerald"], C["pink"], C["cyan"]][:len(d)]
            fig.add_trace(go.Bar(x=names, y=d["Brier_Score"], marker_color=cols, showlegend=False, text=[f"{v:.4f}" for v in d["Brier_Score"]], textposition="outside"), row=1, col=1)
            fig.add_trace(go.Bar(x=names, y=d["ECE"], marker_color=cols, showlegend=False, text=[f"{v:.4f}" for v in d["ECE"]], textposition="outside"), row=1, col=2)
            fig.update_xaxes(tickangle=-30)
            plot(style_fig(fig, 430))
        insight("Undersampling làm mô hình <b>đánh giá quá cao</b> xác suất gian lận (do thấy nhiều fraud hơn thực tế). Công thức [4] kéo xác suất về đúng tỉ lệ gốc → "
                "Brier và ECE giảm mạnh, <b>F1 tại τ = 0.5 tăng vọt</b> mà không cần dò ngưỡng, trong khi thứ hạng (AP, ROC) giữ nguyên.", "emerald")
        table(df_r3)
        report_figure("results/figures/fig10_r3_calibration.png", "Reliability diagram")


# ======================================================================
# PAGE: R4-B8
# ======================================================================
elif page == PAGES[7]:
    page_header("Yêu cầu R4 · Khối B8", "Phát hiện bất thường, khan hiếm nhãn & độ tin cậy",
                "PCA Hotelling T² / SPE-Q chỉ học trên giao dịch hợp lệ (0% nhãn gian lận), đường cong hiệu quả nhãn, Bootstrap 95% CI, PSI drift và phân tích 10 mẫu lỗi.")
    df_lbl = load_csv("r4_label_efficiency.csv")
    df_ci = load_csv("b8_bootstrap_ci.csv")
    df_psi = load_csv("b8_psi_drift.csv")
    df_err = load_csv("b8_error_analysis_10_samples.csv")

    tab1, tab2, tab3, tab4 = st.tabs(["🔍 PCA Anomaly & Nhãn", "📏 Bootstrap CI", "🌊 PSI Drift", "❌ Phân tích lỗi"])
    with tab1:
        c1, c2 = st.columns([1, 1.3])
        with c1:
            d = df_r4a.copy()
            fig = make_subplots(rows=1, cols=2, subplot_titles=("AP (PR-AUC)", "ROC-AUC"))
            lbls = [s.replace("PCA_", "").replace("_", " ") for s in d["Detector"]]
            fig.add_trace(go.Bar(x=lbls, y=d["AP_PR_AUC"], marker_color=[C["slate"], C["cyan"], C["violet"]], text=[f"{v:.3f}" for v in d["AP_PR_AUC"]], textposition="outside", showlegend=False), row=1, col=1)
            fig.add_trace(go.Bar(x=lbls, y=d["ROC_AUC"], marker_color=[C["slate"], C["cyan"], C["violet"]], text=[f"{v:.3f}" for v in d["ROC_AUC"]], textposition="outside", showlegend=False), row=1, col=2)
            fig.update_yaxes(range=[0, 1.1])
            fig.update_xaxes(tickangle=-25)
            plot(style_fig(fig, 400, "PCA Anomaly Detection (0% nhãn)"))
        with c2:
            spe_ap = float(df_r4a.loc[df_r4a["Detector"] == "PCA_SPE_Q", "AP_PR_AUC"].iloc[0])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_lbl["Fraud_Label_Pct"], y=df_lbl["MLP_AP"], name="MLP NumPy", mode="lines+markers+text",
                                     text=[f"{v:.3f}" for v in df_lbl["MLP_AP"]], textposition="top center", line=dict(color=C["emerald"], width=3), marker=dict(size=10)))
            fig.add_trace(go.Scatter(x=df_lbl["Fraud_Label_Pct"], y=df_lbl["LogReg_AP"], name="Logistic GD", mode="lines+markers", line=dict(color=C["blue"], width=2, dash="dash"), marker=dict(size=8, symbol="square")))
            fig.add_hline(y=spe_ap, line=dict(color=C["red"], dash="dot", width=2), annotation_text=f"PCA SPE/Q · 0% nhãn (AP {spe_ap:.3f})", annotation_font_color=C["red"])
            fig.update_xaxes(title="% nhãn Fraud giữ lại trong Train", tickvals=list(df_lbl["Fraud_Label_Pct"]))
            fig.update_yaxes(title="AP Test", range=[max(0, spe_ap - 0.1), 0.95])
            plot(style_fig(fig, 400, "Đường cong hiệu quả nhãn", legend_bottom=True))
        insight(f"Chỉ với <b>{int(df_lbl.iloc[0]['N_Fraud_Train'])} ca gian lận</b> ({int(df_lbl.iloc[0]['Fraud_Label_Pct'])}% nhãn), MLP đã đạt AP <b>{df_lbl.iloc[0]['MLP_AP']:.3f}</b> — "
                f"vượt xa PCA không giám sát (AP {spe_ap:.3f}). Tuy nhiên SPE/Q vẫn hữu ích khi <b>chưa có nhãn nào</b> (ROC ≈ 0.95).")
        c3, c4 = st.columns(2)
        with c3:
            table(df_r4a)
        with c4:
            table(df_lbl)
        report_figure("results/figures/fig11_r4_anomaly_label_eff.png", "PCA anomaly & label efficiency")
    with tab2:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("AP (PR-AUC) · 95% CI", "ROC-AUC · 95% CI"))
        for i, (_, r) in enumerate(df_ci.iterrows()):
            col = COLORWAY[i % len(COLORWAY)]
            fig.add_trace(go.Scatter(x=[r["AP_mean"]], y=[r["Model"]], mode="markers", marker=dict(size=14, color=col),
                                     error_x=dict(type="data", symmetric=False, array=[r["AP_ci_high"] - r["AP_mean"]], arrayminus=[r["AP_mean"] - r["AP_ci_low"]], color=col, thickness=3, width=8),
                                     name=r["Model"], hovertemplate=f"<b>{r['Model']}</b><br>AP %{{x:.4f}} [{r['AP_ci_low']:.3f}, {r['AP_ci_high']:.3f}]<extra></extra>"), row=1, col=1)
            fig.add_trace(go.Scatter(x=[r["ROC_mean"]], y=[r["Model"]], mode="markers", marker=dict(size=14, color=col),
                                     error_x=dict(type="data", symmetric=False, array=[r["ROC_ci_high"] - r["ROC_mean"]], arrayminus=[r["ROC_mean"] - r["ROC_ci_low"]], color=col, thickness=3, width=8),
                                     showlegend=False, hovertemplate=f"<b>{r['Model']}</b><br>ROC %{{x:.4f}} [{r['ROC_ci_low']:.3f}, {r['ROC_ci_high']:.3f}]<extra></extra>"), row=1, col=2)
        fig.update_xaxes(range=[0, 1.02], row=1, col=1)
        fig.update_xaxes(range=[0.85, 1.0], row=1, col=2)
        plot(style_fig(fig, 380, legend_bottom=True))
        insight("Khoảng tin cậy AP khá rộng (≈ ±0.08) vì tập Test chỉ có <b>75 ca gian lận</b> — các mô hình MLP và Logistic có CI chồng lấn, nên chênh lệch nhỏ giữa chúng <b>chưa có ý nghĩa thống kê</b>.", "amber")
        table(df_ci)
    with tab3:
        d = df_psi[df_psi["Feature"] != "Time"].sort_values("PSI_Train_vs_Test")
        cols = [C["red"] if v >= 0.25 else C["amber"] if v >= 0.1 else C["emerald"] for v in d["PSI_Train_vs_Test"]]
        fig = go.Figure(go.Bar(x=d["PSI_Train_vs_Test"], y=d["Feature"], orientation="h", marker_color=cols,
                               text=[f"{v:.3f}" for v in d["PSI_Train_vs_Test"]], textposition="outside", customdata=d["Drift_Status"],
                               hovertemplate="<b>%{y}</b><br>PSI %{x:.4f}<br>%{customdata}<extra></extra>"))
        fig.add_vrect(x0=0, x1=0.1, fillcolor=C["emerald"], opacity=0.05, line_width=0)
        fig.add_vrect(x0=0.1, x1=0.25, fillcolor=C["amber"], opacity=0.06, line_width=0)
        fig.add_vline(x=0.1, line=dict(color=C["amber"], dash="dot"))
        fig.add_vline(x=0.25, line=dict(color=C["red"], dash="dot"))
        fig.update_xaxes(title="Population Stability Index (Train → Test)")
        plot(style_fig(fig, 460))
        st.markdown('<span class="chip chip-ok">PSI < 0.10 Ổn định</span><span class="chip chip-warn">0.10 – 0.25 Biến động nhẹ</span><span class="chip chip-bad">≥ 0.25 Trôi rõ rệt</span>', unsafe_allow_html=True)
        insight("Nhiều đặc trưng (V3, V11, Mahalanobis) và chính <b>điểm dự đoán</b> bị trôi rõ rệt giữa ngày 1 và ngày 2 → trong triển khai cần <b>giám sát PSI định kỳ và huấn luyện lại</b>. (Bỏ Time vì chia theo thời gian nên PSI hiển nhiên rất lớn.)", "amber")
        table(df_psi)
    with tab4:
        fig = go.Figure()
        for et, col, sym, nm in [("FP", C["amber"], "x", "False Positive (báo nhầm)"), ("FN", C["red"], "circle", "False Negative (bỏ sót)")]:
            s = df_err[df_err["Error_Type"] == et]
            fig.add_trace(go.Scatter(x=s["V14"], y=s["Mahal_V_dist"], mode="markers+text", name=nm, text=[f"#{i}" for i in s["Test_Index"]], textposition="top center",
                                     marker=dict(size=np.clip(np.log10(s["Amount"] + 2) * 10, 10, 34), color=col, symbol=sym, line=dict(width=1, color="#0F172A")),
                                     customdata=np.stack([s["Amount"], s["Pred_Prob"], s["Diagnosis"]], axis=1),
                                     hovertemplate="<b>%{text}</b><br>V14 = %{x:.2f} · Mahal = %{y:.2f}<br>Amount = %{customdata[0]:.2f}€<br>P(fraud) = %{customdata[1]:.4f}<br>%{customdata[2]}<extra></extra>"))
        fig.update_xaxes(title="V14 (đặc trưng Fisher #1)")
        fig.update_yaxes(title="Khoảng cách Mahalanobis tới tâm lớp hợp lệ")
        plot(style_fig(fig, 430, "10 mẫu lỗi điển hình (kích thước ∝ log Amount)", legend_bottom=True))
        insight("<b>FP</b> nằm xa tâm hợp lệ (Mahalanobis cao, V14 âm mạnh) → \"trông giống\" gian lận. <b>FN</b> có V14 gần 0 và Mahalanobis thấp → kẻ gian <b>ngụy trang</b> thành giao dịch bình thường, mọi mô hình dựa trên các đặc trưng này đều khó phát hiện.", "violet")
        table(df_err)
        report_figure("results/figures/fig12_b8_robustness_drift_errors.png", "Bootstrap, PSI & lỗi")


# ======================================================================
# PAGE: LIVE PREDICTION
# ======================================================================
elif page == PAGES[8]:
    page_header("Real-time Scoring", "Dự đoán giao dịch trực tiếp",
                "Chấm điểm một giao dịch bằng toàn bộ mô hình NumPy đã huấn luyện. Chọn giao dịch thật trong tập Test (gồm 10 ca khó) hoặc tự tạo kịch bản What-If.")
    if art is None:
        st.warning("Thiếu artifacts.joblib – hãy chạy lại pipeline.")
        st.stop()

    cur_df = art["curated_samples"]
    mode = st.radio("Chế độ", ["🎯 Giao dịch thật từ tập Test", "🧪 Kịch bản What-If"], horizontal=True)

    if mode.startswith("🎯"):
        tag_icon = {"Hard_Error_FP": "⚠️ FP khó", "Hard_Error_FN": "🕳️ FN khó", "Fraud_Sample": "🚨 Gian lận", "Legit_Sample": "✅ Hợp lệ"}
        options = [f"{tag_icon.get(r['Tag'], r['Tag'])} · Test #{int(r['Test_Index'])} · {r['Amount']:.2f}€" for _, r in cur_df.iterrows()]
        lbl = st.selectbox("Chọn giao dịch", options)
        row = cur_df.iloc[[options.index(lbl)]].copy()
        true_cls = int(row["Class"].iloc[0])
        dens = float(row["tx_density_60s_orig"].iloc[0])
        drop_cols = [c for c in ["Test_Index", "Tag", "tx_density_60s_orig", "tx_density_300s_orig", "Class"] if c in row.columns]
        inp = row.drop(columns=drop_cols)
    else:
        med = dict(art["raw_feature_medians"])
        presets = {
            "Tùy chỉnh": None,
            "🚨 Hồ sơ gian lận điển hình": dict(amt=1.0, hour=2.5, v14=-9.0, v4=5.5, v12=-8.0, v11=4.5, v10=-6.0, v17=-8.0),
            "✅ Giao dịch bình thường": dict(amt=45.0, hour=14.0, v14=0.1, v4=0.1, v12=0.0, v11=0.2, v10=0.0, v17=0.0),
            "🕵️ Gian lận ngụy trang": dict(amt=250.0, hour=21.0, v14=-1.5, v4=1.8, v12=-0.5, v11=0.8, v10=-0.6, v17=-0.3),
        }
        pk = st.selectbox("Kịch bản mẫu", list(presets.keys()), index=1)
        p = presets[pk] or dict(amt=120.0, hour=12.0, v14=0.0, v4=0.0, v12=0.0, v11=0.0, v10=0.0, v17=0.0)
        c1, c2, c3, c4 = st.columns(4)
        amt = c1.number_input("Amount (€)", 0.0, 25000.0, float(p["amt"]), 1.0)
        hour = c1.slider("Giờ giao dịch", 0.0, 23.5, float(p["hour"]), 0.5)
        v14 = c2.slider("V14", -20.0, 10.0, float(p["v14"]), 0.1)
        v4 = c2.slider("V4", -6.0, 16.0, float(p["v4"]), 0.1)
        v12 = c3.slider("V12", -20.0, 10.0, float(p["v12"]), 0.1)
        v11 = c3.slider("V11", -6.0, 14.0, float(p["v11"]), 0.1)
        v10 = c4.slider("V10", -20.0, 10.0, float(p["v10"]), 0.1)
        v17 = c4.slider("V17", -25.0, 10.0, float(p["v17"]), 0.1)
        dens = float(st.slider("Số giao dịch trong 60 giây gần nhất", 1, 30, 3))
        med.update({"Amount": amt, "Time": 86400.0 + hour * 3600.0, "V14": v14, "V4": v4, "V12": v12, "V11": v11, "V10": v10, "V17": v17})
        inp = pd.DataFrame([med])
        true_cls = None

    fe1 = art["fe"].transform(inp)
    fe1["tx_density_60s"] = dens
    X1 = art["scaler"].transform(fe1[art["feature_names"]].to_numpy(dtype=np.float64))
    p_mlp = float(art["mlp_main"].predict_proba(X1)[0])
    p_cal = float(calibrate_undersampling_probs(np.array([float(art["mlp_under"].predict_proba(X1)[0])]), art["beta_sub"])[0])
    p_log = float(art["log_main"].predict_proba(X1)[0])
    p_pkt = float(art["pocket_main"].predict_proba(X1)[0])
    t2, spe = art["pca_anom"].anomaly_scores(X1)
    mahal = float(fe1["Mahal_V_dist"].iloc[0])

    tau_use = 0.5
    is_fraud = p_cal >= tau_use
    vc1, vc2 = st.columns([1, 2.2])
    with vc1:
        st.write("")
        cls = "fraud" if is_fraud else "safe"
        txt = "🚨 CẢNH BÁO GIAN LẬN" if is_fraud else "✅ GIAO DỊCH AN TOÀN"
        truth = "" if true_cls is None else f"Nhãn thực tế: <b>{'GIAN LẬN' if true_cls == 1 else 'HỢP LỆ'}</b> · {'✔ Đúng' if (true_cls == 1) == is_fraud else '✘ Sai'}"
        st.markdown(f'<div class="verdict {cls}">{txt}<small>MLP Calibrated [4] · P(fraud) = {p_cal*100:.2f}% · τ = {tau_use}</small><small>{truth}</small></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown(
            f"""<div class="glass"><div class="kpi-label">Hồ sơ giao dịch</div>
            <div style="margin-top:0.5rem; font-size:0.88rem; line-height:1.9; color:#CBD5E1;">
            💶 Amount: <b>{float(inp['Amount'].iloc[0]):,.2f} €</b><br>
            🕐 Giờ trong ngày: <b>{(float(inp['Time'].iloc[0]) / 3600) % 24:.1f}h</b><br>
            📏 Mahalanobis: <b>{mahal:.2f}</b> {'<span class="chip chip-bad">bất thường</span>' if mahal > 8 else '<span class="chip chip-ok">bình thường</span>'}<br>
            🌀 PCA SPE/Q: <b>{float(spe[0]):.1f}</b> · T²: <b>{float(t2[0]):.1f}</b><br>
            ⚡ Mật độ 60s: <b>{int(dens)}</b> giao dịch
            </div></div>""",
            unsafe_allow_html=True,
        )
    with vc2:
        fig = make_subplots(rows=1, cols=4, specs=[[{"type": "indicator"}] * 4])
        for i, (nm, val, col) in enumerate([("MLP Calibrated [4]", p_cal, C["emerald"]), ("MLP Weighted", p_mlp, C["violet"]),
                                            ("Logistic GD", p_log, C["cyan"]), ("Pocket", p_pkt, C["amber"])]):
            fig.add_trace(go.Indicator(
                mode="gauge+number", value=val * 100, number=dict(suffix="%", font=dict(size=26, color="#F8FAFC"), valueformat=".1f"),
                title=dict(text=nm, font=dict(size=13, color=C["muted"])),
                gauge=dict(axis=dict(range=[0, 100], tickcolor=C["slate"], tickfont=dict(size=9)), bar=dict(color=col, thickness=0.3),
                           bgcolor="rgba(15,23,42,0.6)", borderwidth=0,
                           steps=[dict(range=[0, 30], color="rgba(52,211,153,0.10)"), dict(range=[30, 70], color="rgba(251,191,36,0.10)"), dict(range=[70, 100], color="rgba(248,113,113,0.14)")],
                           threshold=dict(line=dict(color=C["pink"], width=3), thickness=0.8, value=50)),
            ), row=1, col=i + 1)
        plot(style_fig(fig, 270))

        feats = ["V14", "V4", "V12", "V11", "V10", "V17"]
        med_all = art["raw_feature_medians"]
        vals = [float(inp[f].iloc[0]) for f in feats]
        meds = [float(med_all[f]) for f in feats]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=feats, y=meds, name="Trung vị Train", marker_color="rgba(148,163,184,0.4)"))
        fig.add_trace(go.Bar(x=feats, y=vals, name="Giao dịch này", marker_color=[C["red"] if abs(v - m) > 3 else C["cyan"] for v, m in zip(vals, meds)]))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Giá trị")
        plot(style_fig(fig, 280, "So với trung vị Train trên 6 đặc trưng Fisher hàng đầu (đỏ = lệch > 3)", legend_bottom=True))


# ======================================================================
# PAGE: PHỤ LỤC A
# ======================================================================
elif page == PAGES[9]:
    page_header("Khối B7 · Phụ lục A", "Tính tay đối chứng B7.1 – B7.3",
                "6 mẫu thật xen kẽ (+, −, +, −, +, −) trên 2 đặc trưng Fisher cao nhất. Mọi con số được tái hiện từng bước để đối chiếu với lời giải viết tay.")
    hd = load_json("results/hand_calc_details.json")
    if hd is None:
        st.warning("Thiếu hand_calc_details.json – hãy chạy lại pipeline.")
        st.stop()
    f2 = hd["f2_names"]
    X6 = np.array(hd["X6"]); y6 = np.array(hd["y6"])
    b1a, b1b, b72, b73 = hd["b71a"], hd["b71b"], hd["b72"], hd["b73"]

    c1, c2 = st.columns([1.25, 1])
    with c1:
        section("Không gian 2D: biên PLA, hướng PC1 & w_LDA")
        fig = go.Figure()
        for lab, col, sym, nm in [(1, C["red"], "diamond", "Gian lận (+1)"), (0, C["cyan"], "circle", "Hợp lệ (−1)")]:
            m = y6 == lab
            fig.add_trace(go.Scatter(x=X6[m, 0], y=X6[m, 1], mode="markers+text", name=nm, text=[f"#{i+1}" for i in np.where(m)[0]],
                                     textposition="top right", marker=dict(size=15, color=col, symbol=sym, line=dict(width=1.5, color="#0F172A"))))
        xr = np.linspace(X6[:, 0].min() - 2, X6[:, 0].max() + 2, 50)
        w = np.array(b1b["w_final"])
        if abs(w[1]) > 1e-9:
            fig.add_trace(go.Scatter(x=xr, y=-(w[2] + w[0] * xr) / w[1], mode="lines", name="Biên PLA sau 1 epoch", line=dict(color=C["amber"], width=2.5, dash="dash")))
        wl = np.array(b1a["w1"])
        if abs(wl[1]) > 1e-9:
            fig.add_trace(go.Scatter(x=xr, y=-(b1a["b1"] + wl[0] * xr) / wl[1], mode="lines", name="Biên Logistic sau 1 bước GD", line=dict(color=C["emerald"], width=2.5, dash="dot")))
        mu = np.array(b73["mu6"]); pc1 = np.array(b73["pc1"]); wlda = np.array(b73["w_lda_unit"])
        sc = 6
        fig.add_annotation(x=mu[0] + pc1[0] * sc, y=mu[1] + pc1[1] * sc, ax=mu[0], ay=mu[1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowwidth=2.5, arrowcolor=C["violet"], text="PC1", font=dict(color=C["violet"]))
        fig.add_annotation(x=mu[0] + wlda[0] * sc, y=mu[1] + wlda[1] * sc, ax=mu[0], ay=mu[1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowwidth=2.5, arrowcolor=C["pink"], text="w_LDA", font=dict(color=C["pink"]))
        fig.update_xaxes(title=f"x₁ = {f2[0]} (z-score)")
        fig.update_yaxes(title=f"x₂ = {f2[1]} (z-score)", range=[X6[:, 1].min() - 3, X6[:, 1].max() + 3])
        plot(style_fig(fig, 470, legend_bottom=True))
    with c2:
        section("Dữ liệu đầu vào")
        table(pd.DataFrame({"Mẫu": [f"#{i+1}" for i in range(6)], "y": y6, "y±": ["+1" if v else "−1" for v in y6], f2[0]: X6[:, 0], f2[1]: X6[:, 1]}))
        k = st.columns(2)
        kpi(k[0], "BCE Logistic", f"{b1a['bce0']:.3f} → {b1a['bce1']:.3f}", "sau 1 bước GD", "📉", "linear-gradient(90deg,#34D399,#22D3EE)")
        kpi(k[1], "BCE MLP 2-2-1", f"{b72['bce0']:.3f} → {b72['bce1']:.3f}", f"FD err {b72['max_fd_err']:.1e}", "🧠", "linear-gradient(90deg,#A78BFA,#F472B6)")

    t1, t2, t3, t4 = st.tabs(["B7.1a · Logistic GD", "B7.1b · PLA", "B7.2 · MLP 2-2-1", "B7.3 · PCA & LDA"])
    with t1:
        st.latex(r"p^{(0)}=\sigma(Xw^{(0)}+b^{(0)}),\quad \nabla_w=\tfrac{1}{6}X^\top(p^{(0)}-y),\quad w^{(1)}=w^{(0)}-\eta\nabla_w")
        table(pd.DataFrame({"Mẫu": [f"#{i+1}" for i in range(6)], "y": y6, "z⁽⁰⁾": b1a["z0"], "p⁽⁰⁾": b1a["p0"], "p⁽⁰⁾−y": b1a["err0"], "BCE_i": b1a["bce0_per_sample"], "p⁽¹⁾": b1a["p1"]}))
        insight(f"∇w = [{b1a['gw'][0]:.4f}, {b1a['gw'][1]:.4f}], ∇b = {b1a['gb']:.4f} → <b>w⁽¹⁾ = [{b1a['w1'][0]:.4f}, {b1a['w1'][1]:.4f}]</b>, b⁽¹⁾ = {b1a['b1']:.4f}. "
                f"Loss giảm từ <b>{b1a['bce0']:.4f}</b> (= ln 2) xuống <b>{b1a['bce1']:.4f}</b>.", "emerald")
    with t2:
        st.latex(r"\text{Nếu } y_i\,\tilde w^\top\tilde x_i\le 0:\ \tilde w\leftarrow\tilde w+\eta\,y_i\tilde x_i")
        steps = pd.DataFrame(b1b["steps"])
        steps["w_before"] = steps["w_before"].apply(lambda v: str(np.round(v, 4).tolist()))
        steps["w_after"] = steps["w_after"].apply(lambda v: str(np.round(v, 4).tolist()))
        steps["misclassified"] = steps["misclassified"].map({True: "❌ Sai → cập nhật", False: "✅ Đúng"})
        table(steps[["step", "y_pm", "g", "margin", "misclassified", "w_before", "w_after"]])
        insight(f"Sau 1 epoch: w̃ = <b>{np.round(b1b['w_final'], 4).tolist()}</b>, chính xác <b>{b1b['acc_after_1_epoch']*100:.0f}%</b> trên 6 mẫu.", "amber")
    with t3:
        st.latex(r"z^{(1)}=W^{(1)}x^{(1)}+b^{(1)},\ a^{(1)}=\sigma(z^{(1)}),\ \hat y=\sigma(w^{(2)}a^{(1)}+b^{(2)}),\ \delta^{(2)}=\hat y-y^{(1)},\ \delta^{(1)}=(w^{(2)\top}\delta^{(2)})\odot a^{(1)}(1-a^{(1)})")
        Z1 = np.array(b72["Z1"]); A1 = np.array(b72["A1"]); Z2 = np.array(b72["Z2"]); A2 = np.array(b72["A2"]); d2 = np.array(b72["delta2"])
        n_b72 = len(Z1)
        table(pd.DataFrame({"Mẫu": [f"#{i+1}" for i in range(n_b72)], "z1₁": Z1[:, 0], "z1₂": Z1[:, 1], "a1₁": A1[:, 0], "a1₂": A1[:, 1], "z2": Z2[:, 0], "ŷ": A2[:, 0], "y": y6[:n_b72], "δ2": d2[:, 0]}))
        cA, cB = st.columns(2)
        with cA:
            fig = go.Figure(go.Heatmap(z=np.array(b72["dW1"]), x=["x₁", "x₂"], y=["h₁", "h₂"], text=np.round(np.array(b72["dW1"]), 4), texttemplate="%{text}",
                                       colorscale="RdBu", zmid=0, showscale=False, textfont=dict(size=15)))
            plot(style_fig(fig, 230, "Gradient dW₁ (giải tích)"))
        with cB:
            diff = np.abs(np.array(b72["fd_W1"]) - np.array(b72["dW1"]))
            fig = go.Figure(go.Heatmap(z=diff, x=["x₁", "x₂"], y=["h₁", "h₂"], text=[[f"{v:.1e}" for v in r] for r in diff], texttemplate="%{text}",
                                       colorscale=[[0, "#0F172A"], [1, "#34D399"]], showscale=False, textfont=dict(size=15)))
            plot(style_fig(fig, 230, "|Sai phân hữu hạn − Giải tích|"))
        insight(f"W₁ mới = <b>{np.round(b72['W1_new'], 4).tolist()}</b>, w₂ mới = <b>{np.round(b72['w2_new'], 4).tolist()}</b>, b₂ mới = {np.round(b72['b2_new'], 4).tolist()}.", "violet")
    with t4:
        cA, cB = st.columns(2)
        with cA:
            st.latex(r"\Sigma=\tfrac{1}{n-1}X_c^\top X_c,\quad \Sigma v=\lambda v")
            insight(f"μ = {np.round(b73['mu6'], 4).tolist()}<br>Σ = {np.round(b73['cov6'], 4).tolist()}<br>λ = <b>{np.round(b73['eigvals'], 4).tolist()}</b> → PC1 giữ <b>{b73['evr_pc1']*100:.2f}%</b> phương sai<br>PC1 = {np.round(b73['pc1'], 4).tolist()}")
        with cB:
            st.latex(r"w_{\text{LDA}}\propto S_W^{-1}(m_+-m_-)")
            insight(f"m₊ = {np.round(b73['m_pos'], 4).tolist()}, m₋ = {np.round(b73['m_neg'], 4).tolist()}<br>S_W = {np.round(b73['S_W'], 4).tolist()}<br>w_LDA = <b>{np.round(b73['w_lda_unit'], 4).tolist()}</b>", "violet")
        fig = go.Figure()
        for lab, col, nm in [(1, C["red"], "Gian lận"), (0, C["cyan"], "Hợp lệ")]:
            m = y6 == lab
            fig.add_trace(go.Scatter(x=np.array(b73["z_pca"])[m], y=["PCA 1D"] * int(m.sum()), mode="markers", marker=dict(size=16, color=col), name=nm))
            fig.add_trace(go.Scatter(x=np.array(b73["z_lda"])[m], y=["LDA 1D"] * int(m.sum()), mode="markers", marker=dict(size=16, color=col, symbol="diamond"), showlegend=False))
        fig.update_xaxes(title="Giá trị chiếu 1 chiều")
        plot(style_fig(fig, 260, "So sánh chiếu PCA (không giám sát) vs LDA (có giám sát)", legend_bottom=True))

    if os.path.exists("results/tables/hand_calc_appendix_A.txt"):
        with st.expander("📜 Toàn văn Phụ lục A (text)"):
            with open("results/tables/hand_calc_appendix_A.txt", "r", encoding="utf-8") as f:
                st.code(f.read(), language="text")
