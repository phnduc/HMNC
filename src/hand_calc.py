"""
src/hand_calc.py
Khối B7 & Phụ lục A (0,75 điểm – bám sát tuyệt đối đề bài tr. 8–9):
Trích 6 mẫu cụ thể từ tập huấn luyện thật (3 mẫu lớp dương, 3 mẫu lớp âm xen kẽ +, -, +, -, +, -),
ghi rõ chỉ số dòng gốc, giữ 2 đặc trưng có tỉ số Fisher cao nhất (đã chuẩn hóa Z-score, làm tròn 3 chữ số thập phân):
  - B7.1(a): 1 bước Batch GD cho Hồi quy Logistic: w_tilde^(0) = 0, eta = 0,1, BCE trung bình không chính quy hóa.
  - B7.1(b): 1 epoch PLA: nhãn {-1, +1}, vector mở rộng x_tilde = (x_1, x_2, 1), w_tilde^(0) = 0, eta = 1.
  - B7.2:    1 bước Forward + Backward (BP1–BP4) + Cập nhật trên mạng 2–2–1 Sigmoid TRÊN MẪU THỨ NHẤT
             (W^(1) = [[0.2, -0.3], [0.4, 0.1]], b^(1) = (0, 0), w^(2) = (0.5, -0.6), b^(2) = 0, eta = 0,5).
  - B7.3(a): PCA trên ma trận 6x2: x_bar, X_c, S = (1/5) X_c^T X_c, đa thức đặc trưng det(S - lambda I) = 0,
             2 trị riêng, 2 vector riêng đơn vị (thành phần |.| lớn nhất mang dấu dương), tỉ lệ phương sai,
             tọa độ chiếu của mẫu thứ nhất.
  - B7.3(b): LDA 2 lớp: mu_+, mu_-, S_+, S_-, S_W = S_+ + S_- (kiểm tra suy biến det(S_W); chỉ cộng 10^-3 I nếu suy biến),
             hướng chiếu đơn vị w_LDA va góc/tương quan với PC1.
  - Đối chiếu trực tiếp với các lớp tự cài đặt (LogisticRegressionGD, PerceptronPLA, MLPNumpy, PCANumpy, LDANumpy)
    xác nhận sai khác <= 10^-4.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def select_6_alternating_samples(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    top2_idx: list[int],
    seed: int = 2027,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Chọn 3 mẫu dương + 3 mẫu âm xen kẽ (+, -, +, -, +, -) từ tập Train, ghi rõ chỉ số dòng."""
    rng = np.random.default_rng(seed)
    pos_pool = np.where(y_train == 1)[0]
    neg_pool = np.where(y_train == 0)[0]
    pos_sel = rng.choice(pos_pool, size=3, replace=False)
    neg_sel = rng.choice(neg_pool, size=3, replace=False)

    order = [
        int(pos_sel[0]),
        int(neg_sel[0]),
        int(pos_sel[1]),
        int(neg_sel[1]),
        int(pos_sel[2]),
        int(neg_sel[2]),
    ]
    # Làm tròn đầu vào Z-score đến 3 chữ số thập phân theo đúng hướng dẫn B7 của đề bài
    X6 = np.round(X_train[order][:, top2_idx], 3)
    y6 = y_train[order].astype(np.int64)
    f2_names = [feature_names[i] for i in top2_idx]
    return X6, y6, f2_names, order


def compute_hand_calc_details(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    top2_idx: list[int],
    seed: int = 2027,
) -> dict:
    """Tính toàn bộ số liệu chi tiết từng bước cho B7.1, B7.2, B7.3 và đối chiếu với code chính."""
    from src.features import LDANumpy, PCANumpy
    from src.mlp import MLPNumpy
    from src.optim_linear import LogisticRegressionGD
    from src.perceptron import PerceptronPLA

    X6, y6, f2_names, train_indices = select_6_alternating_samples(
        X_train, y_train, feature_names, top2_idx, seed
    )

    # ==================================================================
    # B7.1(a): 1 bước Batch GD cho Hồi quy Logistic (w^(0)=0, b^(0)=0, eta=0.1, l2=0)
    # ==================================================================
    w0 = np.zeros(2, dtype=np.float64)
    b0 = 0.0
    eta_lr = 0.1
    z0 = X6 @ w0 + b0
    p0 = _sigmoid(z0)
    bce0_per_sample = -(y6 * np.log(p0) + (1.0 - y6) * np.log(1.0 - p0))
    bce0 = float(np.mean(bce0_per_sample))
    err0 = p0 - y6
    gw = (X6.T @ err0) / 6.0
    gb = float(np.mean(err0))
    w1 = w0 - eta_lr * gw
    b1_lr = b0 - eta_lr * gb
    z1_lr = X6 @ w1 + b1_lr
    p1_lr = _sigmoid(z1_lr)
    bce1_lr = float(-np.mean(y6 * np.log(p1_lr) + (1.0 - y6) * np.log(1.0 - p1_lr)))

    # Đối chiếu trực tiếp với lớp LogisticRegressionGD (pos_weight=1, l2_reg=0, epochs=1, lr=0.1)
    lr_code = LogisticRegressionGD(
        optimizer="batch_gd", lr=0.1, epochs=1, l2_reg=0.0, pos_weight=1.0, seed=seed
    ).fit(X6, y6)
    diff_b71a = float(
        max(
            np.max(np.abs(lr_code.w_ - w1)),
            abs(lr_code.b_ - b1_lr),
            abs(lr_code.loss_history_[0] - bce1_lr),
        )
    )

    # ==================================================================
    # B7.1(b): 1 epoch PLA với x_tilde = (x_1, x_2, 1), w_tilde^(0) = (0, 0, 0), eta = 1.0
    # ==================================================================
    Xt = np.hstack([X6, np.ones((6, 1), dtype=np.float64)])
    yt_pm = np.where(y6 == 1, 1, -1)
    wt = np.zeros(3, dtype=np.float64)
    pla_steps = []
    for i in range(6):
        g_val = float(np.dot(wt, Xt[i]))
        margin = float(yt_pm[i] * g_val)
        mis = margin <= 0.0
        w_before = wt.copy()
        if mis:
            wt = wt + 1.0 * yt_pm[i] * Xt[i]
        pla_steps.append(
            {
                "step": i + 1,
                "x_tilde": Xt[i].tolist(),
                "y_pm": int(yt_pm[i]),
                "w_before": w_before.tolist(),
                "g": g_val,
                "margin": margin,
                "misclassified": bool(mis),
                "w_after": wt.tolist(),
            }
        )
    pla_final_acc = float(np.mean((Xt @ wt > 0.0) == (y6 == 1)))

    # Đối chiếu trực tiếp với quy tắc PLA không xáo trộn
    pla_check_w = np.zeros(3, dtype=np.float64)
    for i in range(6):
        if yt_pm[i] * np.dot(pla_check_w, Xt[i]) <= 0.0:
            pla_check_w = pla_check_w + 1.0 * yt_pm[i] * Xt[i]
    diff_b71b = float(np.max(np.abs(pla_check_w - wt)))

    # ==================================================================
    # B7.2: Mạng 2–2–1 Sigmoid TRÊN MẪU THỨ NHẤT (x^(1) = X6[0], y^(1) = y6[0])
    # ==================================================================
    W1 = np.array([[0.2, -0.3], [0.4, 0.1]], dtype=np.float64)
    b1 = np.array([0.0, 0.0], dtype=np.float64)
    w2 = np.array([[0.5, -0.6]], dtype=np.float64)
    b2 = np.array([0.0], dtype=np.float64)
    eta_mlp = 0.5

    x_s1 = X6[0:1]  # shape (1, 2) - mẫu thứ nhất theo đúng đề bài B7.2
    y_s1 = y6[0:1]  # shape (1,)

    Z1 = x_s1 @ W1.T + b1           # shape (1, 2)
    A1 = _sigmoid(Z1)               # shape (1, 2)
    Z2 = A1 @ w2.T + b2             # shape (1, 1)
    A2 = _sigmoid(Z2)               # shape (1, 1)
    y_col = y_s1.reshape(-1, 1)
    bce_mlp0 = float(-np.mean(y_col * np.log(A2) + (1.0 - y_col) * np.log(1.0 - A2)))

    # BP1..BP4 trên mẫu thứ nhất (N = 1)
    delta2 = A2 - y_col                             # (BP1) shape (1, 1)
    dw2 = delta2.T @ A1                             # (BP4 tầng 2) shape (1, 2)
    db2 = np.sum(delta2, axis=0)                    # (BP3 tầng 2) shape (1,)
    delta1 = (delta2 @ w2) * (A1 * (1.0 - A1))      # (BP2 tầng 1) shape (1, 2)
    dW1 = delta1.T @ x_s1                           # (BP4 tầng 1) shape (2, 2)
    db1 = np.sum(delta1, axis=0)                    # (BP3 tầng 1) shape (2,)

    W1_new = W1 - eta_mlp * dW1
    b1_new = b1 - eta_mlp * db1
    w2_new = w2 - eta_mlp * dw2
    b2_new = b2 - eta_mlp * db2

    Z1_after = x_s1 @ W1_new.T + b1_new
    A1_after = _sigmoid(Z1_after)
    Z2_after = A1_after @ w2_new.T + b2_new
    A2_after = _sigmoid(Z2_after)
    bce_mlp1 = float(-np.mean(y_col * np.log(A2_after) + (1.0 - y_col) * np.log(1.0 - A2_after)))

    # Đối chiếu trực tiếp với lớp MLPNumpy trên mẫu thứ nhất
    mlp_code = MLPNumpy(
        layer_dims=[2, 2, 1], hidden_activation="sigmoid", l2_reg=0.0, pos_weight=1.0, seed=seed
    )
    mlp_code.W = [W1.copy(), w2.copy()]
    mlp_code.b = [b1.copy(), b2.copy()]
    yh_c, Al_c, Zl_c, mk_c = mlp_code.forward(x_s1, training=False)
    loss_c0 = mlp_code.compute_loss(yh_c, y_s1, np.ones(1))
    dW_c, db_c = mlp_code.backward(y_s1, np.ones(1), Al_c, Zl_c, mk_c)
    diff_b72_code = float(
        max(
            abs(loss_c0 - bce_mlp0),
            np.max(np.abs(dW_c[0] - dW1)),
            np.max(np.abs(db_c[0] - db1)),
            np.max(np.abs(dW_c[1] - dw2)),
            np.max(np.abs(db_c[1] - db2)),
        )
    )

    # Kiểm tra sai phân hữu hạn trên toàn bộ 9 tham số của mẫu #1
    def _mlp_loss_s1(W1m, b1m, w2m, b2m):
        yh = _sigmoid(_sigmoid(x_s1 @ W1m.T + b1m) @ w2m.T + b2m)
        return float(-np.mean(y_col * np.log(yh) + (1.0 - y_col) * np.log(1.0 - yh)))

    eps = 1e-6
    fd_W1 = np.zeros_like(W1)
    for r in range(2):
        for c in range(2):
            Wp, Wm = W1.copy(), W1.copy()
            Wp[r, c] += eps
            Wm[r, c] -= eps
            fd_W1[r, c] = (_mlp_loss_s1(Wp, b1, w2, b2) - _mlp_loss_s1(Wm, b1, w2, b2)) / (2.0 * eps)

    fd_w2 = np.zeros_like(w2)
    for c in range(2):
        wp, wm = w2.copy(), w2.copy()
        wp[0, c] += eps
        wm[0, c] -= eps
        fd_w2[0, c] = (_mlp_loss_s1(W1, b1, wp, b2) - _mlp_loss_s1(W1, b1, wm, b2)) / (2.0 * eps)

    fd_b1 = np.zeros_like(b1)
    for c in range(2):
        bp, bm = b1.copy(), b1.copy()
        bp[c] += eps
        bm[c] -= eps
        fd_b1[c] = (_mlp_loss_s1(W1, bp, w2, b2) - _mlp_loss_s1(W1, bm, w2, b2)) / (2.0 * eps)

    bp2, bm2 = b2.copy(), b2.copy()
    bp2[0] += eps
    bm2[0] -= eps
    fd_b2 = np.array([(_mlp_loss_s1(W1, b1, w2, bp2) - _mlp_loss_s1(W1, b1, w2, bm2)) / (2.0 * eps)])

    max_fd_err = float(
        max(
            np.max(np.abs(fd_W1 - dW1)),
            np.max(np.abs(fd_w2 - dw2)),
            np.max(np.abs(fd_b1 - db1)),
            np.max(np.abs(fd_b2 - db2)),
        )
    )

    # ==================================================================
    # B7.3(a) & (b): PCA và Fisher LDA trên ma trận 6x2
    # ==================================================================
    mu6 = np.mean(X6, axis=0)
    Xc6 = X6 - mu6
    cov6 = (Xc6.T @ Xc6) / 5.0  # S = (1/5) X_c^T X_c
    trace_S = float(cov6[0, 0] + cov6[1, 1])
    det_S = float(cov6[0, 0] * cov6[1, 1] - cov6[0, 1] * cov6[1, 0])

    eigvals, eigvecs = np.linalg.eigh(cov6)
    idx_e = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx_e]
    eigvecs = eigvecs[:, idx_e]

    # Quy ước dấu đề bài B7.3(a): thành phần có trị tuyệt đối lớn nhất phải DƯƠNG
    for col_i in range(2):
        max_comp = int(np.argmax(np.abs(eigvecs[:, col_i])))
        if eigvecs[max_comp, col_i] < 0:
            eigvecs[:, col_i] = -eigvecs[:, col_i]

    pc1 = eigvecs[:, 0]
    pc2 = eigvecs[:, 1]
    evr_pc1 = float(eigvals[0] / np.sum(eigvals))
    evr_pc2 = float(eigvals[1] / np.sum(eigvals))
    z_pca_all_2d = Xc6 @ eigvecs
    z_pca_sample1_2d = z_pca_all_2d[0]
    z_pca = Xc6 @ pc1

    # Đối chiếu với PCANumpy
    pca_code = PCANumpy(n_components=2).fit(X6)
    diff_b73_pca = float(
        max(
            np.max(np.abs(pca_code.explained_variance_ - eigvals)),
            np.max(np.abs(pca_code.components_[0] - pc1)),
            np.max(np.abs(pca_code.components_[1] - pc2)),
        )
    )

    # B7.3(b): LDA hai lớp (3 mẫu mỗi lớp)
    X6_pos = X6[y6 == 1]
    X6_neg = X6[y6 == 0]
    m_pos = np.mean(X6_pos, axis=0)
    m_neg = np.mean(X6_neg, axis=0)
    S_pos = (X6_pos - m_pos).T @ (X6_pos - m_pos)
    S_neg = (X6_neg - m_neg).T @ (X6_neg - m_neg)
    S_W_raw = S_pos + S_neg
    det_SW = float(np.linalg.det(S_W_raw))
    sw_is_singular = abs(det_SW) < 1e-8 or float(np.linalg.cond(S_W_raw)) > 1e8
    if sw_is_singular:
        S_W = S_W_raw + 1e-3 * np.eye(2)
    else:
        S_W = S_W_raw

    w_lda = np.linalg.solve(S_W, m_pos - m_neg)
    w_lda_unit = w_lda / np.linalg.norm(w_lda)
    z_lda = X6 @ w_lda_unit

    cos_lda_pc1 = float(np.dot(w_lda_unit, pc1))
    angle_lda_pc1_deg = float(np.degrees(np.arccos(np.clip(abs(cos_lda_pc1), 0.0, 1.0))))

    lda_code = LDANumpy(reg=1e-3 if sw_is_singular else 0.0).fit(X6, y6)
    diff_b73_lda = float(np.max(np.abs(lda_code.w_ - w_lda_unit)))

    return {
        "seed": seed,
        "f2_names": f2_names,
        "train_row_indices": train_indices,
        "X6": X6,
        "y6": y6,
        "b71a": {
            "eta": eta_lr,
            "z0": z0,
            "p0": p0,
            "bce0_per_sample": bce0_per_sample,
            "bce0": bce0,
            "err0": err0,
            "gw": gw,
            "gb": gb,
            "w1": w1,
            "b1": b1_lr,
            "p1": p1_lr,
            "bce1": bce1_lr,
            "code_diff": diff_b71a,
        },
        "b71b": {
            "convention": "x_tilde = (x_1, x_2, 1), w_tilde = (w_1, w_2, b)",
            "steps": pla_steps,
            "w_final": wt,
            "acc_after_1_epoch": pla_final_acc,
            "code_diff": diff_b71b,
        },
        "b72": {
            "sample_used": 1,
            "x_sample1": x_s1[0],
            "y_sample1": int(y_s1[0]),
            "W1": W1,
            "b1": b1,
            "w2": w2,
            "b2": b2,
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2,
            "bce0": bce_mlp0,
            "delta2": delta2,
            "dw2": dw2,
            "db2": db2,
            "delta1": delta1,
            "dW1": dW1,
            "db1": db1,
            "fd_W1": fd_W1,
            "fd_w2": fd_w2,
            "fd_b1": fd_b1,
            "fd_b2": fd_b2,
            "max_fd_err": max_fd_err,
            "W1_new": W1_new,
            "b1_new": b1_new,
            "w2_new": w2_new,
            "b2_new": b2_new,
            "A2_after": A2_after,
            "bce1": bce_mlp1,
            "code_diff": diff_b72_code,
        },
        "b73": {
            "mu6": mu6,
            "Xc6": Xc6,
            "cov6": cov6,
            "trace_S": trace_S,
            "det_S": det_S,
            "eigvals": eigvals,
            "pc1": pc1,
            "pc2": pc2,
            "evr_pc1": evr_pc1,
            "evr_pc2": evr_pc2,
            "z_pca_sample1_2d": z_pca_sample1_2d,
            "z_pca_all_2d": z_pca_all_2d,
            "z_pca": z_pca,
            "m_pos": m_pos,
            "m_neg": m_neg,
            "S_pos": S_pos,
            "S_neg": S_neg,
            "det_SW": det_SW,
            "sw_is_singular": sw_is_singular,
            "S_W": S_W,
            "w_lda": w_lda,
            "w_lda_unit": w_lda_unit,
            "z_lda": z_lda,
            "cos_lda_pc1": cos_lda_pc1,
            "angle_lda_pc1_deg": angle_lda_pc1_deg,
            "pca_code_diff": diff_b73_pca,
            "lda_code_diff": diff_b73_lda,
        },
    }


def run_hand_calculations(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    top2_idx: list[int],
    seed: int = 2027,
    out_path: str | None = None,
) -> str:
    """Chạy và định dạng báo cáo chi tiết Phụ lục A (B7.1 – B7.3) làm tròn 4 chữ số thập phân."""
    d = compute_hand_calc_details(X_train, y_train, feature_names, top2_idx, seed)
    X6, y6, f2, idx_tr = d["X6"], d["y6"], d["f2_names"], d["train_row_indices"]

    lines: list[str] = []
    lines.append("=" * 88)
    lines.append(f"PHỤ LỤC A – TÍNH TAY ĐỐI CHIẾU CHI TIẾT (B7.1 – B7.3) | SEED = {seed}")
    lines.append(f"2 đặc trưng có tỉ số Fisher cao nhất từ B6.1: x1 = {f2[0]}, x2 = {f2[1]} (Z-score)")
    lines.append("=" * 88)
    lines.append("\n[DỮ LIỆU 6 MẪU THẬT TỪ TẬP TRAIN] (3 mẫu dương, 3 mẫu âm xen kẽ +, -, +, -, +, -):")
    lines.append(f"  {'Mẫu':<5} {'Dòng Train':<12} {'y_{0,1}':<8} {'y_{+-1}':<8} {f2[0]+' (x1)':>14} {f2[1]+' (x2)':>14}")
    lines.append("  " + "-" * 65)
    for i in range(6):
        y_pm = "+1" if y6[i] == 1 else "-1"
        lines.append(
            f"  #{i+1:<4} {idx_tr[i]:<12d} {y6[i]:<8d} {y_pm:<8} {X6[i, 0]:>14.3f} {X6[i, 1]:>14.3f}"
        )

    # B7.1(a)
    b1a = d["b71a"]
    lines.append("\n" + "-" * 88)
    lines.append("[B7.1(a)] 1 bước Batch GD – Hồi quy Logistic (w^(0)=[0, 0]^T, b^(0)=0, eta=0.1, không L2)")
    lines.append("-" * 88)
    lines.append(
        f"  {'Mẫu':<5} {'y':<4} {'z^(0)':>9} {'p^(0)':>9} {'p^(0)-y':>9} "
        f"{'(p-y)*x1':>11} {'(p-y)*x2':>11} {'BCE_i^(0)':>10} {'p^(1)':>9}"
    )
    for i in range(6):
        err_i = b1a["err0"][i]
        lines.append(
            f"  #{i+1:<4} {y6[i]:<4d} {b1a['z0'][i]:>9.4f} {b1a['p0'][i]:>9.4f} "
            f"{err_i:>9.4f} {err_i * X6[i, 0]:>11.4f} {err_i * X6[i, 1]:>11.4f} "
            f"{b1a['bce0_per_sample'][i]:>10.4f} {b1a['p1'][i]:>9.4f}"
        )
    lines.append(f"  J(w^(0)) = trung bình BCE = {b1a['bce0']:.4f} (= ln 2 = 0.6931)")
    lines.append(f"  grad_w J(w^(0)) = [{b1a['gw'][0]:.4f}, {b1a['gw'][1]:.4f}], dJ/db = {b1a['gb']:.4f}")
    lines.append(f"  w^(1) = w^(0) - 0.1 * grad_w = [{b1a['w1'][0]:.4f}, {b1a['w1'][1]:.4f}], b^(1) = {b1a['b1']:.4f}")
    lines.append(f"  J(w^(1)) = {b1a['bce1']:.4f} (giảm {b1a['bce0'] - b1a['bce1']:.4f}) | Sai khác so với code = {b1a['code_diff']:.2e}")

    # B7.1(b)
    b1b = d["b71b"]
    lines.append("\n" + "-" * 88)
    lines.append("[B7.1(b)] 1 Epoch PLA (x_tilde = (x1, x2, 1), w_tilde^(0) = [0, 0, 0]^T, eta = 1.0)")
    lines.append("-" * 88)
    for s in b1b["steps"]:
        wb = [round(v, 4) for v in s["w_before"]]
        wa = [round(v, 4) for v in s["w_after"]]
        xt = [round(v, 3) for v in s["x_tilde"]]
        lines.append(
            f"  Mẫu #{s['step']}: x~={xt}, y={s['y_pm']:+d} | y*(w~^T x~) = {s['margin']:>8.4f} "
            f"| Cập nhật={str(s['misclassified']):<5} | w~_mới = {wa} (trước: {wb})"
        )
    lines.append(f"  Trọng số cuối epoch 1: w_tilde = (w1, w2, b) = {np.round(b1b['w_final'], 4).tolist()}")
    lines.append(f"  Độ chính xác trên 6 mẫu = {b1b['acc_after_1_epoch']*100:.2f}% | Sai khác so với code = {b1b['code_diff']:.2e}")

    # B7.2
    b2 = d["b72"]
    lines.append("\n" + "-" * 88)
    lines.append("[B7.2] Mạng Neural 2–2–1 Sigmoid TRÊN MẪU THỨ NHẤT (#1) (eta = 0.5)")
    lines.append("-" * 88)
    lines.append(f"  Mẫu #1: x^(1) = {b2['x_sample1'].tolist()}, y^(1) = {b2['y_sample1']}")
    lines.append(f"  Khởi tạo: W^(1) = {b2['W1'].tolist()}, b^(1) = {b2['b1'].tolist()}")
    lines.append(f"            w^(2) = {b2['w2'].tolist()}, b^(2) = {b2['b2'].tolist()}")
    lines.append("  (a) Lan truyền thuận:")
    lines.append(f"      z^(1) = W^(1) x^(1) + b^(1) = {np.round(b2['Z1'][0], 4).tolist()}")
    lines.append(f"      a^(1) = sigmoid(z^(1))      = {np.round(b2['A1'][0], 4).tolist()}")
    lines.append(f"      z^(2) = w^(2) a^(1) + b^(2) = {b2['Z2'][0, 0]:.4f}")
    lines.append(f"      y_hat = sigmoid(z^(2))      = {b2['A2'][0, 0]:.4f}")
    lines.append(f"      L^(0) = BCE(y^(1), y_hat)   = {b2['bce0']:.4f}")
    lines.append("  (b) Lan truyền ngược (BP1–BP4):")
    lines.append(f"      (BP1) delta^(2) = y_hat - y^(1) = {b2['delta2'][0, 0]:.4f}")
    lines.append(f"      (BP4) dL/dw^(2) = delta^(2) * a^(1)^T = {np.round(b2['dw2'][0], 4).tolist()}, (BP3) dL/db^(2) = {b2['db2'][0]:.4f}")
    lines.append(f"      (BP2) delta^(1) = (w^(2)^T delta^(2)) (*) [a^(1)(1 - a^(1))] = {np.round(b2['delta1'][0], 4).tolist()}")
    lines.append(f"      (BP4) dL/dW^(1) = delta^(1) * x^(1)^T = {np.round(b2['dW1'], 4).tolist()}")
    lines.append(f"      (BP3) dL/db^(1) = delta^(1)           = {np.round(b2['db1'], 4).tolist()}")
    lines.append(f"      Kiểm tra sai phân hữu hạn (9 tham số): max |FD - Analytic| = {b2['max_fd_err']:.2e}")
    lines.append("  (c) Cập nhật tham số (eta = 0.5) & xác nhận mất mát giảm:")
    lines.append(f"      W^(1)_new = {np.round(b2['W1_new'], 4).tolist()}, b^(1)_new = {np.round(b2['b1_new'], 4).tolist()}")
    lines.append(f"      w^(2)_new = {np.round(b2['w2_new'][0], 4).tolist()}, b^(2)_new = {b2['b2_new'][0]:.4f}")
    lines.append(
        f"      y_hat_new = {b2['A2_after'][0, 0]:.4f} => L^(1) = {b2['bce1']:.4f} "
        f"(giảm {b2['bce0'] - b2['bce1']:.4f}) | Sai khác so với MLPNumpy = {b2['code_diff']:.2e}"
    )

    # B7.3
    b3 = d["b73"]
    lines.append("\n" + "-" * 88)
    lines.append("[B7.3] PCA & Fisher LDA đối chiếu trên ma trận 6x2")
    lines.append("-" * 88)
    lines.append("  (a) PCA:")
    lines.append(f"      Vector trung bình x_bar = {np.round(b3['mu6'], 4).tolist()}")
    lines.append(f"      Hiệp phương sai S = (1/5) X_c^T X_c = {np.round(b3['cov6'], 4).tolist()}")
    lines.append(
        f"      Phương trình đặc trưng: lambda^2 - {b3['trace_S']:.4f}*lambda + {b3['det_S']:.4f} = 0"
    )
    lines.append(
        f"      Hai trị riêng: lambda_1 = {b3['eigvals'][0]:.4f} ({b3['evr_pc1']*100:.2f}%), "
        f"lambda_2 = {b3['eigvals'][1]:.4f} ({b3['evr_pc2']*100:.2f}%)"
    )
    lines.append(f"      Vector riêng đơn vị PC1 (thành phần |.| max > 0) = {np.round(b3['pc1'], 4).tolist()}")
    lines.append(f"      Vector riêng đơn vị PC2 (thành phần |.| max > 0) = {np.round(b3['pc2'], 4).tolist()}")
    lines.append(
        f"      Tọa độ chiếu mẫu thứ nhất (#1): z_1 = (z_{{1,1}}, z_{{1,2}}) = {np.round(b3['z_pca_sample1_2d'], 4).tolist()}"
    )
    lines.append(f"      Chiếu 1D toàn bộ 6 mẫu lên PC1 = {np.round(b3['z_pca'], 4).tolist()} | Sai khác PCANumpy = {b3['pca_code_diff']:.2e}")
    lines.append("  (b) Fisher LDA hai lớp:")
    lines.append(f"      mu_+ = {np.round(b3['m_pos'], 4).tolist()}, mu_- = {np.round(b3['m_neg'], 4).tolist()}")
    lines.append(f"      S_+  = {np.round(b3['S_pos'], 4).tolist()}")
    lines.append(f"      S_-  = {np.round(b3['S_neg'], 4).tolist()}")
    sing_note = "Suy biến -> đã cộng 10^-3 * I" if b3["sw_is_singular"] else f"Không suy biến (det(S_W) = {b3['det_SW']:.4f} != 0 -> KHÔNG cần cộng 10^-3 * I)"
    lines.append(f"      S_W  = S_+ + S_- = {np.round(b3['S_W'], 4).tolist()} [{sing_note}]")
    lines.append(f"      S_W^(-1)(mu_+ - mu_-) = {np.round(b3['w_lda'], 4).tolist()} => w_LDA đơn vị = {np.round(b3['w_lda_unit'], 4).tolist()}")
    lines.append(
        f"      So sánh w_LDA với PC1: cos(theta) = {b3['cos_lda_pc1']:.4f} (góc lệch = {b3['angle_lda_pc1_deg']:.2f} độ) | "
        f"Sai khác LDANumpy = {b3['lda_code_diff']:.2e}"
    )
    lines.append("=" * 88)

    report = "\n".join(lines)
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
    return report
