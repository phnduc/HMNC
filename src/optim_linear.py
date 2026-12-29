"""
src/optim_linear.py
Khối B3 (Chương 4 Phần 1 của báo cáo):
- B3.1: Hồi quy Logistic nhị phân với Weighted Binary Cross-Entropy + chính quy hóa L2
        (chỉ phạt vector trọng số w, không phạt độ chệch b).
- B3.2: Cài đặt 6 thuật toán tối ưu Chương 1 (Batch GD, SGD, Mini-batch GD, Momentum gamma=0.9,
        Nesterov NAG, Adam); thí nghiệm đối chứng cùng điểm khởi tạo & cùng tốc độ học eta theo
        số lần cập nhật (updates) và số bước cần để đạt cùng ngưỡng mất mát mục tiêu.
- B3.3: Khảo sát >= 4 giá trị eta theo thang logarit (hội tụ chậm, tốt, dao động, phân kỳ);
        so sánh có vs không chuẩn hóa Z-score kèm tính số điều kiện Hessian kappa = lambda_max / lambda_min.
- B3.4: Kiểm tra gradient bằng sai phân hữu hạn trung tâm (< 1e-6) và đối chiếu khớp chính xác hệ số L2
        với sklearn.linear_model.LogisticRegression trên tập Validation (sai khác <= 0,005).
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def compute_sample_weights(y: np.ndarray, pos_weight: float | None = None) -> np.ndarray:
    """Trọng số lớp s_i cho Weighted BCE: cân bằng đóng góp giữa lớp thiểu số và đa số."""
    if pos_weight is None:
        n_pos = max(int(np.sum(y == 1)), 1)
        n_neg = max(int(np.sum(y == 0)), 1)
        pos_weight = n_neg / n_pos
    return np.where(y == 1, pos_weight, 1.0).astype(np.float64)


def weighted_bce_loss_and_grad(
    w: np.ndarray,
    b: float,
    X: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray,
    l2_reg: float = 1e-4,
) -> tuple[float, np.ndarray, float]:
    """
    Tính hàm mất mát Weighted BCE + L2 (chỉ phạt w, không phạt b) và gradient giải tích:
        J(w, b) = -(1/N) sum_{i=1}^N s_i [y_i ln(p_i) + (1 - y_i) ln(1 - p_i)] + (lambda/2) ||w||_2^2
        nabla_w J = (1/N) X^T (s * (p - y)) + lambda * w
        dJ/db     = (1/N) sum_{i=1}^N s_i (p_i - y_i)
    """
    n = X.shape[0]
    z = X @ w + b
    p = sigmoid(z)
    eps = 1e-15
    p_clip = np.clip(p, eps, 1.0 - eps)

    bce = -np.mean(sample_weights * (y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    loss = float(bce + 0.5 * l2_reg * np.dot(w, w))

    err = sample_weights * (p - y)
    grad_w = (X.T @ err) / n + l2_reg * w
    grad_b = float(np.mean(err))
    return loss, grad_w, grad_b


def compute_hessian_condition_number(
    X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-4, pos_weight: float = 5.0
) -> dict:
    """
    B3.3: Tính số điều kiện kappa = lambda_max / lambda_min của ma trận Hessian tại w = 0, b = 0:
        H = (1/N) X^T diag(s_i * p_i * (1 - p_i)) X + lambda * I
    Giải thích hình học vì sao không chuẩn hóa Z-score tạo thung lũng hẹp làm GD dao động/phân kỳ.
    """
    n, d = X.shape
    sw = compute_sample_weights(y, pos_weight=pos_weight)
    # Tại w = 0, b = 0 => p_i = 0.5 => p_i (1 - p_i) = 0.25
    weights_diag = 0.25 * sw / n
    Xw = X * np.sqrt(weights_diag)[:, None]
    H = (Xw.T @ Xw) + l2_reg * np.eye(d)
    eigvals = np.linalg.eigvalsh(H)
    l_min = float(max(eigvals[0], 1e-15))
    l_max = float(eigvals[-1])
    return {
        "lambda_min": l_min,
        "lambda_max": l_max,
        "condition_number_kappa": l_max / l_min,
        "max_step_bound_2_over_L": 2.0 / max(l_max, 1e-15),
    }


class LogisticRegressionGD:
    """Hồi quy Logistic tự cài đặt hoàn toàn bằng NumPy với 6 biến thể Gradient Descent."""

    def __init__(
        self,
        optimizer: str = "adam",
        lr: float = 0.05,
        epochs: int = 80,
        batch_size: int = 1024,
        l2_reg: float = 1e-4,
        beta: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        pos_weight: float | None = None,
        init_w: np.ndarray | None = None,
        init_b: float = 0.0,
        record_every_update: bool = False,
        seed: int = 2027,
    ) -> None:
        self.optimizer = optimizer.lower()
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_reg = l2_reg
        self.beta = beta
        self.beta2 = beta2
        self.eps = eps
        self.pos_weight = pos_weight
        self.init_w = init_w
        self.init_b = init_b
        self.record_every_update = record_every_update
        self.seed = seed

        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.loss_history_: list[float] = []
        self.val_loss_history_: list[float] = []
        self.time_history_: list[float] = []
        self.grad_norm_history_: list[float] = []
        self.update_loss_history_: list[float] = []
        self.n_updates_: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        max_steps_per_epoch: int | None = None,
    ) -> "LogisticRegressionGD":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.w_ = np.zeros(d, dtype=np.float64) if self.init_w is None else self.init_w.astype(np.float64).copy()
        self.b_ = float(self.init_b)

        sw_train = compute_sample_weights(y, self.pos_weight)
        sw_val = compute_sample_weights(y_val, self.pos_weight) if y_val is not None else None

        v_w = np.zeros(d, dtype=np.float64)
        v_b = 0.0
        m_w = np.zeros(d, dtype=np.float64)
        m_b = 0.0
        s_w = np.zeros(d, dtype=np.float64)
        s_b = 0.0
        step_t = 0

        self.loss_history_ = []
        self.val_loss_history_ = []
        self.time_history_ = []
        self.grad_norm_history_ = []
        self.update_loss_history_ = []
        self.n_updates_ = 0
        t0 = time.perf_counter()

        if self.record_every_update:
            l0, _, _ = weighted_bce_loss_and_grad(self.w_, self.b_, X, y, sw_train, self.l2_reg)
            self.update_loss_history_.append(l0)

        for _ in range(self.epochs):
            if self.optimizer in ("batch_gd", "batch_momentum", "batch_nag", "batch_adam"):
                if self.optimizer == "batch_nag":
                    w_look = self.w_ - self.beta * v_w
                    b_look = self.b_ - self.beta * v_b
                    _, gw, gb = weighted_bce_loss_and_grad(w_look, b_look, X, y, sw_train, self.l2_reg)
                    v_w = self.beta * v_w + self.lr * gw
                    v_b = self.beta * v_b + self.lr * gb
                    self.w_ -= v_w
                    self.b_ -= v_b
                elif self.optimizer == "batch_momentum":
                    _, gw, gb = weighted_bce_loss_and_grad(self.w_, self.b_, X, y, sw_train, self.l2_reg)
                    v_w = self.beta * v_w + self.lr * gw
                    v_b = self.beta * v_b + self.lr * gb
                    self.w_ -= v_w
                    self.b_ -= v_b
                elif self.optimizer == "batch_adam":
                    step_t += 1
                    _, gw, gb = weighted_bce_loss_and_grad(self.w_, self.b_, X, y, sw_train, self.l2_reg)
                    m_w = self.beta * m_w + (1.0 - self.beta) * gw
                    m_b = self.beta * m_b + (1.0 - self.beta) * gb
                    s_w = self.beta2 * s_w + (1.0 - self.beta2) * (gw ** 2)
                    s_b = self.beta2 * s_b + (1.0 - self.beta2) * (gb ** 2)
                    m_wh = m_w / (1.0 - self.beta ** step_t)
                    m_bh = m_b / (1.0 - self.beta ** step_t)
                    s_wh = s_w / (1.0 - self.beta2 ** step_t)
                    s_bh = s_b / (1.0 - self.beta2 ** step_t)
                    self.w_ -= self.lr * m_wh / (np.sqrt(s_wh) + self.eps)
                    self.b_ -= self.lr * m_bh / (np.sqrt(s_bh) + self.eps)
                else:
                    _, gw, gb = weighted_bce_loss_and_grad(self.w_, self.b_, X, y, sw_train, self.l2_reg)
                    self.w_ -= self.lr * gw
                    self.b_ -= self.lr * gb

                self.n_updates_ += 1
                if self.record_every_update:
                    lu, _, _ = weighted_bce_loss_and_grad(self.w_, self.b_, X, y, sw_train, self.l2_reg)
                    self.update_loss_history_.append(lu)
            else:
                bs = 1 if self.optimizer == "sgd" else self.batch_size
                perm = rng.permutation(n)
                steps = 0
                for start in range(0, n, bs):
                    idx = perm[start : start + bs]
                    Xb, yb, swb = X[idx], y[idx], sw_train[idx]

                    if self.optimizer == "nag":
                        w_look = self.w_ - self.beta * v_w
                        b_look = self.b_ - self.beta * v_b
                        _, gw, gb = weighted_bce_loss_and_grad(w_look, b_look, Xb, yb, swb, self.l2_reg)
                        v_w = self.beta * v_w + self.lr * gw
                        v_b = self.beta * v_b + self.lr * gb
                        self.w_ -= v_w
                        self.b_ -= v_b
                    elif self.optimizer == "momentum":
                        _, gw, gb = weighted_bce_loss_and_grad(self.w_, self.b_, Xb, yb, swb, self.l2_reg)
                        v_w = self.beta * v_w + self.lr * gw
                        v_b = self.beta * v_b + self.lr * gb
                        self.w_ -= v_w
                        self.b_ -= v_b
                    elif self.optimizer == "adam":
                        step_t += 1
                        _, gw, gb = weighted_bce_loss_and_grad(self.w_, self.b_, Xb, yb, swb, self.l2_reg)
                        m_w = self.beta * m_w + (1.0 - self.beta) * gw
                        m_b = self.beta * m_b + (1.0 - self.beta) * gb
                        s_w = self.beta2 * s_w + (1.0 - self.beta2) * (gw ** 2)
                        s_b = self.beta2 * s_b + (1.0 - self.beta2) * (gb ** 2)

                        m_w_hat = m_w / (1.0 - self.beta ** step_t)
                        m_b_hat = m_b / (1.0 - self.beta ** step_t)
                        s_w_hat = s_w / (1.0 - self.beta2 ** step_t)
                        s_b_hat = s_b / (1.0 - self.beta2 ** step_t)

                        self.w_ -= self.lr * m_w_hat / (np.sqrt(s_w_hat) + self.eps)
                        self.b_ -= self.lr * m_b_hat / (np.sqrt(s_b_hat) + self.eps)
                    else:  # sgd or minibatch
                        _, gw, gb = weighted_bce_loss_and_grad(self.w_, self.b_, Xb, yb, swb, self.l2_reg)
                        self.w_ -= self.lr * gw
                        self.b_ -= self.lr * gb

                    self.n_updates_ += 1
                    steps += 1
                    if self.record_every_update:
                        lu, _, _ = weighted_bce_loss_and_grad(self.w_, self.b_, X, y, sw_train, self.l2_reg)
                        self.update_loss_history_.append(lu)
                    if max_steps_per_epoch is not None and steps >= max_steps_per_epoch:
                        break

            tr_loss, gw_full, gb_full = weighted_bce_loss_and_grad(
                self.w_, self.b_, X, y, sw_train, self.l2_reg
            )
            self.loss_history_.append(tr_loss)
            self.grad_norm_history_.append(float(np.sqrt(np.dot(gw_full, gw_full) + gb_full ** 2)))
            self.time_history_.append(time.perf_counter() - t0)
            if X_val is not None and y_val is not None and sw_val is not None:
                va_loss, _, _ = weighted_bce_loss_and_grad(
                    self.w_, self.b_, X_val, y_val, sw_val, self.l2_reg
                )
                self.val_loss_history_.append(va_loss)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(X @ self.w_ + self.b_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


def compare_gd_vs_momentum_same_init_lr(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    eta: float = 0.08,
    n_updates: int = 120,
    target_loss: float = 0.25,
    seed: int = 2027,
) -> dict:
    """
    B3.2: So sánh trực diện GD thường, Momentum (gamma=0.9), NAG (gamma=0.9) và Adam
    từ CÙNG điểm khởi tạo (w^(0), b^(0)) và CÙNG tốc độ học eta theo SỐ LẦN CẬP NHẬT.
    Báo cáo số lần cập nhật cần để chạm mức mất mát mục tiêu target_loss.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    w_init = rng.normal(0.0, 0.05, size=X_sub.shape[1])
    b_init = 0.0

    variants = [
        ("GD thường (Batch)", "batch_gd"),
        ("Momentum (γ=0.9)", "batch_momentum"),
        ("Nesterov NAG (γ=0.9)", "batch_nag"),
        ("Adam (β1=0.9, β2=0.999)", "batch_adam"),
    ]
    curves = {}
    rows = []
    for label, opt_code in variants:
        m = LogisticRegressionGD(
            optimizer=opt_code,
            lr=eta,
            epochs=n_updates,
            l2_reg=1e-4,
            beta=0.9,
            pos_weight=5.0,
            init_w=w_init,
            init_b=b_init,
            record_every_update=True,
            seed=seed,
        ).fit(X_sub, y_sub)
        uloss = np.array(m.update_loss_history_)
        curves[label] = uloss
        hit = np.where(uloss <= target_loss)[0]
        updates_needed = int(hit[0]) if len(hit) > 0 else -1
        pv = m.predict_proba(X_val)
        rows.append(
            {
                "Variant": label,
                "Optimizer_Code": opt_code,
                "Same_Init": True,
                "Same_LR_Eta": eta,
                "Total_Updates": n_updates,
                "Target_Loss": target_loss,
                "Updates_To_Target": updates_needed,
                "Init_Loss": round(float(uloss[0]), 5),
                "Final_Loss": round(float(uloss[-1]), 5),
                "Final_Grad_Norm": round(float(m.grad_norm_history_[-1]), 6),
                "Runtime_s": round(float(m.time_history_[-1]), 4),
                "Val_AP": round(float(average_precision_score(y_val, pv)), 5),
                "Val_ROC_AUC": round(float(roc_auc_score(y_val, pv)), 5),
            }
        )
    return {"curves": curves, "table": pd.DataFrame(rows), "target_loss": target_loss, "eta": eta}


def grad_check_logistic(
    X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-4, eps: float = 1e-6, seed: int = 2027
) -> float:
    return grad_check_logistic_detail(X, y, l2_reg=l2_reg, eps=eps, seed=seed)["rel_err"]


def grad_check_logistic_detail(
    X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-4, eps: float = 1e-6, seed: int = 2027
) -> dict:
    """
    B3.4(a): Kiểm tra gradient giải tích của Weighted BCE + L2 bằng sai phân hữu hạn trung tâm:
        rel_err = ||g_ana - g_num||_2 / (||g_ana||_2 + ||g_num||_2 + 1e-12) < 1e-6
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.1, size=X.shape[1])
    b = 0.05
    sw = compute_sample_weights(y, pos_weight=5.0)
    _, gw, gb = weighted_bce_loss_and_grad(w, b, X, y, sw, l2_reg)

    num_gw = np.zeros_like(w)
    for j in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        l_plus, _, _ = weighted_bce_loss_and_grad(w_plus, b, X, y, sw, l2_reg)
        l_minus, _, _ = weighted_bce_loss_and_grad(w_minus, b, X, y, sw, l2_reg)
        num_gw[j] = (l_plus - l_minus) / (2.0 * eps)

    l_bp, _, _ = weighted_bce_loss_and_grad(w, b + eps, X, y, sw, l2_reg)
    l_bm, _, _ = weighted_bce_loss_and_grad(w, b - eps, X, y, sw, l2_reg)
    num_gb = (l_bp - l_bm) / (2.0 * eps)

    g_ana = np.concatenate([gw, [gb]])
    g_num = np.concatenate([num_gw, [num_gb]])
    rel_err = float(np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-12))
    max_abs_err = float(np.max(np.abs(g_ana - g_num)))
    return {
        "rel_err": rel_err,
        "max_abs_err": max_abs_err,
        "norm_ana": float(np.linalg.norm(g_ana)),
        "norm_num": float(np.linalg.norm(g_num)),
        "passed_1e_6": bool(rel_err < 1e-6),
    }


def extract_logistic_feature_weights(model: LogisticRegressionGD, feature_names: list[str]) -> pd.DataFrame:
    """Trích xuất trọng số w_j và tỉ số chênh (Odds Ratio = exp(w_j)) để diễn giải mô hình tuyến tính."""
    w = model.w_
    odds = np.exp(np.clip(w, -20.0, 20.0))
    df_w = pd.DataFrame(
        {
            "Feature": feature_names,
            "Weight_w": w,
            "Abs_Weight": np.abs(w),
            "Odds_Ratio": odds,
            "Direction": np.where(w >= 0, "Tăng nguy cơ Fraud (+)", "Giảm nguy cơ Fraud (-)"),
        }
    ).sort_values("Abs_Weight", ascending=False)
    return df_w.reset_index(drop=True)
