"""
src/perceptron.py
Khối B4 (Chương 4 Phần 2 của báo cáo – theo bài giảng Chương 2):
- B4.1: Nhãn y in {-1, +1}, vector mở rộng x_tilde = (x, 1), trọng số mở rộng w_tilde = (w, b),
        khởi tạo w_tilde^(0) = 0, điều kiện mẫu sai y_i (w_tilde^T x_tilde_i) <= 0 (kể cả g = 0),
        hàm tiêu chuẩn Perceptron J_P(w_tilde) = sum_{i in M} (-y_i w_tilde^T x_tilde_i).
- B4.2: Kiểm chứng tính không tách tuyến tính bằng Quy hoạch tuyến tính (LP, Boyd & Vandenberghe [3, §8.6.1]),
        giải thích sự dao động của PLA thuần và động lực dùng thuật toán Pocket (Gallant, 1990).
- B4.3: Thử nghiệm có vs không chuẩn hóa Z-score, Pocket 0-1 thô vs Pocket cân bằng lớp (giải thích
        hiện tượng lớp đa số lấn át tiêu chí đếm lỗi), >= 5 seed xáo trộn (mean +- std trên Validation),
        và chứng minh tính bất biến theo tốc độ học eta khi w_tilde^(0) = 0.
- B4.4: Huấn luyện mô hình 2D phục vụ trực quan hóa vùng quyết định (PLA/Pocket vs Logistic vs MLP).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def augment_bias_last(X: np.ndarray) -> np.ndarray:
    """Tạo vector mở rộng x_tilde = (x, 1) khớp chính xác đề bài B4.1 & B7.1b và Slide Chương 2."""
    ones = np.ones((X.shape[0], 1), dtype=np.float64)
    return np.hstack([X, ones])


def to_pm_one(y: np.ndarray) -> np.ndarray:
    """Chuyển nhãn {0, 1} sang {-1, +1}."""
    return np.where(y == 1, 1, -1).astype(np.int64)


class PerceptronPLA:
    """Thuật toán học Perceptron cơ bản (PLA): w_tilde^(0) = 0, x_tilde = (x, 1)."""

    def __init__(self, eta: float = 1.0, max_epochs: int = 50, seed: int = 2027) -> None:
        self.eta = eta
        self.max_epochs = max_epochs
        self.seed = seed
        self.w_tilde_: np.ndarray | None = None
        self.error_history_: list[int] = []
        self.jp_loss_history_: list[float] = []
        self.converged_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PerceptronPLA":
        rng = np.random.default_rng(self.seed)
        Xt = augment_bias_last(X)
        yt = to_pm_one(y)
        n, d1 = Xt.shape
        w = np.zeros(d1, dtype=np.float64)
        self.error_history_ = []
        self.jp_loss_history_ = []
        self.converged_ = False

        for _ in range(self.max_epochs):
            perm = rng.permutation(n)
            for i in perm:
                xi = Xt[i]
                yi = yt[i]
                if yi * np.dot(w, xi) <= 0.0:
                    w = w + self.eta * yi * xi

            margins = yt * (Xt @ w)
            mis = margins <= 0.0
            n_err = int(np.sum(mis))
            jp = float(np.sum(-margins[mis])) / max(n, 1)
            self.error_history_.append(n_err)
            self.jp_loss_history_.append(jp)
            if n_err == 0:
                self.converged_ = True
                break

        self.w_tilde_ = w
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return augment_bias_last(X) @ self.w_tilde_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Điểm xếp hạng đơn điệu theo khoảng cách hình học có dấu tới siêu phẳng:
            s(x) = sigmoid( w_tilde^T x_tilde / ||w|| ),  ngưỡng 0,5 <=> g(x) > 0.
        Chuẩn hóa theo ||w|| tránh bão hòa sigmoid (điểm hòa = 1.0) làm sai lệch AP.
        """
        w_norm = float(np.linalg.norm(self.w_tilde_[:-1]))
        g = self.decision_function(X) / max(w_norm, 1e-12)
        return 1.0 / (1.0 + np.exp(-np.clip(g, -500.0, 500.0)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > 0.0).astype(np.int64)


class PocketPerceptron:
    """
    Thuật toán Pocket (Gallant, 1990) cho dữ liệu không tách tuyến tính:
    Lưu giữ nghiệm w_best có tổng lỗi (hoặc tổng lỗi có trọng số lớp) thấp nhất từng đạt được.
    """

    def __init__(
        self,
        eta: float = 1.0,
        max_epochs: int = 60,
        class_balanced: bool = True,
        checks_per_epoch: int = 4,
        seed: int = 2027,
    ) -> None:
        self.eta = eta
        self.max_epochs = max_epochs
        self.class_balanced = class_balanced
        self.checks_per_epoch = max(1, checks_per_epoch)
        self.seed = seed
        self.w_tilde_: np.ndarray | None = None
        self.best_error_history_: list[int] = []
        self.best_weighted_error_history_: list[float] = []
        self.epoch_error_history_: list[int] = []
        self.epoch_weighted_error_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PocketPerceptron":
        rng = np.random.default_rng(self.seed)
        Xt = augment_bias_last(X)
        yt = to_pm_one(y)
        n, d1 = Xt.shape
        w = np.zeros(d1, dtype=np.float64)

        if self.class_balanced:
            n_pos = max(int(np.sum(yt == 1)), 1)
            n_neg = max(int(np.sum(yt == -1)), 1)
            sw = np.where(yt == 1, n_neg / n_pos, 1.0)
        else:
            sw = np.ones(n, dtype=np.float64)

        total_sw = float(np.sum(sw))
        best_w = w.copy()
        best_score = total_sw
        best_count = n
        self.best_error_history_ = []
        self.best_weighted_error_history_ = []
        self.epoch_error_history_ = []
        self.epoch_weighted_error_history_ = []

        check_interval = max(n // self.checks_per_epoch, 1)

        for _ in range(self.max_epochs):
            perm = rng.permutation(n)
            for step_k, i in enumerate(perm, start=1):
                xi = Xt[i]
                yi = yt[i]
                if yi * np.dot(w, xi) <= 0.0:
                    w = w + self.eta * sw[i] * yi * xi

                if step_k % check_interval == 0 or step_k == n:
                    mis_now = (yt * (Xt @ w)) <= 0.0
                    sc_now = float(np.sum(sw[mis_now]))
                    if sc_now < best_score:
                        best_score = sc_now
                        best_count = int(np.sum(mis_now))
                        best_w = w.copy()

            mis_ep = (yt * (Xt @ w)) <= 0.0
            n_err = int(np.sum(mis_ep))
            sc_ep = float(np.sum(sw[mis_ep]))
            self.epoch_error_history_.append(n_err)
            self.epoch_weighted_error_history_.append(sc_ep / max(total_sw, 1e-12))
            self.best_error_history_.append(best_count)
            self.best_weighted_error_history_.append(best_score / max(total_sw, 1e-12))
            if n_err == 0:
                break

        self.w_tilde_ = best_w
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return augment_bias_last(X) @ self.w_tilde_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Điểm xếp hạng đơn điệu theo khoảng cách hình học có dấu tới siêu phẳng:
            s(x) = sigmoid( w_tilde^T x_tilde / ||w|| ),  ngưỡng 0,5 <=> g(x) > 0.
        Chuẩn hóa theo ||w|| tránh bão hòa sigmoid (điểm hòa = 1.0) làm sai lệch AP.
        """
        w_norm = float(np.linalg.norm(self.w_tilde_[:-1]))
        g = self.decision_function(X) / max(w_norm, 1e-12)
        return 1.0 / (1.0 + np.exp(-np.clip(g, -500.0, 500.0)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > 0.0).astype(np.int64)


def check_linear_separability_lp(
    X: np.ndarray, y: np.ndarray, max_samples: int = 4000, seed: int = 2027
) -> dict:
    """
    B4.2: Kiểm tra tính khả tách tuyến tính bằng Quy hoạch tuyến tính (Boyd & Vandenberghe [3, §8.6.1]):
        Tìm w_tilde sao cho y_i * (w_tilde^T x_tilde_i) >= 1, với mọi i = 1..N.
    Nếu hệ bất đẳng thức vô nghiệm -> tập dữ liệu chắc chắn KHÔNG tách tuyến tính.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) + len(neg_idx) > max_samples:
        pos_keep = pos_idx[: min(len(pos_idx), max_samples // 2)]
        n_neg_keep = max_samples - len(pos_keep)
        neg_keep = rng.choice(neg_idx, size=min(len(neg_idx), n_neg_keep), replace=False)
        sel = np.concatenate([pos_keep, neg_keep])
    else:
        sel = np.arange(len(y))

    Xt = augment_bias_last(X[sel])
    yt = to_pm_one(y[sel])
    A_ub = -(yt[:, None] * Xt)
    b_ub = -np.ones(len(sel), dtype=np.float64)
    c = np.zeros(Xt.shape[1], dtype=np.float64)

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    return {
        "n_checked": int(len(sel)),
        "is_linearly_separable": bool(res.success),
        "lp_status": int(res.status),
        "lp_message": str(res.message),
    }


def check_eta_invariance(X: np.ndarray, y: np.ndarray, seed: int = 2027) -> dict:
    """
    B4.3: Kiểm chứng tính bất biến của quỹ đạo phân loại PLA đối với tốc độ học eta > 0
    khi khởi tạo w_tilde^(0) = 0:
        w_tilde^(t)(eta) = eta * w_tilde^(t)(1) => dấu sign(w_tilde^T x_tilde) trùng khít 100%.
    """
    p1 = PerceptronPLA(eta=1.0, max_epochs=5, seed=seed).fit(X, y)
    p2 = PerceptronPLA(eta=10.0, max_epochs=5, seed=seed).fit(X, y)
    n1 = float(np.linalg.norm(p1.w_tilde_))
    n2 = float(np.linalg.norm(p2.w_tilde_))
    ratio_err = float(np.linalg.norm(p2.w_tilde_ - 10.0 * p1.w_tilde_))
    cos_sim = float(np.dot(p1.w_tilde_, p2.w_tilde_) / max(n1 * n2, 1e-12))
    pred_match = float(np.mean(p1.predict(X) == p2.predict(X)))
    return {
        "norm_w_eta1": n1,
        "norm_w_eta10": n2,
        "norm_ratio": float(n2 / max(n1, 1e-12)),
        "weight_scale_diff_norm": ratio_err,
        "cosine_similarity": cos_sim,
        "prediction_agreement": pred_match,
        "w_eta1": p1.w_tilde_,
        "w_eta10": p2.w_tilde_,
    }
