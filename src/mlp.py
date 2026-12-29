"""
src/mlp.py
Khối B5 (Chương 5 của báo cáo – theo bài giảng Chương 3):
- B5.1: Mạng MLP tổng quát L tầng cài đặt hoàn toàn bằng phép nhân ma trận NumPy (không autograd):
        Z^(l) = A^(l-1) W^(l)T + b^(l), A^(l) = phi^(l)(Z^(l)); đầu ra Sigmoid + Weighted BCE + L2.
- B5.2: Lan truyền ngược BP1–BP4; kiểm tra gradient bằng sai phân hữu hạn trung tâm (< 1e-6)
        trên toàn bộ ma trận tham số cho ít nhất 2 kiến trúc (1 tầng ẩn và >= 2 tầng ẩn).
- B5.3: Khảo sát >= 3 cấu hình độ rộng/độ sâu; đối chứng khởi tạo zero/const vs Xavier (sqrt(2/(n_in+n_out)))
        và He (sqrt(2/n_in)); khảo sát Sigmoid/Tanh/ReLU và đo chuẩn gradient từng tầng ||dW^(l)||_F
        để chứng minh hiện tượng bão hòa & triệt tiêu đạo hàm (vanishing gradient).
- B5.4: Huấn luyện mini-batch phân tầng chính xác (true stratified partitioning không nhân bản mẫu dương);
        so sánh SGD mini-batch, Momentum, Adam; so sánh Không chính quy, L2, Early Stopping và Inverted Dropout.
"""

from __future__ import annotations

import copy
import time
import numpy as np
import pandas as pd


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _activate(z: np.ndarray, name: str) -> np.ndarray:
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return _sigmoid(z)
    raise ValueError(f"Hàm kích hoạt không hỗ trợ: {name}")


def _activate_deriv(z: np.ndarray, a: np.ndarray, name: str) -> np.ndarray:
    if name == "relu":
        return (z > 0.0).astype(np.float64)
    if name == "tanh":
        return 1.0 - a ** 2
    if name == "sigmoid":
        return a * (1.0 - a)
    raise ValueError(f"Hàm kích hoạt không hỗ trợ: {name}")


class MLPNumpy:
    """Mạng Neural nhiều lớp (MLP) tự cài đặt hoàn toàn bằng NumPy."""

    def __init__(
        self,
        layer_dims: list[int],
        hidden_activation: str = "relu",
        init_method: str = "he",
        optimizer: str = "adam",
        lr: float = 1e-3,
        l2_reg: float = 1e-4,
        dropout_rate: float = 0.0,
        epochs: int = 50,
        batch_size: int = 512,
        pos_weight: float | None = None,
        stratified_batch: bool = True,
        early_stopping: bool = True,
        patience: int = 8,
        seed: int = 2027,
    ) -> None:
        self.layer_dims = list(layer_dims)
        self.hidden_activation = hidden_activation.lower()
        self.init_method = init_method.lower()
        self.optimizer = optimizer.lower()
        self.lr = lr
        self.l2_reg = l2_reg
        self.dropout_rate = float(np.clip(dropout_rate, 0.0, 0.8))
        self.epochs = epochs
        self.batch_size = batch_size
        self.pos_weight = pos_weight
        self.stratified_batch = stratified_batch
        self.early_stopping = early_stopping
        self.patience = patience
        self.seed = seed

        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.train_loss_history_: list[float] = []
        self.val_loss_history_: list[float] = []
        self.hidden_diversity_history_: list[float] = []
        self.layer_grad_norms_history_: list[list[float]] = []
        self.best_epoch_: int = 0
        self.train_time_: float = 0.0

    def _init_params(self) -> None:
        """
        Khởi tạo tham số theo đúng bài giảng Chương 3 Phần 1 (Slide 45 & 48):
        - zero:   W^(l) = 0
        - const:  W^(l) = 0.1
        - xavier: W^(l) ~ N(0, 2 / (n_in + n_out))  [Glorot & Bengio, 2010]
        - he:     W^(l) ~ N(0, 2 / n_in) cho tầng ẩn ReLU [He et al., 2015], Xavier cho tầng ra Sigmoid.
        """
        rng = np.random.default_rng(self.seed)
        self.W = []
        self.b = []
        n_total_layers = len(self.layer_dims) - 1
        for l in range(1, len(self.layer_dims)):
            n_in = self.layer_dims[l - 1]
            n_out = self.layer_dims[l]
            if self.init_method == "zero":
                Wl = np.zeros((n_out, n_in), dtype=np.float64)
            elif self.init_method == "const":
                Wl = np.full((n_out, n_in), 0.1, dtype=np.float64)
            elif self.init_method == "xavier":
                std = np.sqrt(2.0 / (n_in + n_out))
                Wl = rng.normal(0.0, std, size=(n_out, n_in))
            else:  # he
                if l < n_total_layers:
                    std = np.sqrt(2.0 / n_in)
                else:
                    std = np.sqrt(2.0 / (n_in + n_out))
                Wl = rng.normal(0.0, std, size=(n_out, n_in))
            bl = np.zeros(n_out, dtype=np.float64)
            self.W.append(Wl)
            self.b.append(bl)

    def forward(
        self,
        X: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray | None]]:
        """
        Lan truyền thuận ma trận:
            Z^(l) = A^(l-1) @ W^(l).T + b^(l)
            A^(l) = phi^(l)(Z^(l)) (kèm Inverted Dropout trên tầng ẩn nếu training=True và dropout_rate > 0)
        """
        A_list = [X]
        Z_list = []
        masks: list[np.ndarray | None] = []
        A = X
        n_layers = len(self.W)
        use_drop = training and (self.dropout_rate > 0.0) and (rng is not None)
        keep_prob = 1.0 - self.dropout_rate

        for l in range(n_layers):
            Z = A @ self.W[l].T + self.b[l]
            Z_list.append(Z)
            if l < n_layers - 1:
                A = _activate(Z, self.hidden_activation)
                if use_drop:
                    mask = (rng.random(A.shape) < keep_prob).astype(np.float64) / keep_prob
                    A = A * mask
                    masks.append(mask)
                else:
                    masks.append(None)
            else:
                A = _sigmoid(Z)
                masks.append(None)
            A_list.append(A)
        return A, A_list, Z_list, masks

    def compute_loss(
        self, y_hat: np.ndarray, y: np.ndarray, sample_weights: np.ndarray
    ) -> float:
        eps = 1e-15
        p = np.clip(y_hat.ravel(), eps, 1.0 - eps)
        bce = -np.mean(sample_weights * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        l2_term = 0.5 * self.l2_reg * sum(float(np.sum(Wl ** 2)) for Wl in self.W)
        return float(bce + l2_term)

    def backward(
        self,
        y: np.ndarray,
        sample_weights: np.ndarray,
        A_list: list[np.ndarray],
        Z_list: list[np.ndarray],
        masks: list[np.ndarray | None] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Lan truyền ngược 4 phương trình BP1–BP4 (Chương 3 Phần 2 Slide 8–18):
          (BP1) delta^(L)   = (1/N) * s * (A^(L) - y)       [kết hợp đạo hàm BCE + Sigmoid rút gọn]
          (BP2) delta^(l)   = (delta^(l+1) @ W^(l+1)) * phi'(Z^(l)) [* mask^(l) nếu dùng Dropout]
          (BP3) db^(l)      = sum_i delta_i^(l)
          (BP4) dW^(l)      = delta^(l)^T @ A^(l-1) + lambda * W^(l)
        """
        n = y.shape[0]
        n_layers = len(self.W)
        dW = [np.zeros_like(Wl) for Wl in self.W]
        db = [np.zeros_like(bl) for bl in self.b]

        y_col = y.reshape(-1, 1)
        sw_col = sample_weights.reshape(-1, 1)
        delta = (sw_col * (A_list[-1] - y_col)) / n

        for l in range(n_layers - 1, -1, -1):
            dW[l] = delta.T @ A_list[l] + self.l2_reg * self.W[l]
            db[l] = np.sum(delta, axis=0)
            if l > 0:
                da_prev = delta @ self.W[l]
                if masks is not None and masks[l - 1] is not None:
                    da_prev = da_prev * masks[l - 1]
                    # A_list[l] đã nhân mask, nên tính đạo hàm từ Z_list[l-1] nguyên bản
                    a_raw = _activate(Z_list[l - 1], self.hidden_activation)
                    deriv = _activate_deriv(Z_list[l - 1], a_raw, self.hidden_activation)
                else:
                    deriv = _activate_deriv(Z_list[l - 1], A_list[l], self.hidden_activation)
                delta = da_prev * deriv

        return dW, db

    def _iter_batches(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator):
        """
        Chia mini-batch phân tầng chuẩn (True Stratified Partitioning):
        Phân hoạch đều cả chỉ số lớp dương và lớp âm vào B lô (không nhân bản thừa mẫu dương),
        đảm bảo mỗi lô đều chứa mẫu gian lận mà không làm lệch phân phối xác suất hậu nghiệm.
        """
        n = len(y)
        n_batches = max(int(np.ceil(n / self.batch_size)), 1)
        pos_idx = np.where(y == 1)[0].copy()
        neg_idx = np.where(y == 0)[0].copy()

        if not self.stratified_batch or len(pos_idx) == 0 or n_batches == 1:
            perm = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                yield perm[s : s + self.batch_size]
            return

        rng.shuffle(pos_idx)
        rng.shuffle(neg_idx)
        neg_splits = np.array_split(neg_idx, n_batches)

        if len(pos_idx) >= n_batches:
            pos_splits = np.array_split(pos_idx, n_batches)
        else:
            # Khi số mẫu dương ít hơn số lô (ví dụ thí nghiệm 10% nhãn ở R4), đảm bảo mỗi lô có >= 1 mẫu dương
            padded_pos = np.resize(pos_idx, n_batches)
            rng.shuffle(padded_pos)
            pos_splits = [[p] for p in padded_pos]

        for neg_b, pos_b in zip(neg_splits, pos_splits):
            batch = np.concatenate([neg_b, np.asarray(pos_b, dtype=np.int64)])
            rng.shuffle(batch)
            yield batch

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "MLPNumpy":
        self._init_params()
        rng = np.random.default_rng(self.seed)

        if self.pos_weight is None:
            n_pos = max(int(np.sum(y_train == 1)), 1)
            n_neg = max(int(np.sum(y_train == 0)), 1)
            pw = min(n_neg / n_pos, 25.0)
        else:
            pw = self.pos_weight

        sw_train = np.where(y_train == 1, pw, 1.0).astype(np.float64)
        sw_val = (
            np.where(y_val == 1, pw, 1.0).astype(np.float64) if y_val is not None else None
        )

        vW = [np.zeros_like(Wl) for Wl in self.W]
        vb = [np.zeros_like(bl) for bl in self.b]
        mW = [np.zeros_like(Wl) for Wl in self.W]
        mb = [np.zeros_like(bl) for bl in self.b]
        sW = [np.zeros_like(Wl) for Wl in self.W]
        sb = [np.zeros_like(bl) for bl in self.b]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step_t = 0

        best_val_loss = float("inf")
        best_weights = None
        wait = 0

        self.train_loss_history_ = []
        self.val_loss_history_ = []
        self.hidden_diversity_history_ = [float(np.mean(np.std(self.W[0], axis=0)))]
        self.layer_grad_norms_history_ = []
        t0 = time.perf_counter()

        for epoch in range(self.epochs):
            epoch_grad_norms = np.zeros(len(self.W), dtype=np.float64)
            n_b = 0
            for idx in self._iter_batches(X_train, y_train, rng):
                Xb = X_train[idx]
                yb = y_train[idx]
                swb = sw_train[idx]
                _, A_list, Z_list, masks = self.forward(Xb, training=True, rng=rng)
                dW, db = self.backward(yb, swb, A_list, Z_list, masks)

                for l_i in range(len(self.W)):
                    epoch_grad_norms[l_i] += float(np.linalg.norm(dW[l_i]))
                n_b += 1

                if self.optimizer == "adam":
                    step_t += 1
                    for l in range(len(self.W)):
                        mW[l] = beta1 * mW[l] + (1.0 - beta1) * dW[l]
                        mb[l] = beta1 * mb[l] + (1.0 - beta1) * db[l]
                        sW[l] = beta2 * sW[l] + (1.0 - beta2) * (dW[l] ** 2)
                        sb[l] = beta2 * sb[l] + (1.0 - beta2) * (db[l] ** 2)

                        mW_hat = mW[l] / (1.0 - beta1 ** step_t)
                        mb_hat = mb[l] / (1.0 - beta1 ** step_t)
                        sW_hat = sW[l] / (1.0 - beta2 ** step_t)
                        sb_hat = sb[l] / (1.0 - beta2 ** step_t)

                        self.W[l] -= self.lr * mW_hat / (np.sqrt(sW_hat) + eps)
                        self.b[l] -= self.lr * mb_hat / (np.sqrt(sb_hat) + eps)
                elif self.optimizer == "momentum":
                    for l in range(len(self.W)):
                        vW[l] = beta1 * vW[l] + self.lr * dW[l]
                        vb[l] = beta1 * vb[l] + self.lr * db[l]
                        self.W[l] -= vW[l]
                        self.b[l] -= vb[l]
                else:  # sgd mini-batch
                    for l in range(len(self.W)):
                        self.W[l] -= self.lr * dW[l]
                        self.b[l] -= self.lr * db[l]

            self.layer_grad_norms_history_.append((epoch_grad_norms / max(n_b, 1)).tolist())

            yhat_tr, _, _, _ = self.forward(X_train, training=False)
            tr_loss = self.compute_loss(yhat_tr, y_train, sw_train)
            self.train_loss_history_.append(tr_loss)
            self.hidden_diversity_history_.append(float(np.mean(np.std(self.W[0], axis=0))))

            if X_val is not None and y_val is not None and sw_val is not None:
                yhat_va, _, _, _ = self.forward(X_val, training=False)
                va_loss = self.compute_loss(yhat_va, y_val, sw_val)
                self.val_loss_history_.append(va_loss)

                if va_loss < best_val_loss - 1e-6:
                    best_val_loss = va_loss
                    best_weights = (copy.deepcopy(self.W), copy.deepcopy(self.b))
                    self.best_epoch_ = epoch + 1
                    wait = 0
                else:
                    wait += 1
                    if self.early_stopping and wait >= self.patience:
                        break

        if self.early_stopping and best_weights is not None:
            self.W, self.b = best_weights
        self.train_time_ = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        y_hat, _, _, _ = self.forward(X, training=False)
        return y_hat.ravel()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


def grad_check_mlp_detailed(
    X_small: np.ndarray,
    y_small: np.ndarray,
    layer_dims: list[int] | None = None,
    hidden_activation: str = "tanh",
    l2_reg: float = 1e-4,
    eps: float = 1e-6,
    seed: int = 2027,
) -> dict:
    """
    B5.2: Kiểm tra gradient giải tích từng tầng (dW^(1)..dW^(L), db^(1)..db^(L))
    bằng sai phân hữu hạn trung tâm trên float64 (< 1e-6).
    """
    d_in = X_small.shape[1]
    if layer_dims is None:
        layer_dims = [d_in, 8, 4, 1]
    mlp = MLPNumpy(
        layer_dims=layer_dims,
        hidden_activation=hidden_activation,
        init_method="xavier",
        l2_reg=l2_reg,
        dropout_rate=0.0,
        seed=seed,
    )
    mlp._init_params()
    sw = np.where(y_small == 1, 3.0, 1.0).astype(np.float64)
    _, A_list, Z_list, masks = mlp.forward(X_small, training=False)
    dW, db = mlp.backward(y_small, sw, A_list, Z_list, masks)

    per_layer = []
    ana_all, num_all = [], []
    for l in range(len(mlp.W)):
        num_Wl = np.zeros_like(mlp.W[l])
        for i in range(mlp.W[l].shape[0]):
            for j in range(mlp.W[l].shape[1]):
                orig = mlp.W[l][i, j]
                mlp.W[l][i, j] = orig + eps
                lp = mlp.compute_loss(mlp.forward(X_small)[0], y_small, sw)
                mlp.W[l][i, j] = orig - eps
                lm = mlp.compute_loss(mlp.forward(X_small)[0], y_small, sw)
                mlp.W[l][i, j] = orig
                num_Wl[i, j] = (lp - lm) / (2.0 * eps)

        num_bl = np.zeros_like(mlp.b[l])
        for i in range(mlp.b[l].shape[0]):
            orig = mlp.b[l][i]
            mlp.b[l][i] = orig + eps
            lp = mlp.compute_loss(mlp.forward(X_small)[0], y_small, sw)
            mlp.b[l][i] = orig - eps
            lm = mlp.compute_loss(mlp.forward(X_small)[0], y_small, sw)
            mlp.b[l][i] = orig
            num_bl[i] = (lp - lm) / (2.0 * eps)

        w_ana, w_num = dW[l].ravel(), num_Wl.ravel()
        b_ana, b_num = db[l].ravel(), num_bl.ravel()
        w_rel = float(np.linalg.norm(w_ana - w_num) / (np.linalg.norm(w_ana) + np.linalg.norm(w_num) + 1e-12))
        b_rel = float(np.linalg.norm(b_ana - b_num) / (np.linalg.norm(b_ana) + np.linalg.norm(b_num) + 1e-12))
        per_layer.append(
            {
                "architecture": "->".join(map(str, layer_dims)),
                "activation": hidden_activation,
                "layer": l + 1,
                "shape_W": str(list(mlp.W[l].shape)),
                "dW_rel_err": w_rel,
                "db_rel_err": b_rel,
                "dW_max_abs_err": float(np.max(np.abs(w_ana - w_num))),
                "passed_1e_6": bool(max(w_rel, b_rel) < 1e-6),
            }
        )
        ana_all.extend([w_ana, b_ana])
        num_all.extend([w_num, b_num])

    ga = np.concatenate(ana_all)
    gn = np.concatenate(num_all)
    rel_err = float(np.linalg.norm(ga - gn) / (np.linalg.norm(ga) + np.linalg.norm(gn) + 1e-12))
    return {
        "architecture": "->".join(map(str, layer_dims)),
        "activation": hidden_activation,
        "rel_err": rel_err,
        "max_abs_err": float(np.max(np.abs(ga - gn))),
        "passed_1e_6": bool(rel_err < 1e-6),
        "per_layer": per_layer,
    }


def grad_check_mlp_multi_arch(X_small: np.ndarray, y_small: np.ndarray, seed: int = 2027) -> tuple[dict, pd.DataFrame]:
    """
    B5.2: Kiểm tra gradient trên >= 2 kiến trúc khác nhau (1 tầng ẩn Sigmoid & 2 tầng ẩn Tanh)
    và xuất bảng sai số tương đối từng ma trận tham số.
    """
    d_in = X_small.shape[1]
    c1 = grad_check_mlp_detailed(
        X_small, y_small, layer_dims=[d_in, 10, 1], hidden_activation="sigmoid", seed=seed
    )
    c2 = grad_check_mlp_detailed(
        X_small, y_small, layer_dims=[d_in, 8, 5, 1], hidden_activation="tanh", seed=seed
    )
    rows = c1["per_layer"] + c2["per_layer"]
    return c2, pd.DataFrame(rows)
