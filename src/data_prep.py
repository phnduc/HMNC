"""
src/data_prep.py
Khối B1 (Chương 1) & B6.1 (Từ điển dữ liệu / thang đo):
- Kiểm tra chất lượng dữ liệu, giá trị khuyết, ngoại lai và từ điển dữ liệu 31 cột.
- Loại bỏ các dòng trùng lặp hoàn toàn (1.081 bản ghi trên ULB gốc) VÀ loại bỏ các bản ghi
  trùng vector đặc trưng (V1..V28, Amount) vắt ngang hai tập khác nhau (Mục 4.2.g).
- Chia tập theo thứ tự thời gian (chronological split) 60% Train / 20% Validation / 20% Test,
  tuyệt đối không xáo trộn để ngăn rò rỉ từ tương lai về quá khứ.
- Kiểm tra mật độ giao dịch theo khung giờ để xác nhận giả định gốc thời gian Time = 0 ≈ 0h00.
- Chuẩn hóa Z-score (StandardScalerNP) chỉ khớp (fit) trên tập Train.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class PreparedData:
    df_train: pd.DataFrame
    df_val: pd.DataFrame
    df_test: pd.DataFrame
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    amount_train: np.ndarray
    amount_val: np.ndarray
    amount_test: np.ndarray
    feature_names: list[str]
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    stats: dict
    scaler: "StandardScalerNP | None" = None
    X_train_raw: np.ndarray | None = None
    X_val_raw: np.ndarray | None = None
    X_test_raw: np.ndarray | None = None


class StandardScalerNP:
    """Chuẩn hóa Z-score tự cài đặt bằng NumPy, chỉ khớp (fit) trên tập Train."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerNP":
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScalerNP chưa được fit trên tập Train.")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def build_data_dictionary_table(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Xây dựng bảng từ điển dữ liệu & phân loại thang đo theo Chương 4 (Slide 11–14):
    - Time: Khoảng (Interval) - giây tính từ giao dịch đầu tiên (gốc 0 quy ước)
    - V1..V28: Khoảng (Interval) - tọa độ chiếu PCA ẩn danh hóa, trung bình ~ 0, có giá trị âm/dương
    - Amount: Tỉ lệ (Ratio) - số tiền giao dịch (€), có điểm 0 tuyệt đối, tỉ số có ý nghĩa
    - Class: Định danh nhị phân (Nominal / Binary) - 0: hợp lệ, 1: gian lận
    """
    rows = []
    for col in df_raw.columns:
        s = pd.to_numeric(df_raw[col], errors="coerce")
        if col == "Time":
            meaning = "Thời gian trôi qua tính từ giao dịch đầu tiên trong tập dữ liệu"
            unit = "Giây (s)"
            scale = "Thang khoảng (Interval)"
            note = "Trải dài 0–172.792 s (~48 giờ); cần mã hóa tuần hoàn sin/cos theo chu kỳ 24h"
        elif col == "Amount":
            meaning = "Giá trị số tiền của giao dịch thẻ tín dụng"
            unit = "Euro (€)"
            scale = "Thang tỉ lệ (Ratio)"
            note = "Có gốc 0 tuyệt đối, phân phối lệch phải rất mạnh (skewness > 16) -> biến đổi log1p"
        elif col == "Class":
            meaning = "Nhãn phân loại giao dịch (0: Hợp lệ, 1: Gian lận)"
            unit = "Nhị phân {0, 1}"
            scale = "Thang định danh nhị phân (Nominal)"
            note = "Mất cân bằng cực đoan: 492 / 284.807 = 0,1727% (~1 : 578)"
        else:
            idx_v = col[1:]
            meaning = f"Thành phần chính thứ {idx_v} từ phép biến đổi PCA bảo mật thông tin gốc"
            unit = "Vô hướng (PCA score)"
            scale = "Thang khoảng (Interval)"
            note = "Đã chuẩn tâm (mean ≈ 0), trực giao từng đôi, phương sai giảm dần từ V1 đến V28"

        rows.append(
            {
                "Variable": col,
                "Meaning": meaning,
                "Dtype": str(df_raw[col].dtype),
                "Measurement_Scale": scale,
                "Unit": unit,
                "Missing": int(df_raw[col].isna().sum()),
                "Min": round(float(s.min()), 4),
                "Median": round(float(s.median()), 4),
                "Mean": round(float(s.mean()), 4),
                "Std": round(float(s.std()), 4),
                "Max": round(float(s.max()), 4),
                "Preprocessing_Note": note,
            }
        )
    return pd.DataFrame(rows)


def chronological_split_and_clean(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    remove_cross_split_feature_dups: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    1. Sắp xếp ổn định theo Time tăng dần.
    2. Loại bỏ toàn bộ các dòng trùng lặp hoàn toàn trên 31 cột (1.081 dòng trên ULB gốc).
    3. Chia 60% Train / 20% Val / 20% Test theo đúng thứ tự thời gian (không shuffle).
    4. Loại bỏ mọi bản ghi ở Val/Test có cùng tổ hợp (V1..V28, Amount) đã xuất hiện ở tập trước đó
       để đảm bảo tuyệt đối không có hai bản sao đặc trưng nằm ở hai tập khác nhau (Mục 4.2.g).
    """
    df = df.copy()
    if "Time" not in df.columns:
        df = df.drop_duplicates().reset_index(drop=True)
        df.insert(0, "Time", np.linspace(0.0, 172792.0, len(df)))
    if "Amount" not in df.columns:
        df["Amount"] = 0.0
    if df["Class"].dtype == object or str(df["Class"].dtype) == "category":
        df["Class"] = pd.to_numeric(df["Class"], errors="coerce").fillna(0).astype(int)

    n_raw = len(df)
    n_raw_fraud = int(df["Class"].sum())
    n_missing = int(df.isna().sum().sum())

    # Sắp xếp ổn định theo Time
    df_sorted = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

    # Bước 1: Loại bỏ dòng trùng lặp hoàn toàn (exact duplicates trên toàn bộ 31 cột)
    n_exact_dup = int(df_sorted.duplicated().sum())
    df_dedup = df_sorted.drop_duplicates(keep="first").reset_index(drop=True)
    n_after_exact = len(df_dedup)
    n_fraud_after_exact = int(df_dedup["Class"].sum())

    # Bước 2: Chia theo mốc thời gian 60% / 20% / 20%
    n_train_cut = int(n_after_exact * train_ratio)
    n_val_cut = int(n_after_exact * val_ratio)

    df_train = df_dedup.iloc[:n_train_cut].copy().reset_index(drop=True)
    df_val_init = df_dedup.iloc[n_train_cut : n_train_cut + n_val_cut].copy().reset_index(drop=True)
    df_test_init = df_dedup.iloc[n_train_cut + n_val_cut :].copy().reset_index(drop=True)

    # Bước 3: Chặn trùng lặp vector đặc trưng (V1..V28, Amount) vắt ngang hai tập khác nhau
    feature_cols_no_time = [c for c in df_dedup.columns if c not in ("Time", "Class")]
    n_cross_val_removed = 0
    n_cross_test_removed = 0
    if remove_cross_split_feature_dups:
        tr_hashes = set(pd.util.hash_pandas_object(df_train[feature_cols_no_time], index=False))
        val_hashes_all = pd.util.hash_pandas_object(df_val_init[feature_cols_no_time], index=False)
        keep_val = ~val_hashes_all.isin(tr_hashes)
        n_cross_val_removed = int((~keep_val).sum())
        df_val = df_val_init.loc[keep_val].copy().reset_index(drop=True)

        tr_val_hashes = tr_hashes | set(
            pd.util.hash_pandas_object(df_val[feature_cols_no_time], index=False)
        )
        test_hashes_all = pd.util.hash_pandas_object(df_test_init[feature_cols_no_time], index=False)
        keep_test = ~test_hashes_all.isin(tr_val_hashes)
        n_cross_test_removed = int((~keep_test).sum())
        df_test = df_test_init.loc[keep_test].copy().reset_index(drop=True)
    else:
        df_val = df_val_init
        df_test = df_test_init

    # Kiểm chứng 0 giao thoa đặc trưng giữa 3 tập
    h_tr = set(pd.util.hash_pandas_object(df_train[feature_cols_no_time], index=False))
    h_va = set(pd.util.hash_pandas_object(df_val[feature_cols_no_time], index=False))
    h_te = set(pd.util.hash_pandas_object(df_test[feature_cols_no_time], index=False))
    cross_overlap_after = len(h_tr & h_va) + len(h_tr & h_te) + len(h_va & h_te)
    assert cross_overlap_after == 0, "Phát hiện bản ghi trùng lặp vắt ngang 2 tập!"

    df_clean_all = pd.concat([df_train, df_val, df_test], ignore_index=True)
    n_within_split_dups = int(
        df_train.duplicated(subset=feature_cols_no_time).sum()
        + df_val.duplicated(subset=feature_cols_no_time).sum()
        + df_test.duplicated(subset=feature_cols_no_time).sum()
    )

    # Phân tích mật độ giao dịch theo giờ (xác nhận giả định Time = 0 ≈ 0h00 nửa đêm châu Âu)
    hod = ((df_clean_all["Time"].to_numpy(dtype=np.float64) / 3600.0) % 24.0).astype(int)
    hourly_counts = pd.Series(hod).value_counts().reindex(range(24), fill_value=0)
    min_hour = int(hourly_counts.idxmin())
    max_hour = int(hourly_counts.idxmax())
    night_mean_tx = float(hourly_counts.loc[0:5].mean())
    day_mean_tx = float(hourly_counts.loc[9:21].mean())

    n_total = len(df_clean_all)
    stats = {
        "n_raw": n_raw,
        "n_raw_fraud": n_raw_fraud,
        "n_missing": n_missing,
        "n_exact_duplicates_removed": n_exact_dup,
        "n_after_exact_dedup": n_after_exact,
        "n_fraud_after_exact_dedup": n_fraud_after_exact,
        "n_cross_split_val_removed": n_cross_val_removed,
        "n_cross_split_test_removed": n_cross_test_removed,
        "n_cross_split_duplicates_removed": n_cross_val_removed + n_cross_test_removed,
        "cross_split_overlap_after": cross_overlap_after,
        "n_feature_duplicates_remaining": n_within_split_dups,
        "n_clean": n_total,
        "train_shape": list(df_train.shape),
        "val_shape": list(df_val.shape),
        "test_shape": list(df_test.shape),
        "train_fraud": int(df_train["Class"].sum()),
        "val_fraud": int(df_val["Class"].sum()),
        "test_fraud": int(df_test["Class"].sum()),
        "train_fraud_pct": float(df_train["Class"].mean() * 100.0),
        "val_fraud_pct": float(df_val["Class"].mean() * 100.0),
        "test_fraud_pct": float(df_test["Class"].mean() * 100.0),
        "train_time_range": [float(df_train["Time"].min()), float(df_train["Time"].max())],
        "val_time_range": [float(df_val["Time"].min()), float(df_val["Time"].max())],
        "test_time_range": [float(df_test["Time"].min()), float(df_test["Time"].max())],
        "diurnal_min_hour": min_hour,
        "diurnal_min_count": int(hourly_counts.loc[min_hour]),
        "diurnal_max_hour": max_hour,
        "diurnal_max_count": int(hourly_counts.loc[max_hour]),
        "diurnal_day_to_night_ratio": round(day_mean_tx / max(night_mean_tx, 1.0), 2),
    }
    return df_train, df_val, df_test, stats


def prepare_base_arrays(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> PreparedData:
    """Chuyển DataFrame thành mảng NumPy đã chuẩn hóa Z-score (chỉ fit trên Train) kèm bản Raw."""
    if feature_cols is None:
        feature_cols = [c for c in df_train.columns if c != "Class"]

    X_tr_raw = df_train[feature_cols].to_numpy(dtype=np.float64)
    X_va_raw = df_val[feature_cols].to_numpy(dtype=np.float64)
    X_te_raw = df_test[feature_cols].to_numpy(dtype=np.float64)

    scaler = StandardScalerNP()
    X_train = scaler.fit_transform(X_tr_raw)
    X_val = scaler.transform(X_va_raw)
    X_test = scaler.transform(X_te_raw)

    y_train = df_train["Class"].to_numpy(dtype=np.int64)
    y_val = df_val["Class"].to_numpy(dtype=np.int64)
    y_test = df_test["Class"].to_numpy(dtype=np.int64)

    amt_train = df_train["Amount"].to_numpy(dtype=np.float64)
    amt_val = df_val["Amount"].to_numpy(dtype=np.float64)
    amt_test = df_test["Amount"].to_numpy(dtype=np.float64)

    return PreparedData(
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        amount_train=amt_train,
        amount_val=amt_val,
        amount_test=amt_test,
        feature_names=feature_cols,
        scaler_mean=scaler.mean_,
        scaler_std=scaler.std_,
        stats={},
        scaler=scaler,
        X_train_raw=X_tr_raw,
        X_val_raw=X_va_raw,
        X_test_raw=X_te_raw,
    )


def build_dataset_summary_table(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    split_stats: dict,
) -> pd.DataFrame:
    """Tạo bảng tổng hợp chi tiết Khối B1 cho Train / Validation / Test / Toàn bộ sạch."""
    df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)
    rows = []
    for name, d in [
        ("Train (0–60%)", df_train),
        ("Validation (60–80%)", df_val),
        ("Test (80–100%)", df_test),
        ("Tổng hợp (Clean)", df_all),
    ]:
        n_tot = len(d)
        n_frd = int(d["Class"].sum())
        n_leg = n_tot - n_frd
        amt_leg = d.loc[d["Class"] == 0, "Amount"]
        amt_frd = d.loc[d["Class"] == 1, "Amount"]
        rows.append(
            {
                "Split": name,
                "N_Samples": n_tot,
                "Share_Pct": round(100.0 * n_tot / max(len(df_all), 1), 2),
                "N_Legit": n_leg,
                "N_Fraud": n_frd,
                "Fraud_Pct": round(100.0 * n_frd / max(n_tot, 1), 4),
                "Imbalance_Ratio_1_to": round(n_leg / max(n_frd, 1), 1),
                "Time_Start_h": round(float(d["Time"].min()) / 3600.0, 2),
                "Time_End_h": round(float(d["Time"].max()) / 3600.0, 2),
                "Amount_Legit_Mean": round(float(amt_leg.mean()), 2) if len(amt_leg) else 0.0,
                "Amount_Legit_Median": round(float(amt_leg.median()), 2) if len(amt_leg) else 0.0,
                "Amount_Fraud_Mean": round(float(amt_frd.mean()), 2) if len(amt_frd) else 0.0,
                "Amount_Fraud_Median": round(float(amt_frd.median()), 2) if len(amt_frd) else 0.0,
                "Amount_Max": round(float(d["Amount"].max()), 2),
                "Exact_Dup_Removed": int(split_stats["n_exact_duplicates_removed"]),
                "CrossSplit_Dup_Removed": int(split_stats["n_cross_split_duplicates_removed"]),
                "Missing_Values": int(split_stats["n_missing"]),
            }
        )
    return pd.DataFrame(rows)
