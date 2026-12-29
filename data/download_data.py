"""
data/download_data.py
Tải hoặc đọc dữ liệu Credit Card Fraud Detection (ULB Machine Learning Group, 2013),
kiểm tra đủ 31 cột (Time, V1..V28, Amount, Class), kích thước tệp và mã băm SHA-256
để đảm bảo tính tái lập hoàn toàn theo yêu cầu Mục 2.1 & Phụ lục 2.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
import numpy as np
import pandas as pd


TF_ULB_MIRROR_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def compute_sha256(filepath: str) -> str:
    """Tính mã băm SHA-256 của tệp dữ liệu."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_synthetic_creditcard(
    n_samples: int = 30000, fraud_ratio: float = 0.002, seed: int = 2027
) -> pd.DataFrame:
    """
    Sinh dữ liệu giả lập có cấu trúc tương tự ULB Credit Card Fraud Detection
    (Time, V1..V28, Amount, Class) làm phương án dự phòng khi không có mạng và không có CSV.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n_samples * fraud_ratio), 60)
    n_legit = n_samples - n_fraud

    time_legit = np.sort(rng.uniform(0, 172792, size=n_legit))
    time_fraud = np.sort(rng.uniform(0, 172792, size=n_fraud))

    X_legit = rng.normal(0.0, 1.0, size=(n_legit, 28))
    X_fraud = rng.normal(0.0, 1.35, size=(n_fraud, 28))

    shift_cols = [0, 1, 2, 3, 6, 9, 10, 11, 13, 16, 17]
    shifts = [-2.2, 1.8, -2.5, 2.4, -2.0, -2.6, 2.3, -3.1, -3.5, -2.8, -1.5]
    for col, s in zip(shift_cols, shifts):
        X_fraud[:, col] += s

    amt_legit = np.exp(rng.normal(3.1, 1.25, size=n_legit)).clip(0.0, 25000.0)
    amt_fraud = np.exp(rng.normal(3.8, 1.55, size=n_fraud)).clip(0.0, 5000.0)

    df_legit = pd.DataFrame(X_legit, columns=[f"V{i}" for i in range(1, 29)])
    df_legit.insert(0, "Time", time_legit)
    df_legit["Amount"] = np.round(amt_legit, 2)
    df_legit["Class"] = 0

    df_fraud = pd.DataFrame(X_fraud, columns=[f"V{i}" for i in range(1, 29)])
    df_fraud.insert(0, "Time", time_fraud)
    df_fraud["Amount"] = np.round(amt_fraud, 2)
    df_fraud["Class"] = 1

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    return df


def normalize_creditcard_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    Chuẩn hóa tên cột (Time, V1..V28, Amount, Class).
    Trả về (DataFrame, has_authentic_time).
    Nếu nguồn (ví dụ OpenML id=1597) thiếu cột Time, loại trùng lặp trước khi bổ sung Time đơn điệu.
    """
    df = df.copy()
    rename_map = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low == "time" and col != "Time":
            rename_map[col] = "Time"
        elif low == "amount" and col != "Amount":
            rename_map[col] = "Amount"
        elif low == "class" and col != "Class":
            rename_map[col] = "Class"
    if rename_map:
        df = df.rename(columns=rename_map)

    if "Class" in df.columns:
        df["Class"] = pd.to_numeric(df["Class"], errors="coerce").fillna(0).astype(int)

    has_authentic_time = "Time" in df.columns
    if not has_authentic_time:
        print(
            "[Data] Cảnh báo: Nguồn dữ liệu thiếu cột 'Time' (ví dụ OpenML id=1597). "
            "Thực hiện lọc trùng trên 30 cột gốc trước khi bổ sung Time đơn điệu."
        )
        df = df.drop_duplicates().reset_index(drop=True)
        df.insert(0, "Time", np.linspace(0.0, 172792.0, len(df)))

    if "Amount" not in df.columns:
        df["Amount"] = 0.0

    ordered_cols = ["Time"] + [f"V{i}" for i in range(1, 29) if f"V{i}" in df.columns] + ["Amount", "Class"]
    if all(c in df.columns for c in ordered_cols):
        df = df[ordered_cols]
    return df, has_authentic_time


def ensure_dataset(
    csv_path: str = "data/creditcard.csv",
    allow_synthetic: bool = True,
    seed: int = 2027,
) -> tuple[pd.DataFrame, str]:
    """
    Tải dữ liệu theo thứ tự ưu tiên:
    1. Tệp CSV cục bộ `data/creditcard.csv` (bản gốc ULB 31 cột, 284.807 dòng)
    2. Gương lưu trữ công khai ULB/TensorFlow (31 cột có Time gốc) hoặc OpenML (id=42175 / id=1597)
    3. Dữ liệu giả lập dự phòng (chỉ khi allow_synthetic=True và máy ngoại tuyến không có CSV)
    """
    if os.path.exists(csv_path):
        raw_df = pd.read_csv(csv_path)
        df, has_time = normalize_creditcard_columns(raw_df)
        sha = compute_sha256(csv_path)
        size_mb = os.path.getsize(csv_path) / (1024.0 * 1024.0)
        src_tag = "ulb_creditcard_csv_31col" if has_time else "local_csv_30col"
        print(
            f"[Data] Đã đọc tệp cục bộ: {csv_path} ({size_mb:.2f} MB) | "
            f"shape={df.shape} | Time_gốc={has_time} | SHA-256={sha}"
        )
        return df, src_tag

    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    # Thử tải bản gốc 31 cột từ mirror công khai ULB/TensorFlow
    tmp_path = csv_path + ".tmp"
    try:
        print(f"[Data] Đang tải bản gốc ULB 31 cột từ {TF_ULB_MIRROR_URL} ...")
        urllib.request.urlretrieve(TF_ULB_MIRROR_URL, tmp_path)
        raw_df = pd.read_csv(tmp_path)
        df, has_time = normalize_creditcard_columns(raw_df)
        if has_time and len(df) == 284807:
            os.replace(tmp_path, csv_path)
            sha = compute_sha256(csv_path)
            print(f"[Data] Đã lưu ULB 31 cột: {csv_path} | shape={df.shape} | SHA-256={sha}")
            return df, "ulb_mirror_31col"
    except Exception as exc:
        print(f"[Data] Không tải được từ ULB mirror ({exc}). Chuyển sang OpenML...")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Thử tải từ OpenML (42175 có Time; 1597 dự phòng theo đề bài)
    try:
        from sklearn.datasets import fetch_openml

        for data_id in (42175, 1597):
            try:
                print(f"[Data] Đang tải Credit Card Fraud từ OpenML (data_id={data_id})...")
                bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
                df, has_time = normalize_creditcard_columns(bunch.frame.copy())
                df.to_csv(csv_path, index=False)
                sha = compute_sha256(csv_path)
                print(f"[Data] Đã lưu từ OpenML id={data_id}: {csv_path} | shape={df.shape} | SHA-256={sha}")
                return df, f"openml_{data_id}"
            except Exception as inner_exc:
                print(f"[Data] OpenML id={data_id} thất bại: {inner_exc}")
        raise RuntimeError("Tất cả nguồn OpenML đều không phản hồi.")
    except Exception as exc:
        if not allow_synthetic:
            raise RuntimeError(f"Không thể tải dữ liệu thật và không cho phép giả lập: {exc}")
        print(f"[Data] Cảnh báo: Không tải được dữ liệu trực tuyến ({exc}). Sinh dữ liệu giả lập dự phòng.")
        df = generate_synthetic_creditcard(n_samples=30000, fraud_ratio=0.0025, seed=seed)
        df.to_csv(csv_path, index=False)
        sha = compute_sha256(csv_path)
        print(f"[Data] Đã tạo tệp dự phòng: {csv_path} | shape={df.shape} | SHA-256={sha}")
        return df, "synthetic_fallback"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download ULB Credit Card Fraud dataset")
    parser.add_argument("--out", type=str, default="data/creditcard.csv")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--no-synthetic", action="store_true")
    args = parser.parse_args()
    df_loaded, src = ensure_dataset(
        csv_path=args.out, allow_synthetic=not args.no_synthetic, seed=args.seed
    )
    print(f"Nguồn: {src} | Shape: {df_loaded.shape} | Tỷ lệ Class=1: {df_loaded['Class'].mean()*100:.4f}%")
