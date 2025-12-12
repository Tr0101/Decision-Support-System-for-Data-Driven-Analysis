# -*- coding: utf-8 -*-
import re
import numpy as np
import pandas as pd

NAME_HINTS = {
    #Lượt bán / Số lượng giao dịch
    "sold_units": [
        # English variants
        "sold", "sales", "units", "quantity", "qty", "sold_units", "units_sold",
        "orders", "purchases", "transaction_count", "items_sold", "num_sold",
        "total_sold", "purchase_count", "sales_count", "order_volume", "sales_volume",
        "sell_through", "sold_quantity", "number_sold", "total_orders",
        # Vietnamese variants
        "số_lượng_bán", "so_luong_ban", "số_lượng", "soluongban", "sl_ban",
        "đã_bán", "da_ban", "ban_ra", "bán_ra", "sản_phẩm_bán", "san_pham_ban",
        "sản_lượng", "san_luong", "tổng_bán", "tong_ban", "doanh_số", "doanhso",
        "lượt_bán", "luot_ban", "đơn_hàng", "don_hang", "số_đơn_hàng", "so_don_hang",
        "lượt_mua", "luot_mua", "số_lần_mua", "so_lan_mua", "sản_phẩm_đã_bán",
        "san_pham_da_ban", "tổng_số_bán", "tong_so_ban", "tổng_lượng_bán", "tong_luong_ban"
    ],

    #Điểm đánh giá trung bình
    "rating_avg": [
        # English variants
        "rating", "avg_rating", "rating_avg", "average_rating", "stars",
        "score", "rating_score", "mean_rating", "avg_score", "user_rating",
        "overall_rating", "product_rating", "rating_value", "rating_star",
        # Vietnamese variants
        "điểm_tb", "diem_tb", "điểm_trung_bình", "diem_trung_binh", "sao",
        "số_sao", "so_sao", "đánh_giá_tb", "danh_gia_tb", "điểm_trung_bình_sao",
        "diem_trung_binh_sao", "mức_đánh_giá", "muc_danh_gia", "chất_lượng_tb",
        "chat_luong_tb", "điểm_trung_binh", "diem_trung_binh", "đánh_giá_trung_binh",
        "danh_gia_trung_binh", "điểm_đánh_giá", "diem_danh_gia", "trung_binh_diem"
    ],

    #Số lượng đánh giá / Phản hồi
    "review_count": [
        # English variants
        "reviews", "review_count", "num_reviews", "count_reviews",
        "ratings_count", "n_reviews", "total_reviews", "review_number",
        "review_volume", "feedback_count", "customer_reviews", "number_of_reviews",
        "total_feedbacks", "num_feedbacks", "review_quantity",
        # Vietnamese variants
        "lượt_đánh_giá", "luot_danh_gia", "số_đánh_giá", "so_danh_gia",
        "số_lượng_đánh_giá", "so_luong_danh_gia", "tổng_đánh_giá", "tong_danh_gia",
        "lượt_nhận_xét", "luot_nhan_xet", "số_nhận_xét", "so_nhan_xet",
        "phản_hồi", "phan_hoi", "lượt_phản_hồi", "luot_phan_hoi",
        "đánh_giá", "danh_gia", "đánh_giá_khách_hàng", "danh_gia_khach_hang",
        "nhận_xét", "nhan_xet", "bình_luận", "binh_luan", "số_bình_luận",
        "so_binh_luan", "tổng_bình_luận", "tong_binh_luan", "số_đánh_giá_người_dùng",
        "so_danh_gia_nguoi_dung", "số_đánh_giá_sản_phẩm", "so_danh_gia_san_pham"
    ]
}

def _find_by_name(df: pd.DataFrame, candidates):
    lc_cols = {c: c.lower() for c in df.columns}
    for key in candidates:
        for col in df.columns:
            if re.search(rf"\b{re.escape(key)}\b", lc_cols[col]):
                return col
    return None

def _fallback_by_stats(df: pd.DataFrame):
    # Heuristic: choose three numeric columns with these constraints
    num_df = df.select_dtypes(include=[np.number])
    cols = list(num_df.columns)
    if len(cols) < 1:
        return {}
    stats = {}
    for c in cols:
        s = num_df[c].dropna()
        if len(s) == 0:
            continue
        stats[c] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=0)),
            "n_unique": int(s.nunique()),
            "pct_int": float(np.mean((s % 1 == 0))) if all(np.isfinite(s)) else 0.0
        }
    if not stats:
        return {}

    # rating likely between 1..5 (sometimes 0..5)
    rating_candidates = [c for c, st in stats.items() if 0.0 <= st["min"] and st["max"] <= 5.5]
    rating_col = rating_candidates[0] if rating_candidates else None

    # review_count: integer-ish, heavy-tailed (std large, many uniques)
    review_candidates = sorted(
        [c for c, st in stats.items() if st["pct_int"] > 0.8 and st["n_unique"] > 10],
        key=lambda c: stats[c]["std"],
        reverse=True
    )
    review_col = review_candidates[0] if review_candidates else None

    # sold_units: another positive integer-ish with relatively high mean
    sold_candidates = sorted(
        [c for c, st in stats.items() if st["pct_int"] > 0.6 and st["mean"] > 0 and c != review_col],
        key=lambda c: stats[c]["mean"],
        reverse=True
    )
    sold_col = sold_candidates[0] if sold_candidates else None

    return {
        "sold_units": sold_col,
        "rating_avg": rating_col,
        "review_count": review_col,
    }
def auto_detect_product_name(df: pd.DataFrame):
    """
    Tự động nhận diện cột tên sản phẩm.
    """
    # 1) Gợi ý tên cột phổ biến
    name_candidates = [
        "product", "product_name", "name", "title",
        "item", "item_name", "description"
    ]

    # Ưu tiên match exact
    for c in df.columns:
        if c.lower() in name_candidates:
            return c

    # 2) Nếu không match, chọn cột text dài nhất
    text_cols = []
    for c in df.columns:
        if df[c].dtype == object:
            avg_len = df[c].astype(str).str.len().mean()
            if avg_len > 5:
                text_cols.append((c, avg_len))

    if text_cols:
        text_cols.sort(key=lambda x: -x[1])
        return text_cols[0][0]  # cột text dài nhất

    return None
def auto_detect_columns(df: pd.DataFrame):
    detected = {}
    for key, hints in NAME_HINTS.items():
        col = _find_by_name(df, hints)
        detected[key] = col

    # Fallback by stats if missing
    missing = [k for k, v in detected.items() if v is None]
    if missing:
        stats_guess = _fallback_by_stats(df)
        for k in missing:
            if k in stats_guess and stats_guess[k] is not None:
                detected[k] = stats_guess[k]
    detected["product_name"] = auto_detect_product_name(df)

    return detected


