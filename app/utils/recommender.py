# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

# ======== HÀM HỖ TRỢ ========

def _safe_numeric(s):
    """Chuyển chuỗi sang số, bỏ lỗi"""
    return pd.to_numeric(s, errors="coerce")

def _normalize_cols(df, cols):
    """Chuẩn hóa các cột theo MinMaxScaler"""
    scaler = MinMaxScaler()
    arr = scaler.fit_transform(df[cols].values)
    return arr, scaler

def _compute_score(df, sold_col, rating_col, review_col):
    """Tính điểm tổng hợp dựa trên sold, rating, review"""
    arr, _ = _normalize_cols(df, [sold_col, rating_col, review_col])
    s_norm, r_norm, c_norm = arr[:, 0], arr[:, 1], arr[:, 2]

    # Giảm ảnh hưởng review cực đoan
    review_boost = np.log1p(df[review_col].clip(lower=0).values)
    review_boost = (review_boost - review_boost.min()) / (review_boost.ptp() + 1e-9)

    # Trọng số có thể điều chỉnh
    score = 0.5 * s_norm + 0.35 * r_norm + 0.15 * review_boost
    return score

def _quad_bucket(row, q_sold, q_rating):
    """Phân nhóm 4 loại sản phẩm theo chiến lược"""
    sold_ok = row["__sold_norm"] >= q_sold
    rating_ok = row["__rating_norm"] >= q_rating
    if sold_ok and rating_ok:
        return "Đầu tư (Invest)"
    if sold_ok and not rating_ok:
        return "Cải thiện chất lượng (Improve Quality)"
    if (not sold_ok) and rating_ok:
        return "Tăng marketing/phân phối (Grow)"
    return "Xem xét lại (Reconsider)"

# ======== PHÂN TÍCH & GỢI Ý ========

def analyze_and_recommend(df, detected):
    """Phân tích dữ liệu và đưa ra gợi ý hành động"""
    sold_col = detected.get("sold_units")
    rating_col = detected.get("rating_avg")
    review_col = detected.get("review_count")

    work = df.copy()
    # Chuyển đổi sang số và xử lý thiếu
    if sold_col: work[sold_col] = _safe_numeric(work[sold_col]).fillna(0)
    if rating_col: work[rating_col] = _safe_numeric(work[rating_col]).fillna(0)
    if review_col: work[review_col] = _safe_numeric(work[review_col]).fillna(0)

    if all([sold_col, rating_col, review_col]):
        # Chuẩn hóa 3 yếu tố
        arr, _ = _normalize_cols(work, [sold_col, rating_col, review_col])
        work["__sold_norm"] = arr[:, 0]
        work["__rating_norm"] = arr[:, 1]
        work["__review_norm"] = arr[:, 2]
        work["__score"] = _compute_score(work, sold_col, rating_col, review_col)

        # Tính phân vị chia nhóm
        q_sold = np.nanquantile(work["__sold_norm"], 0.6)
        q_rating = np.nanquantile(work["__rating_norm"], 0.6)
        work["__bucket"] = work.apply(lambda r: _quad_bucket(r, q_sold, q_rating), axis=1)

        # Thử phân cụm bằng KMeans (tùy chọn)
        try:
            X = work[[sold_col, rating_col, review_col]].values
            km = KMeans(n_clusters=4, n_init=10, random_state=42)
            work["__cluster"] = km.fit_predict(X)
        except Exception:
            work["__cluster"] = -1

        # KPI tổng hợp
        kpis = {
            "n_items": int(len(work)),
            "avg_rating": float(work[rating_col].replace([np.inf, -np.inf], np.nan).mean()),
            "total_units": float(work[sold_col].sum()),
            "total_reviews": float(work[review_col].sum()),
        }

        # Đếm nhóm cho biểu đồ tròn
        group_counts = work["__bucket"].value_counts().to_dict()

        # Lấy top sản phẩm mỗi nhóm
        top_invest = work[work["__bucket"] == "Đầu tư (Invest)"].sort_values("__score", ascending=False).head(10)
        top_quality = work[work["__bucket"] == "Cải thiện chất lượng (Improve Quality)"].sort_values("__score", ascending=False).head(10)
        top_grow = work[work["__bucket"] == "Tăng marketing/phân phối (Grow)"].sort_values("__score", ascending=False).head(10)
        top_reconsider = work[work["__bucket"] == "Xem xét lại (Reconsider)"].sort_values("__score", ascending=False).head(10)

        # Danh sách hành động gợi ý
        actions = [
            {"title": "Đầu tư (Invest)", "desc": "Bán tốt, rating cao → tăng marketing & mở rộng phân phối.", "n": int(group_counts.get("Đầu tư (Invest)", 0))},
            {"title": "Cải thiện chất lượng (Improve Quality)", "desc": "Bán tốt nhưng rating thấp → cải thiện chất lượng & dịch vụ.", "n": int(group_counts.get("Cải thiện chất lượng (Improve Quality)", 0))},
            {"title": "Tăng marketing/phân phối (Grow)", "desc": "Rating cao nhưng bán yếu → tăng quảng cáo, khuyến mãi.", "n": int(group_counts.get("Tăng marketing/phân phối (Grow)", 0))},
            {"title": "Xem xét lại (Reconsider)", "desc": "Bán yếu & rating thấp → xem xét cắt giảm hoặc cải tiến sản phẩm.", "n": int(group_counts.get("Xem xét lại (Reconsider)", 0))},
        ]

        # Chuẩn hóa lại tên cột đầu ra
        enriched = work.copy()
        enriched.rename(columns={
            sold_col: "sold_units",
            rating_col: "rating_avg",
            review_col: "review_count",
        }, inplace=True)
        if "item" not in enriched.columns:
            enriched.insert(0, "item", range(1, len(enriched) + 1))

        return {
            "enriched_df": enriched,
            "kpis": kpis,
            "group_counts": group_counts,
            "actions": actions,
            "top_actions": {
                "invest": top_invest.to_dict(orient="records"),
                "improve": top_quality.to_dict(orient="records"),
                "grow": top_grow.to_dict(orient="records"),
                "reconsider": top_reconsider.to_dict(orient="records"),
            },
            "thresholds": {"sold_q": float(q_sold), "rating_q": float(q_rating)},
            "detected": detected,
        }

    # Nếu thiếu dữ liệu, trả về cấu trúc trống
    num_cols = work.select_dtypes(include="number").columns.tolist()
    kpis = {
        "n_items": int(len(work)),
        "avg_rating": 0.0,
        "total_units": 0.0,
        "total_reviews": 0.0,
        "n_numeric_cols": len(num_cols),
    }

    return {
        "enriched_df": work,
        "kpis": kpis,
        "group_counts": {},
        "actions": [],
        "top_actions": {},
        "thresholds": {},
        "detected": detected,
    }
# ======== TRA CỨU SẢN PHẨM ========

def lookup_product(res, product_name, col_name="item_name"):
    """
    Tìm sản phẩm theo tên và trả về nhóm phân loại + thông tin chi tiết
    res: kết quả trả về từ analyze_and_recommend()
    product_name: tên sản phẩm user nhập
    col_name: tên cột chứa tên sản phẩm (tự chỉnh theo file)
    """
    df = res["enriched_df"]

    # Không có cột tên → báo lỗi
    if col_name not in df.columns:
        return {"error": f"Cột '{col_name}' không tồn tại trong dữ liệu!"}

    # Lọc theo chuỗi (case-insensitive)
    matches = df[df[col_name].str.contains(product_name, case=False, na=False)]

    if matches.empty:
        return {"error": "Không tìm thấy sản phẩm nào phù hợp."}

    rows = []
    for _, r in matches.iterrows():
        rows.append({
            "product_name": r[col_name],
            "group": r.get("__bucket", "N/A"),
            "score": r.get("__score", None),
            "sold_units": r.get("sold_units", None),
            "rating_avg": r.get("rating_avg", None),
            "review_count": r.get("review_count", None),
            "cluster": r.get("__cluster", None),
        })

    return {"result": rows}
# ======== TRẢ DỮ LIỆU RA PLOTLY ========

def to_plotly_payload(res: dict):
    """
    Tạo dữ liệu gửi sang giao diện Plotly (scatter, histogram, pie)
    """
    payload = {}
    df = res["enriched_df"]
    det = res["detected"]
    sold, rating, rev = det.get("sold_units"), det.get("rating_avg"), det.get("review_count")

    # --- Scatter & Histogram ---
    if sold and rating and rev and all(c in df.columns for c in [sold, rating, rev]):
        payload["scatter"] = {
            "x": df[rating].tolist(),
            "y": df[sold].tolist(),
            "size": (df[rev].clip(lower=0) ** 0.5 + 5).tolist(),
            "color": df["__bucket"].tolist() if "__bucket" in df.columns else None
        }
        payload["hist_rating"] = df[rating].dropna().tolist()
        payload["hist_sold"] = df[sold].dropna().tolist()

    # --- Pie Chart: tỷ lệ nhóm chiến lược ---
    group_counts = res.get("group_counts", {})
    if group_counts:
        payload["pie_chart"] = {
            "labels": list(group_counts.keys()),
            "values": list(group_counts.values()),
        }

    return payload
