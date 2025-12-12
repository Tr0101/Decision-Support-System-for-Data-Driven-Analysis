#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import uuid
import urllib.parse
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from werkzeug.utils import secure_filename
import pandas as pd

# Import mô-đun xử lý
from app.utils.column_detector import auto_detect_columns
from app.utils.recommender import analyze_and_recommend, to_plotly_payload, lookup_product
from app.utils.data_cleaner import clean_dataframe


# --- Config ---
UPLOAD_FOLDER = Path(__file__).parent / "uploads"
ALLOWED_EXTENSIONS = {"csv", "xls", "xlsx"}
SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "dss-secret-key")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB
app.secret_key = SECRET_KEY

# Trạng thái tạm lưu
STATE = {
    "df": None,
    "result": None,
    "detected": None,
    "enriched_path": None,
    "last_upload_name": None,
}


# --- Helper function ---
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# --- Trang chủ ---
@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        has_data=STATE["df"] is not None,
        last_upload=STATE["last_upload_name"],
    )


# --- Upload file ---
@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        flash("Không tìm thấy tệp tải lên.", "danger")
        return redirect(url_for("index"))
    file = request.files["file"]
    if file.filename == "":
        flash("Chưa chọn tệp.", "warning")
        return redirect(url_for("index"))
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        fpath = app.config["UPLOAD_FOLDER"] / f"{uuid.uuid4().hex}_{filename}"
        file.save(fpath)

        try:
            if filename.lower().endswith(".csv"):
                df = pd.read_csv(fpath)
            else:
                df = pd.read_excel(fpath)
        except Exception as e:
            flash(f"Lỗi đọc tệp: {e}", "danger")
            return redirect(url_for("index"))

        if df.empty:
            flash("Tệp không có dữ liệu.", "warning")
            return redirect(url_for("index"))

        detected = auto_detect_columns(df)

        if not all(
            k in detected and detected[k] is not None
            for k in ["sold_units", "rating_avg", "review_count"]
        ):
            msg = (
                "Không thể tự nhận diện đầy đủ các cột: "
                f"{detected}. Hãy đổi tên cột theo gợi ý 'sold_units', 'rating_avg', 'review_count' hoặc "
                "đảm bảo dữ liệu dạng số hợp lệ."
            )
            flash(msg, "warning")

        # Clean duplicates
        df_clean, removed = clean_dataframe(df, detected.get("product_name"))

        # Save cleaned file
        clean_name = f"clean_{uuid.uuid4().hex}.csv"
        clean_path = app.config["UPLOAD_FOLDER"] / clean_name
        df_clean.to_csv(clean_path, index=False, encoding="utf-8-sig")

        STATE["df"] = df_clean
        STATE["detected"] = detected
        STATE["result"] = None
        STATE["cleaned_path"] = clean_path

        flash(f"Đã xoá {removed} dòng trùng lặp khỏi dữ liệu!", "success")

        STATE["last_upload_name"] = filename

        return redirect(url_for("dashboard"))
    else:
        flash("Định dạng tệp không được hỗ trợ. Hãy dùng .csv, .xls, .xlsx", "danger")
        return redirect(url_for("index"))


# --- Dashboard ---
@app.route("/dashboard", methods=["GET"])
def dashboard():
    if STATE["df"] is None:
        flash("Chưa có dữ liệu. Hãy tải tệp lên trước.", "info")
        return redirect(url_for("index"))

    df = STATE["df"].copy()
    detected = STATE["detected"] or {}

    # Phân tích & gợi ý
    result = analyze_and_recommend(df, detected)
    STATE["result"] = result

    # Lưu enriched CSV
    enriched_name = f"enriched_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    enriched_path = app.config["UPLOAD_FOLDER"] / enriched_name
    result["enriched_df"].to_csv(enriched_path, index=False, encoding="utf-8-sig")
    STATE["enriched_path"] = enriched_path

    # Dữ liệu cho biểu đồ
    plot_payload = to_plotly_payload(result)

    return render_template(
        "dashboard.html",
        detected=detected,
        kpis=result["kpis"],
        top_actions=result["top_actions"],
        actions=result.get("actions", []),
        columns=list(result["enriched_df"].columns),
        sample=result["enriched_df"].head(15).to_dict(orient="records"),
        plot_payload=plot_payload,
        file_ready=STATE["enriched_path"] is not None,
    )


# --- Download tổng ---
@app.route("/download_enriched", methods=["GET"])
def download_enriched():
    if STATE["enriched_path"] and Path(STATE["enriched_path"]).exists():
        return send_file(STATE["enriched_path"], as_attachment=True)
    flash("Chưa có file kết quả để tải.", "warning")
    return redirect(url_for("dashboard"))


# --- Download theo nhóm hành động ---
@app.route("/download_group/<path:group_name>")
def download_group(group_name):
    """Tải CSV chứa sản phẩm theo nhóm hành động"""
    group_name = urllib.parse.unquote(group_name)  # Giải mã tiếng Việt

    if STATE["df"] is None or STATE["detected"] is None:
        flash("Chưa có dữ liệu để xuất nhóm.", "warning")
        return redirect(url_for("dashboard"))

    result = STATE.get("result")
    if result is None:
        flash("Chưa có dữ liệu đã xử lý.", "warning")
        return redirect(url_for("dashboard"))

    enriched = result["enriched_df"]


    subset = enriched[
        enriched["__bucket"].str.contains(group_name, case=False, na=False)
    ]

    if subset.empty:
        flash(f"Không tìm thấy sản phẩm nào trong nhóm: {group_name}", "info")
        return redirect(url_for("dashboard"))

    safe_name = (
        group_name.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
    )
    group_filename = f"group_{safe_name}.csv"
    path = app.config["UPLOAD_FOLDER"] / group_filename
    subset.to_csv(path, index=False, encoding="utf-8-sig")

    return send_file(path, as_attachment=True)
# --- Search sản phẩm ---
@app.route("/search_product", methods=["GET"])
def search_product():
    name = request.args.get("q", "")
    if not name:
        return {"error": "Thiếu tên sản phẩm"}

    # ✔ Không phân tích lại — chỉ lấy dữ liệu đã xử lý
    res = STATE.get("result")
    if res is None:
        return {"error": "Chưa có dữ liệu đã xử lý. Hãy upload file trước."}

    # ✔ ĐỔI theo cột tên sản phẩm của bạn
    product_column = STATE["detected"].get("product_name")
    if not product_column:
        return {"error": "Không tìm thấy cột tên sản phẩm trong dữ liệu!"}


    output = lookup_product(res, name, col_name=product_column)
    return output

# --- Khởi chạy Flask ---
if __name__ == "__main__":
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    app.run(host="0.0.0.0", port=5000, debug=True)
