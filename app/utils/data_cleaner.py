import pandas as pd

def clean_dataframe(df: pd.DataFrame, product_col=None):
    """
    Xử lý dữ liệu bị trùng:
    - Nếu có cột tên sản phẩm → xoá trùng theo cột đó
    - Nếu không → xoá trùng theo toàn bộ dòng
    """

    original_len = len(df)

    if product_col and product_col in df.columns:
        df_clean = df.drop_duplicates(subset=[product_col])
    else:
        df_clean = df.drop_duplicates()

    removed = original_len - len(df_clean)

    return df_clean, removed
