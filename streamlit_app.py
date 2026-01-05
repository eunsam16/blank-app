import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score

# 網頁標題
st.title("國際主要股價指數趨勢預測系統")
st.write("選擇任一月份，預測下一個月台灣加權指數漲跌趨勢")

# 讀取資料
data = pd.read_csv("stock_index.csv")
data = data.sort_values("月別").reset_index(drop=True)

# 載入模型與 scaler
model = joblib.load("stock_model.pkl")
scaler = joblib.load("scaler.pkl")

# 特徵欄位
features = [
    "台灣-加權指數",
    "台灣-上櫃指數",
    "美國-那斯達克指數",
    "美國-道瓊工業指數",
    "日本-日經225指數",
    "新加坡-海峽時報指數",
    "南韓-綜合指數",
    "倫敦-金融時報指數",
    "中國-上海綜合指數",
    "中國-香港恆生指數"
]

# 選擇月份
st.subheader("查詢月份")
month_list = data["月別"].tolist()
selected_month = st.selectbox("請選擇月份", month_list, index=len(month_list)-1)

# 取得選定月份資料
row = data[data["月別"] == selected_month].iloc[0]

# 顯示該月份指數
st.write("### 該月份國際股價指數")
st.dataframe(row[features].to_frame(name="指數值"))



# 模型預測與機率
if st.button("預測下一個月台股趨勢"):

    # 計算下一個月
    month_date = pd.to_datetime(selected_month)
    next_month = month_date + pd.DateOffset(months=1)
    next_month_str = next_month.strftime("%Y-%m")

    # 預測
    X_input = np.array(row[features]).reshape(1, -1)
    X_input_scaled = scaler.transform(X_input)
    result = model.predict(X_input_scaled)[0]
    prob = model.predict_proba(X_input_scaled)[0]  # 機率 [下跌, 上漲]

    # 顯示結果
    if result == 1:
        st.success(f"📈 預測結果：{next_month_str} 台灣加權指數 上漲 ({prob[1]*100:.1f}%)")
    else:
        st.error(f"📉 預測結果：{next_month_str} 台灣加權指數 下跌或持平 ({prob[0]*100:.1f}%)")


