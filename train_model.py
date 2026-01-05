import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1️⃣ 讀取資料
data = pd.read_csv("stock_index.csv")

# 2️⃣ 依時間排序（非常重要）
data = data.sort_values("月別").reset_index(drop=True)

# 3️⃣ 建立 label：下個月台灣加權指數是否上漲
data["next_taiwan_index"] = data["台灣-加權指數"].shift(-1)
data["label"] = (data["next_taiwan_index"] > data["台灣-加權指數"]).astype(int)

# 移除最後一筆（因為沒有下個月）
data = data.dropna()

# 4️⃣ 特徵欄位（Features）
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

X = data[features]
y = data["label"]

# 5️⃣ 切分訓練集與測試集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# 6️⃣ 標準化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7️⃣ 訓練模型
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train_scaled, y_train)

# 8️⃣ 測試模型
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"模型測試準確率：{accuracy:.2f}")

# 9️⃣ 儲存模型與 scaler
joblib.dump(model, "stock_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ 模型與 scaler 已儲存完成")
