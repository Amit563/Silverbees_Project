from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import pandas as pd
import numpy as np
import pickle

app = FastAPI()

# Load models
lr = pickle.load(open("models/lr.pkl", "rb"))
ridge = pickle.load(open("models/ridge.pkl", "rb"))
dt = pickle.load(open("models/dt.pkl", "rb"))
rf = pickle.load(open("models/rf.pkl", "rb"))

# Load recent data
df = pd.read_csv("models/recent_data.csv")

# =========================
# FEATURE CREATION FUNCTION
# =========================
def create_features(day, month, year):
    temp = df.copy()

    # simulate new row
    last_close = temp['Close'].iloc[-1]

    new_row = {
        'Close': last_close,
        'Date': f"{year}-{month}-{day}"
    }

    temp = pd.concat([temp, pd.DataFrame([new_row])], ignore_index=True)

    temp['Date'] = pd.to_datetime(temp['Date'])

    temp['day'] = temp['Date'].dt.day
    temp['month'] = temp['Date'].dt.month
    temp['year'] = temp['Date'].dt.year
    temp['dayofweek'] = temp['Date'].dt.dayofweek

    temp['return_1'] = temp['Close'].pct_change(1)
    temp['return_3'] = temp['Close'].pct_change(3)
    temp['return_7'] = temp['Close'].pct_change(7)

    temp['rolling_std_5'] = temp['Close'].rolling(5).std()
    temp['ema_20'] = temp['Close'].ewm(span=20).mean()
    temp['ema_diff'] = temp['Close'] - temp['ema_20']
    temp['volatility'] = temp['Close'].rolling(10).std()

    temp.dropna(inplace=True)

    last = temp.iloc[-1]

    features = np.array([[
        last['return_1'], last['return_3'], last['return_7'],
        last['rolling_std_5'],
        last['ema_diff'],
        last['volatility'],
        last['day'], last['month'], last['year'], last['dayofweek']
    ]])

    return features

# =========================
# API ROUTE
# =========================
@app.get("/predict/{model}")
def predict(model: str, day: int, month: int, year: int):

    features = create_features(day, month, year)

    if model == "lr":
        pred = lr.predict(features)
    elif model == "ridge":
        pred = ridge.predict(features)
    elif model == "dt":
        pred = dt.predict(features)
    elif model == "rf":
        pred = rf.predict(features)
    else:
        return {"error": "Invalid model"}

    return {"prediction": float(pred[0])}

# Serve UI
app.mount("/", StaticFiles(directory="static", html=True), name="static")