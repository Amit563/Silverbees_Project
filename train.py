import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/Cleaned_SILVERBEES.csv")

# =========================
# CLEAN COLUMN NAMES (VERY IMPORTANT)
# =========================
df.columns = df.columns.str.strip().str.lower()

print("Columns:", df.columns)

# =========================
# FIX DATE COLUMN
# =========================
if 'date' not in df.columns:
    print("❌ Date column not found")
    exit()

df['Date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')

# =========================
# FIX CLOSE COLUMN
# =========================
if 'close' in df.columns:
    df.rename(columns={'close': 'Close'}, inplace=True)
elif 'close price' in df.columns:
    df.rename(columns={'close price': 'Close'}, inplace=True)
elif 'adj close' in df.columns:
    df.rename(columns={'adj close': 'Close'}, inplace=True)
else:
    print("❌ Close column not found")
    print(df.columns)
    exit()

# Convert Close to numeric
df['Close'] = df['Close'].astype(str).str.replace(',', '').astype(float)

# =========================
# REMOVE INVALID DATES
# =========================
df = df.dropna(subset=['Date'])

df = df.sort_values('Date')

# =========================
# EDA + DATE FEATURES
# =========================
df['year'] = df['Date'].dt.year
df['month'] = df['Date'].dt.month
df['day'] = df['Date'].dt.day
df['dayofweek'] = df['Date'].dt.dayofweek

# =========================
# FEATURE ENGINEERING (IMPROVED)
# =========================

# Returns
df['return_1'] = df['Close'].pct_change(1)
df['return_2'] = df['Close'].pct_change(2)
df['return_3'] = df['Close'].pct_change(3)
df['return_7'] = df['Close'].pct_change(7)

# Lag Features
df['lag_1'] = df['Close'].shift(1)
df['lag_2'] = df['Close'].shift(2)
df['lag_3'] = df['Close'].shift(3)

# Rolling Mean
df['rolling_mean_3'] = df['Close'].rolling(3).mean()
df['rolling_mean_5'] = df['Close'].rolling(5).mean()
df['rolling_mean_10'] = df['Close'].rolling(10).mean()

# Rolling Std
df['rolling_std_5'] = df['Close'].rolling(5).std()
df['rolling_std_10'] = df['Close'].rolling(10).std()

# EMA
df['ema_10'] = df['Close'].ewm(span=10).mean()
df['ema_20'] = df['Close'].ewm(span=20).mean()
df['ema_diff'] = df['ema_10'] - df['ema_20']

# Volume features
df['volume_change'] = df['volume'].pct_change()
df['volume_ma'] = df['volume'].rolling(5).mean()

# Price spread
df['high_low_diff'] = df['high'] - df['low']

# Momentum
df['momentum'] = df['Close'] - df['Close'].shift(5)

# RSI
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / loss
df['rsi'] = 100 - (100 / (1 + rs))

# Bollinger Bands
df['bb_mean'] = df['Close'].rolling(20).mean()
df['bb_std'] = df['Close'].rolling(20).std()
df['bb_upper'] = df['bb_mean'] + 2 * df['bb_std']
df['bb_lower'] = df['bb_mean'] - 2 * df['bb_std']

df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])


# TARGET
df['target'] = df['Close'].pct_change().shift(-1) * 100

# Remove NaNs after feature creation
df.dropna(inplace=True)

# =========================
# FEATURES
# =========================
FEATURES = [
    'return_1', 'return_2', 'return_3', 'return_7',
    'lag_1', 'lag_2', 'lag_3',
    'rolling_mean_3', 'rolling_mean_5', 'rolling_mean_10',
    'rolling_std_5', 'rolling_std_10',
    'ema_diff',
    'volume_change', 'volume_ma',
    'high_low_diff',
    'momentum', 'rsi', 'bb_position',
    'day', 'month', 'dayofweek'
]

X = df[FEATURES]
y = df['target']

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

pickle.dump(scaler, open("models/scaler.pkl", "wb"))

# =========================
# MODELS
# =========================
models = {
    "lr": LinearRegression(),
    "ridge": Ridge(alpha=1.0),
    "dt": DecisionTreeRegressor(max_depth=5),
    "rf": RandomForestRegressor(n_estimators=100)
}

# =========================
# TRAIN + SAVE
# =========================
for name, model in models.items():
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)

    # Custom Accuracy (MAPE-based)
    accuracy = 100 - (np.mean(np.abs(y_test - pred)) / np.mean(np.abs(y_test)) * 100)

    print(f"\n{name.upper()} RESULTS")
    print("R2:", r2)
    print("MAE:", mae)
    print("Accuracy (%):", accuracy)

    pickle.dump(model, open(f"models/{name}.pkl", "wb"))

# Save recent data for API
df.tail(20).to_csv("models/recent_data.csv", index=False)

print("\n✅ Training Complete & Models Saved")