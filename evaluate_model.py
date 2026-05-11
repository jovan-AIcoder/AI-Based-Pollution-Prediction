# evaluate_model.py
# evaluate the PM2.5 prediction model

import pandas as pd
import numpy as np
import joblib

from tensorflow import keras
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# ============================================
# WIND DIRECTION MAP
# ============================================

wind_dir_map = {
    'N': 0,
    'NE': 45,
    'E': 90,
    'SE': 135,
    'S': 180,
    'SW': 225,
    'W': 270,
    'NW': 315,
    'cv': 135
}

# ============================================
# LOAD DATASET
# ============================================

df = pd.read_csv('datasets/pollution_test.csv')

# ============================================
# PREPROCESSING
# ============================================

# convert wind direction to degree
df['wnd_deg'] = df['wnd_dir'].map(wind_dir_map)

# convert degree to radians
radians = np.deg2rad(df['wnd_deg'])

# wind vector decomposition
df['wnd_x'] = df['wnd_spd'] * np.cos(radians)
df['wnd_y'] = df['wnd_spd'] * np.sin(radians)

# remove unused columns
df.drop(columns=['wnd_dir', 'wnd_deg', 'wnd_spd'], inplace=True)

# split features and target
X = df.drop(columns=['pollution'])
y = df['pollution']

# ============================================
# LOAD SCALERS
# ============================================

scaler_X = joblib.load('scalers/scaler_X.pkl')
scaler_y = joblib.load('scalers/scaler_y.pkl')

# scaling
X_scaled = scaler_X.transform(X)
y_scaled = scaler_y.transform(y.values.reshape(-1, 1))

# ============================================
# LOAD MODEL
# ============================================

model = keras.models.load_model('models/pollution_model.h5', compile=False)

# ============================================
# PREDICTION
# ============================================

y_pred_scaled = model.predict(X_scaled)

# inverse transform
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_true = scaler_y.inverse_transform(y_scaled)

# ============================================
# EVALUATION
# ============================================

mse = mean_squared_error(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

# ============================================
# RESULTS
# ============================================

print("\n===== MODEL EVALUATION =====\n")

print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R²   : {r2:.4f}")

print("\n============================\n")