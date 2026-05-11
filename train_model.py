# train the AI model to predict PM2.5 pollution
import pandas as pd
import sklearn.preprocessing as pp
from tensorflow import keras
import numpy as np
import joblib
# wind direction map
wind_dir_map = {
    'N':0,
    'NE':45,
    'E':90,
    'SE':135,
    'S':180,
    'SW':225,
    'W':270,
    'NW':315,
    'cv':135
}
# load data
df = pd.read_csv('datasets/pollution_train.csv')
# preprocessing
df.drop(['date'], axis=1, inplace=True)
df['wnd_deg'] = df['wnd_dir'].map(wind_dir_map)
radians = np.deg2rad(df['wnd_deg'])
df['wnd_x'] = df['wnd_spd'] * np.cos(radians)
df['wnd_y'] = df['wnd_spd'] * np.sin(radians)
df.drop(columns=['wnd_dir','wnd_deg','wnd_spd'],inplace=True)
X = df.drop(columns=['pollution'])
y = df['pollution']
scaler_X = pp.MinMaxScaler()
scaler_y = pp.MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.values.reshape(-1,1))
joblib.dump(scaler_X,'scalers/scaler_X.pkl')
joblib.dump(scaler_y,'scalers/scaler_y.pkl')
# model
model = keras.Sequential([
    keras.layers.Dense(64,activation='tanh',input_shape=(X.shape[1],)),
    keras.layers.Dense(32,activation='tanh'),
    keras.layers.Dense(16,activation='tanh'),
    keras.layers.Dense(8,activation='tanh'),
    keras.layers.Dense(4,activation='tanh'),
    keras.layers.Dense(2,activation='tanh'),
    keras.layers.Dense(1)
])
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)
# training
model.fit(X_scaled,y_scaled,epochs=16,validation_split=0.2)
# saving
model.save('models/pollution_model.h5')