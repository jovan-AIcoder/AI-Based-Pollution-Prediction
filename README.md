# AI BASED PM2.5 AIR POLLUTION PREDICTION

A deep learning project for predicting PM2.5 air pollution concentration using atmospheric and meteorological parameters.

This project uses a TensorFlow Dense Neural Network to model the nonlinear relationship between atmospheric conditions and PM2.5 pollution levels.

---

# Features

* PM2.5 prediction using Deep Learning
* Atmospheric feature engineering
* Wind vector decomposition
* Data normalization using MinMaxScaler
* TensorFlow / Keras implementation
* Model evaluation using:

  * MSE
  * RMSE
  * MAE
  * R² Score

---

# Atmospheric Parameters

The model uses the following features:

| Feature | Description          |
| ------- | -------------------- |
| dew     | Dew point            |
| temp    | Air temperature      |
| press   | Atmospheric pressure |
| wnd_dir | Wind direction       |
| wnd_spd | Wind speed           |
| snow    | Snow amount          |
| rain    | Rain amount          |

Target:

* `pollution` → PM2.5 concentration

---

# Wind Vector Engineering

Instead of directly encoding wind direction as categorical values, this project converts wind direction into vector components. This preserves the circular geometry of wind direction and provides a more physically meaningful representation for the neural network.

---

# Neural Network Architecture

```python id="0q8jme"
model = keras.Sequential([
    keras.layers.Dense(64, activation='tanh', input_shape=(X.shape[1],)),
    keras.layers.Dense(32, activation='tanh'),
    keras.layers.Dense(16, activation='tanh'),
    keras.layers.Dense(8, activation='tanh'),
    keras.layers.Dense(4, activation='tanh'),
    keras.layers.Dense(2, activation='tanh'),
    keras.layers.Dense(1)
])
```

---

# Evaluation Metrics

The model is evaluated using:

| Metric | Description                  |
| ------ | ---------------------------- |
| MSE    | Mean Squared Error           |
| RMSE   | Root Mean Squared Error      |
| MAE    | Mean Absolute Error          |
| R²     | Coefficient of Determination |

Example evaluation result:

```text id="w2j8km"
MSE  : 3412.5494
RMSE : 58.4170
MAE  : 37.9561
R²   : 0.6458
```

---

# Project Structure

```text id="j7x4pm"
AI-PM25-Prediction/
│
├── datasets/
│   ├── pollution_train.csv
│   └── pollution_test.csv
│
├── models/
│   └── pollution_model.h5
│
├── scalers/
│   ├── scaler_X.pkl
│   └── scaler_y.pkl
│
├── train.py
├── evaluate_model.py
├── requirements.txt
└── README.md
```

---

# Installation

Clone the repository:

```bash id="p4m7zx"
git clone https://github.com/yourusername/AI-PM25-Prediction.git
cd AI-PM25-Prediction
```

Install dependencies:

```bash id="z9n2aw"
pip install -r requirements.txt
```

---

# Training

Run:

```bash id="h6k3rp"
python train_model.py
```

This will:

* preprocess the dataset
* train the neural network
* save the trained model
* save the scalers

---

# Evaluation

Run:

```bash id="t1x7qe"
python evaluate_model.py
```

The script will:

* preprocess the test dataset
* load the trained model
* evaluate model performance
* print regression metrics

---

# Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Pandas
* Scikit-learn
* Joblib

---

# Future Improvements

Possible future developments:

* LSTM / Temporal forecasting
* Real-time IoT sensor integration
* Air quality visualization dashboard
* Spatial pollution prediction
* Physics-informed neural networks
* Atmospheric transport modeling

---

# License

MIT License

---

# Author

Developed by Jovan ✨🌫️
