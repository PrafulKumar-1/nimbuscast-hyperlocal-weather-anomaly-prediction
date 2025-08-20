import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from datetime import datetime, timedelta

# Generate synthetic weather data
def generate_synthetic_data(num_samples=100):
    data = {
        'timestamp': [datetime.now() - timedelta(days=i) for i in range(num_samples)],
        'temperature': np.random.uniform(10, 30, num_samples),
        'humidity': np.random.uniform(50, 90, num_samples),
        'wind_speed': np.random.uniform(0, 15, num_samples),
        'pressure': np.random.uniform(1000, 1020, num_samples),
        'anomaly': np.random.choice([0, 1], num_samples, p=[0.9, 0.1])  # 10% anomalies
    }
    df = pd.DataFrame(data)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    df = df.sort_index()
    return df

# Prepare the data
def prepare_data(df):
    df['temperature_lag1'] = df['temperature'].shift(1)
    df['humidity_lag1'] = df['humidity'].shift(1)
    df['wind_speed_lag1'] = df['wind_speed'].shift(1)
    df['pressure_lag1'] = df['pressure'].shift(1)
    df = df.dropna() # Remove rows with NaN values after shifting
    return df

# Train the model
def train_model(df):
    X = df[['temperature', 'humidity', 'wind_speed', 'pressure', 'temperature_lag1', 'humidity_lag1', 'wind_speed_lag1', 'pressure_lag1']]
    y = df['anomaly']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test

# Evaluate the model
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Mean Squared Error: {mse}")
    return y_pred

# Predict anomaly for a new data point
def predict_anomaly(model, temperature, humidity, wind_speed, pressure, df):
    # Use the most recent values as lag values
    temperature_lag1 = df['temperature'].iloc[-1]
    humidity_lag1 = df['humidity'].iloc[-1]
    wind_speed_lag1 = df['wind_speed'].iloc[-1]
    pressure_lag1 = df['pressure'].iloc[-1]

    new_data = pd.DataFrame({
        'temperature': [temperature],
        'humidity': [humidity],
        'wind_speed': [wind_speed],
        'pressure': [pressure],
        'temperature_lag1': [temperature_lag1],
        'humidity_lag1': [humidity_lag1],
        'wind_speed_lag1': [wind_speed_lag1],
        'pressure_lag1': [pressure_lag1]
    })
    prediction = model.predict(new_data)[0]
    return prediction

# Main function
def main():
    # Generate synthetic data
    df = generate_synthetic_data(num_samples=100)

    # Prepare the data
    df = prepare_data(df)

    # Train the model
    model, X_test, y_test = train_model(df)

    # Evaluate the model
    y_pred = evaluate_model(model, X_test, y_test)

    # Predict anomaly for a new data point
    new_temperature = 25
    new_humidity = 75
    new_wind_speed = 5
    new_pressure = 1015
    anomaly_prediction = predict_anomaly(model, new_temperature, new_humidity, new_wind_speed, new_pressure, df)

    print(f"Predicted anomaly for new data: {anomaly_prediction}")

if __name__ == "__main__":
    main()