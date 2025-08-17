import pandas as pd
import numpy as np

def generate_sensor_data():
    """Run this once to create the dataset"""
    np.random.seed(42)
    hours = 1000  # ~6 weeks of 10-min intervals
    
    # Base sensor readings
    data = {
        "timestamp": pd.date_range(start="2023-01-01", periods=hours, freq="10min"),
        "temperature": np.random.normal(50, 5, hours),
        "vibration": np.random.normal(2, 0.5, hours),
        "pressure": np.random.normal(100, 10, hours),
        "failure": np.zeros(hours)
    }
    
    # Add 50 failure events
    for failure_point in np.random.choice(hours, 50, replace=False):
        data["failure"][max(0, failure_point-24):failure_point] = 1  # 24-hr warning
        
    pd.DataFrame(data).to_csv("./data/synthetic_sensor_data.csv", index=False)
    print("Dataset generated. Now run train_model.py")

if __name__ == "__main__":
    generate_sensor_data()