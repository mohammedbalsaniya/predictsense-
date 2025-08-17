import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

def plot():
    if not os.path.exists("./data/synthetic_sensor_data.csv"):
        print("❌ Error: First run generate_data.py")
        sys.exit(1)
        
    df = pd.read_csv("./data/synthetic_sensor_data.csv")
    
    plt.figure(figsize=(12, 6))
    plt.plot(df["timestamp"], df["temperature"], label="Temperature (°C)")
    plt.plot(df["timestamp"], df["vibration"]*10, label="Vibration x10")
    plt.xlabel("Time")
    plt.title("Sensor Data")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    plot()