import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import sys
import os

def train():
    # Check if data exists
    if not os.path.exists("./data/synthetic_sensor_data.csv"):
        print("❌ Error: First run generate_data.py to create dataset")
        sys.exit(1)
        
    df = pd.read_csv("./data/synthetic_sensor_data.csv")
    
    # Feature engineering
    features = df.assign(
        temp_change = lambda x: x["temperature"].diff(),
        vib_increase = lambda x: x["vibration"].pct_change()
    ).dropna()
    
    # Train model
    model = RandomForestClassifier(n_estimators=50)
    model.fit(
        features[["temperature", "vibration", "pressure", "temp_change", "vib_increase"]],
        features["failure"]
    )
    
    joblib.dump(model, "./models/model.pkl")
    print("Model trained. Now run predict.py")

if __name__ == "__main__":
    train()