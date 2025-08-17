import joblib
import pandas as pd
import sys
import os

def predict():
    # Verify files exist
    required_files = [
        "./data/synthetic_sensor_data.csv",
        "./models/model.pkl"
    ]
    for f in required_files:
        if not os.path.exists(f):
            print(f"❌ Error: Missing {f}. First run generate_data.py and train_model.py")
            sys.exit(1)
    
    # Load data and model
    df = pd.read_csv("./data/synthetic_sensor_data.csv")
    model = joblib.load("./models/model.pkl")
    
    # Feature engineering (same as in training)
    features = df.assign(
        temp_change = lambda x: x["temperature"].diff(),
        vib_increase = lambda x: x["vibration"].pct_change()
    ).dropna()  # This removes the first row with NaN values
    
    # Get predictions only for rows with features
    failure_probs = model.predict_proba(
        features[["temperature", "vibration", "pressure", "temp_change", "vib_increase"]]
    )[:, 1]
    
    # Initialize full-length results with NaN
    df["failure_prob"] = None
    
    # Assign predictions only to rows that had features
    df.loc[features.index, "failure_prob"] = failure_probs
    
    # Print alerts (only rows with predictions)
    alerts = df[df["failure_prob"] > 0.7].dropna(subset=["failure_prob"])
    if not alerts.empty:
        print("🚨 Failure Predictions:")
        print(alerts[["timestamp", "failure_prob"]].head())
    else:
        print("✅ No failures predicted")

if __name__ == "__main__":
    predict()