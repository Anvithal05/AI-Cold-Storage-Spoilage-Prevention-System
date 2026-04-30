import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.preprocessing import LabelEncoder
import joblib

def train_models():
    try:
        df = pd.read_csv('dataset.csv')
    except FileNotFoundError:
        print("Dataset not found. Run data_generator.py first.")
        return

    # Encoding product type
    le = LabelEncoder()
    df['product_type_encoded'] = le.fit_transform(df['product_type'])
    
    # Features for Spoilage and Shelf Life
    X = df[['temperature', 'humidity', 'product_type_encoded', 'age_days']]
    
    # 1. Spoilage Prediction (Classifier)
    y_spoil = df['spoiled']
    X_train, X_test, y_train, y_test = train_test_split(X, y_spoil, test_size=0.2, random_state=42)
    
    spoil_model = RandomForestClassifier(n_estimators=100, random_state=42)
    spoil_model.fit(X_train, y_train)
    print(f"Spoilage Model Score: {spoil_model.score(X_test, y_test)}")
    
    # 2. Shelf Life Prediction (Regressor)
    y_shelf = df['shelf_life_days']
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_shelf, test_size=0.2, random_state=42)
    
    shelf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    shelf_model.fit(X_train_r, y_train_r)
    print(f"Shelf Life Model Score: {shelf_model.score(X_test_r, y_test_r)}")
    
    # 3. Anomaly Detection (Isolation Forest)
    # Features: sudden spikes in temp or power
    X_anomaly = df[['temperature', 'power_usage', 'humidity']]
    anomaly_model = IsolationForest(contamination=0.05, random_state=42)
    anomaly_model.fit(X_anomaly)
    
    # Save models and encoder
    joblib.dump(spoil_model, 'spoilage_model.joblib')
    joblib.dump(shelf_model, 'shelf_life_model.joblib')
    joblib.dump(anomaly_model, 'anomaly_model.joblib')
    joblib.dump(le, 'label_encoder.joblib')
    
    print("All models trained and saved successfully.")

if __name__ == "__main__":
    train_models()
