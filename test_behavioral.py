import os
import joblib
import onnxruntime as ort
import numpy as np

# Paths
MODELS_DIR = "models"
LSTM_PATH = os.path.join(MODELS_DIR, "behavioral_lstm.onnx")
GLOBAL_ISO_PATH = os.path.join(MODELS_DIR, "behavioral_isolation_forest.pkl")
USER_ISO_PATH = os.path.join(MODELS_DIR, "user_baseline.pkl")
CONFIG_PATH = os.path.join(MODELS_DIR, "behavioral_config.pkl")

def test_behavioral_model():
    print("=== MEDUSA Behavioral Auth Tester ===")
    
    # 1. Check if files exist
    for p in [LSTM_PATH, GLOBAL_ISO_PATH, USER_ISO_PATH, CONFIG_PATH]:
        if not os.path.exists(p):
            print(f"ERROR: Missing model file -> {p}")
            print("Please download it from Google Drive into the 'medusa/models/' folder.")
            return

    # 2. Load Config and Scaler
    print("[*] Loading configurations and scalers...")
    config = joblib.load(CONFIG_PATH)
    global_iso_data = joblib.load(GLOBAL_ISO_PATH)
    user_iso_data = joblib.load(USER_ISO_PATH)
    
    scaler = global_iso_data['scaler']
    feature_cols = config['feature_cols']
    threshold = config['threshold']
    input_dim = config['input_dim']
    
    print(f"[*] Expected Features: {input_dim}")
    print(f"[*] Anomaly Threshold (MSE): {threshold:.6f}")

    # 3. Load Models
    print("[*] Loading ONNX LSTM and Isolation Forests...")
    session = ort.InferenceSession(LSTM_PATH)
    global_iso = global_iso_data['model']
    user_iso = user_iso_data['model']
    
    # 4. Generate some mock keystroke data
    # Scenario A: "Normal" typing pattern (close to mean 0 since we use StandardScaler)
    normal_keystrokes = np.random.normal(loc=0.0, scale=0.5, size=(1, input_dim)).astype(np.float32)
    
    # Scenario B: "Anomalous" typing pattern (erratic typing, unusual flight times)
    anomalous_keystrokes = np.random.normal(loc=3.0, scale=2.0, size=(1, input_dim)).astype(np.float32)

    def evaluate_keystroke(features, name):
        print(f"\n--- Testing Scenario: {name} ---")
        
        # Isolation Forest Prediction (1 = Normal, -1 = Anomaly)
        global_pred = global_iso.predict(features)[0]
        user_pred = user_iso.predict(features)[0]
        
        # LSTM Autoencoder Reconstruction Error
        # Input shape expected by ONNX: (batch=1, seq_len=1, features)
        lstm_input = features.reshape(1, 1, input_dim)
        reconstructed = session.run(None, {"keystroke_features": lstm_input})[0]
        
        mse = np.mean((lstm_input - reconstructed) ** 2)
        
        # Decision Logic
        is_lstm_anomaly = mse > threshold
        is_global_anomaly = global_pred == -1
        is_user_anomaly = user_pred == -1
        
        print(f"  Isolation Forest (Global) : {'ANOMALY' if is_global_anomaly else 'NORMAL'}")
        print(f"  Isolation Forest (User)   : {'ANOMALY' if is_user_anomaly else 'NORMAL'}")
        print(f"  LSTM Reconstruction MSE   : {mse:.6f} (Threshold: {threshold:.6f})")
        print(f"  LSTM Decision             : {'ANOMALY' if is_lstm_anomaly else 'NORMAL'}")
        
        # Final combined decision (if LSTM or User ISO flags it, consider it suspicious)
        if is_lstm_anomaly or is_user_anomaly:
            print("  >>> FINAL RESULT: 🚨 INTRUDER DETECTED (System would lock!)")
        else:
            print("  >>> FINAL RESULT: ✅ AUTHENTIC USER")

    # Run evaluations
    evaluate_keystroke(normal_keystrokes, "Authorized User Typing")
    evaluate_keystroke(anomalous_keystrokes, "Unknown Intruder Typing")

if __name__ == "__main__":
    test_behavioral_model()
