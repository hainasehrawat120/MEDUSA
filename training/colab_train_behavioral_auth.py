# %% [markdown]
# # MEDUSA — Behavioral Authentication Training
# **Dataset**: DSL-StrongPasswordData.csv (keystroke dynamics)
# **Models**: IsolationForest (anomaly) + LSTM Autoencoder (sequence anomaly)
# **Output**: user_baseline.pkl + behavioral_lstm.onnx

# %% — Install dependencies
!pip install -q torch onnx onnxruntime scikit-learn joblib

# %% — Mount Drive
from google.colab import drive
drive.mount('/content/drive')

DATA_DIR = '/content/drive/MyDrive/medusa_data'  # Change to your path

# %% — Load Keystroke Dataset
import pandas as pd
import numpy as np
import os

df = pd.read_csv(os.path.join(DATA_DIR, 'DSL-StrongPasswordData.csv'))
print(f"Shape: {df.shape}")
print(f"Subjects: {df['subject'].nunique()}")
print(f"Columns: {list(df.columns[:10])}...")

# Columns are keystroke timings: H.key (hold time), DD.key1.key2 (down-down), UD.key1.key2 (up-down)
# subject = user ID, sessionIndex = session, rep = repetition within session

# %% — Feature Engineering
# Extract timing features (exclude metadata columns)
meta_cols = ['subject', 'sessionIndex', 'rep']
feature_cols = [c for c in df.columns if c not in meta_cols]
print(f"Feature columns: {len(feature_cols)}")

# Normalize features per subject (z-score)
from sklearn.preprocessing import StandardScaler

df_features = df[feature_cols].copy()
scaler = StandardScaler()
df_scaled = pd.DataFrame(
    scaler.fit_transform(df_features),
    columns=feature_cols,
    index=df.index
)
df_scaled['subject'] = df['subject'].values

# %% — Train IsolationForest (Per-User Anomaly Detection)
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
import joblib

# Train a global model on ALL users first (detect outlier typing patterns)
X_all = df_scaled[feature_cols].values

iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.05,  # Expect ~5% anomalies
    random_state=42,
    n_jobs=-1,
)
iso_forest.fit(X_all)

# Test: scores for each sample (-1 = anomaly, 1 = normal)
scores = iso_forest.decision_function(X_all)
preds = iso_forest.predict(X_all)
print(f"Normal: {(preds == 1).sum()}, Anomaly: {(preds == -1).sum()}")
print(f"Anomaly rate: {(preds == -1).mean():.2%}")

# Per-user model: train on one user, test with another user's data
subjects = df['subject'].unique()
print(f"\nPer-user demo — Training on user: {subjects[0]}")

user_data = df_scaled[df_scaled['subject'] == subjects[0]][feature_cols].values
other_data = df_scaled[df_scaled['subject'] == subjects[1]][feature_cols].values

user_iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
user_iso.fit(user_data)

# Same user should be mostly normal
same_preds = user_iso.predict(user_data)
# Different user should be mostly anomaly
diff_preds = user_iso.predict(other_data)
print(f"Same user — Normal: {(same_preds == 1).mean():.1%}")
print(f"Diff user — Anomaly: {(diff_preds == -1).mean():.1%}")

# %% — LSTM Autoencoder for Sequence Anomaly Detection
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, latent_dim=16, num_layers=1):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.enc_to_latent = nn.Linear(hidden_dim, latent_dim)
        self.latent_to_dec = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x shape: (batch, seq_len=1, features)
        enc_out, (h, c) = self.encoder(x)
        latent = self.enc_to_latent(enc_out)
        dec_in = self.latent_to_dec(latent)
        dec_out, _ = self.decoder(dec_in)
        reconstructed = self.output_layer(dec_out)
        return reconstructed


input_dim = len(feature_cols)

# Reshape data: each row is a sequence of length 1 (single keystroke sample)
X_tensor = torch.FloatTensor(df_scaled[feature_cols].values).unsqueeze(1)  # (N, 1, features)

# Train on first 80%, validate on last 20%
split_idx = int(0.8 * len(X_tensor))
X_train = X_tensor[:split_idx]
X_val = X_tensor[split_idx:]

train_loader = DataLoader(TensorDataset(X_train, X_train), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, X_val), batch_size=64)

# %% — Train LSTM Autoencoder
model = LSTMAutoencoder(input_dim=input_dim, hidden_dim=32, latent_dim=16)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f"Training on: {device}")

EPOCHS = 50
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            output = model(batch_x)
            val_loss += criterion(output, batch_y).item()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} — Train Loss: {train_loss/len(train_loader):.6f}, Val Loss: {val_loss/len(val_loader):.6f}")

# %% — Compute Anomaly Threshold
model.eval()
reconstruction_errors = []
with torch.no_grad():
    for batch_x, _ in DataLoader(TensorDataset(X_train, X_train), batch_size=64):
        batch_x = batch_x.to(device)
        output = model(batch_x)
        errors = ((output - batch_x) ** 2).mean(dim=(1, 2))
        reconstruction_errors.extend(errors.cpu().numpy())

errors = np.array(reconstruction_errors)
threshold = np.percentile(errors, 95)  # 95th percentile as anomaly threshold
print(f"\nAnomaly threshold (95th percentile): {threshold:.6f}")
print(f"Mean reconstruction error: {errors.mean():.6f}")
print(f"Std reconstruction error: {errors.std():.6f}")

# %% — Export Models
SAVE_DIR = '/content/drive/MyDrive/medusa_models'
os.makedirs(SAVE_DIR, exist_ok=True)

# Save IsolationForest
joblib.dump({
    'model': iso_forest,
    'scaler': scaler,
    'feature_cols': feature_cols,
}, os.path.join(SAVE_DIR, 'behavioral_isolation_forest.pkl'))

# Save per-user model template
joblib.dump({
    'model': user_iso,
    'scaler': scaler,
    'feature_cols': feature_cols,
    'subject': subjects[0],
}, os.path.join(SAVE_DIR, 'user_baseline.pkl'))

# Export LSTM to ONNX
model_cpu = model.cpu()
model_cpu.eval()
dummy_input = torch.randn(1, 1, input_dim)
torch.onnx.export(
    model_cpu,
    dummy_input,
    os.path.join(SAVE_DIR, 'behavioral_lstm.onnx'),
    input_names=['keystroke_features'],
    output_names=['reconstructed'],
    dynamic_axes={'keystroke_features': {0: 'batch'}, 'reconstructed': {0: 'batch'}},
    opset_version=13,
)

# Save threshold and config
joblib.dump({
    'threshold': threshold,
    'mean_error': float(errors.mean()),
    'std_error': float(errors.std()),
    'input_dim': input_dim,
    'feature_cols': feature_cols,
}, os.path.join(SAVE_DIR, 'behavioral_config.pkl'))

print(f"\nModels saved to: {SAVE_DIR}/")
print(f"  - behavioral_isolation_forest.pkl")
print(f"  - user_baseline.pkl")
print(f"  - behavioral_lstm.onnx ({os.path.getsize(os.path.join(SAVE_DIR, 'behavioral_lstm.onnx')) / 1e3:.1f} KB)")
print(f"  - behavioral_config.pkl")
