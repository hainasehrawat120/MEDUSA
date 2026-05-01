# %% [markdown]
# # MEDUSA — Scam/Spam Classifier Training (DistilBERT)
# **Datasets**: spam.csv (5.5K rows) + IIIT-D SMS Dataset (2K txt files)
# **Output**: scam_classifier.onnx (~40MB quantized)
# **Runtime**: Google Colab GPU (T4)

# %% — Install dependencies
!pip install -q transformers datasets accelerate onnx onnxruntime optimum[onnxruntime] scikit-learn

# %% — Mount Drive & Upload Data
from google.colab import files
import os, glob, pandas as pd, numpy as np

# Option 1: Upload directly
# uploaded = files.upload()  # Upload spam.csv + IIIT-D folder as zip

# Option 2: Mount Google Drive (recommended)
from google.colab import drive
drive.mount('/content/drive')

# === SET YOUR DATA PATH HERE ===
DATA_DIR = '/content/drive/MyDrive/medusa_data'  # Change this to your folder
# Upload these files to that folder:
#   - spam.csv
#   - IIIT-D_SMS_Dataset/ (folder with Ham SMSes/ and Spam SMSes/)

# %% — Load & Merge Datasets
def load_iiitd_sms(data_dir):
    """Load IIIT-D SMS dataset from individual text files."""
    rows = []
    ham_dir = os.path.join(data_dir, 'IIIT-D_SMS_Dataset', 'Ham SMSes')
    spam_dir = os.path.join(data_dir, 'IIIT-D_SMS_Dataset', 'Spam SMSes')

    for f in glob.glob(os.path.join(ham_dir, '*.txt')):
        try:
            text = open(f, 'r', encoding='utf-8', errors='ignore').read().strip()
            if text:
                rows.append({'text': text, 'label': 0})  # 0 = ham/safe
        except:
            pass

    for f in glob.glob(os.path.join(spam_dir, '*.txt')):
        try:
            text = open(f, 'r', encoding='utf-8', errors='ignore').read().strip()
            if text:
                rows.append({'text': text, 'label': 1})  # 1 = spam/scam
        except:
            pass

    return pd.DataFrame(rows)


def load_spam_csv(data_dir):
    """Load spam.csv (UCI SMS Spam Collection format)."""
    df = pd.read_csv(os.path.join(data_dir, 'spam.csv'), encoding='latin-1')
    # Columns: v1 (label), v2 (text), rest are NaN
    df = df[['v1', 'v2']].rename(columns={'v1': 'label_str', 'v2': 'text'})
    df['label'] = (df['label_str'] == 'spam').astype(int)
    df = df[['text', 'label']].dropna()
    return df


# Load both
df_sms = load_iiitd_sms(DATA_DIR)
df_spam = load_spam_csv(DATA_DIR)

# Merge
df = pd.concat([df_sms, df_spam], ignore_index=True)
df = df.dropna(subset=['text'])
df = df[df['text'].str.len() > 5]  # Remove very short texts
df = df.drop_duplicates(subset=['text'])

print(f"Total samples: {len(df)}")
print(f"Label distribution:\n{df['label'].value_counts()}")
print(f"\nSample spam:\n{df[df['label']==1].iloc[0]['text'][:200]}")
print(f"\nSample ham:\n{df[df['label']==0].iloc[0]['text'][:200]}")

# %% — Train/Val Split
from sklearn.model_selection import train_test_split

train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
print(f"Train: {len(train_df)}, Val: {len(val_df)}")

# %% — Create HuggingFace Dataset
from datasets import Dataset

train_dataset = Dataset.from_pandas(train_df[['text', 'label']].reset_index(drop=True))
val_dataset = Dataset.from_pandas(val_df[['text', 'label']].reset_index(drop=True))

# %% — Tokenize
from transformers import AutoTokenizer

MODEL_NAME = 'distilbert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(batch['text'], padding='max_length', truncation=True, max_length=128)

train_dataset = train_dataset.map(tokenize_fn, batched=True, batch_size=256)
val_dataset = val_dataset.map(tokenize_fn, batched=True, batch_size=256)

train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
val_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])

# %% — Fine-tune DistilBERT
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score, classification_report
import torch

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: 'safe', 1: 'scam'},
    label2id={'safe': 0, 'scam': 1}
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1': f1_score(labels, preds, average='weighted'),
    }

training_args = TrainingArguments(
    output_dir='./scam_classifier_output',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    logging_steps=50,
    fp16=torch.cuda.is_available(),
    report_to='none',
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()

# %% — Evaluate
results = trainer.evaluate()
print(f"\n{'='*50}")
print(f"Validation Accuracy: {results['eval_accuracy']:.4f}")
print(f"Validation F1:       {results['eval_f1']:.4f}")
print(f"{'='*50}")

# Detailed classification report
preds = trainer.predict(val_dataset)
pred_labels = np.argmax(preds.predictions, axis=-1)
print("\nClassification Report:")
print(classification_report(val_df['label'].values, pred_labels, target_names=['safe', 'scam']))

# %% — Export to ONNX (quantized for Jetson Nano)
from pathlib import Path

SAVE_DIR = './scam_classifier_final'
trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

# Export to ONNX using optimum
from optimum.onnxruntime import ORTModelForSequenceClassification
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from optimum.onnxruntime import ORTQuantizer

# Load and export to ONNX
ort_model = ORTModelForSequenceClassification.from_pretrained(SAVE_DIR, export=True)
onnx_save_dir = './scam_classifier_onnx'
ort_model.save_pretrained(onnx_save_dir)
tokenizer.save_pretrained(onnx_save_dir)

# Quantize to INT8 for edge deployment
quantizer = ORTQuantizer.from_pretrained(onnx_save_dir)
qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
quantizer.quantize(save_dir='./scam_classifier_onnx_quantized', quantization_config=qconfig)

print(f"\nONNX model saved to: ./scam_classifier_onnx_quantized/")
print(f"Model size: {os.path.getsize('./scam_classifier_onnx_quantized/model_quantized.onnx') / 1e6:.1f} MB")

# %% — Test ONNX Inference
import onnxruntime as ort

session = ort.InferenceSession('./scam_classifier_onnx_quantized/model_quantized.onnx')

test_texts = [
    "Hey, are we still meeting for dinner tonight?",
    "URGENT: Your bank account has been compromised! Click here to verify: http://scam.link",
    "Congratulations! You've won Rs 50,00,000! Send your Aadhaar and PAN to claim now!",
    "Mom, I'll be home by 7pm. Need anything from the store?",
    "Dear customer, your OTP is 482910. Do NOT share this with anyone.",
]

for text in test_texts:
    inputs = tokenizer(text, return_tensors='np', padding='max_length', truncation=True, max_length=128)
    outputs = session.run(None, {
        'input_ids': inputs['input_ids'].astype(np.int64),
        'attention_mask': inputs['attention_mask'].astype(np.int64),
    })
    probs = np.exp(outputs[0]) / np.exp(outputs[0]).sum(axis=-1, keepdims=True)
    pred = 'SCAM' if np.argmax(probs) == 1 else 'SAFE'
    conf = probs[0][np.argmax(probs)] * 100
    print(f"[{pred} {conf:.0f}%] {text[:80]}")

# %% — Download model to local machine
# Copy to Google Drive for easy transfer to Jetson
import shutil
DRIVE_SAVE = '/content/drive/MyDrive/medusa_models'
os.makedirs(DRIVE_SAVE, exist_ok=True)
shutil.copytree('./scam_classifier_onnx_quantized', f'{DRIVE_SAVE}/scam_classifier', dirs_exist_ok=True)
print(f"\nModel saved to Google Drive: {DRIVE_SAVE}/scam_classifier/")
print("Transfer this folder to Jetson Nano: medusa/models/scam_classifier.onnx")
