import os
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MODELS_DIR = "models"
ONNX_DIR = os.path.join(MODELS_DIR, "scam_classifier")
ONNX_PATH = os.path.join(ONNX_DIR, "model_quantized.onnx")

def test_scam():
    print("=== MEDUSA Scam/Spam Classifier Test ===\n")

    if not os.path.exists(ONNX_PATH):
        # Try non-quantized
        alt = os.path.join(ONNX_DIR, "model.onnx")
        if os.path.exists(alt):
            onnx_path = alt
        else:
            print(f"ERROR: Model not found at {ONNX_PATH}")
            print("Download scam_classifier/ folder from Google Drive into medusa/models/")
            return
    else:
        onnx_path = ONNX_PATH

    tokenizer = AutoTokenizer.from_pretrained(ONNX_DIR)
    session = ort.InferenceSession(onnx_path)

    test_messages = [
        # Safe
        ("Hey, are we still meeting for dinner tonight?", "SAFE"),
        ("Mom, I'll be home by 7pm. Need anything from the store?", "SAFE"),
        ("Your Amazon order #405-2847593 has been shipped.", "SAFE"),
        ("Meeting rescheduled to 3pm. Please update your calendar.", "SAFE"),
        ("Happy birthday! Hope you have a great day!", "SAFE"),
        # Scam
        ("URGENT: Your bank account has been compromised! Click here to verify", "SCAM"),
        ("Congratulations! You won Rs 50,00,000! Send Aadhaar to claim!", "SCAM"),
        ("Your KYC is expired. Update now or account will be blocked in 24hrs", "SCAM"),
        ("FREE iPhone 15! Click http://bit.ly/free-prize to claim NOW!", "SCAM"),
        ("Dear customer, share your OTP 482910 to complete verification", "SCAM"),
        ("SBI Alert: Unusual login detected. Verify at http://sbi-secure.tk", "SCAM"),
        ("You have been selected for Rs 10 lakh lottery. Call 9876543210", "SCAM"),
    ]

    correct = 0
    for text, expected in test_messages:
        inputs = tokenizer(text, return_tensors="np", padding="max_length", truncation=True, max_length=128)
        outputs = session.run(None, {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        })
        probs = np.exp(outputs[0]) / np.exp(outputs[0]).sum(axis=-1, keepdims=True)
        pred_idx = np.argmax(probs)
        label = "SCAM" if pred_idx == 1 else "SAFE"
        conf = probs[0][pred_idx] * 100

        match = "✅" if label == expected else "❌"
        if label == expected:
            correct += 1
        print(f"  {match} [{label:4s} {conf:5.1f}%] {text[:70]}")

    print(f"\nAccuracy: {correct}/{len(test_messages)} ({correct/len(test_messages)*100:.0f}%)")

if __name__ == "__main__":
    test_scam()
