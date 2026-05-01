"""
MEDUSA — Model Downloader
Downloads pre-built ONNX models for offline edge inference.
Run this once on a machine with internet, then copy models to Jetson.

Usage:
    python medusa/models/download_models.py
"""

import os
import sys
import hashlib
import urllib.request
from pathlib import Path
from tqdm import tqdm


MODELS_DIR = Path(__file__).parent


class DownloadProgress:
    def __init__(self, desc: str):
        self.pbar = None
        self.desc = desc

    def __call__(self, block_num, block_size, total_size):
        if self.pbar is None:
            self.pbar = tqdm(total=total_size, unit='B', unit_scale=True, desc=self.desc)
        downloaded = block_num * block_size
        if downloaded < total_size:
            self.pbar.update(block_size)
        else:
            self.pbar.close()


def export_distilbert_onnx():
    """
    Export a DistilBERT model to ONNX format for local use.
    This requires transformers + torch + onnx to be installed.
    The model is NOT fine-tuned on scam data yet — it's a base model.
    Fine-tune using training/train_scam_classifier.py for production use.
    """
    print("\n🔄 Exporting DistilBERT to ONNX (base model)...")
    print("   This requires ~2GB RAM and internet on first run.")
    print("   After export, the model is fully offline.\n")

    try:
        import torch
        from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
        import numpy as np

        model_name = "distilbert-base-uncased"
        out_path = str(MODELS_DIR / "scam_classifier.onnx")

        print(f"📥 Downloading {model_name} from HuggingFace...")
        tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        model = DistilBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=8,   # Number of scam categories
        )
        model.eval()

        # Dummy input for ONNX export
        dummy_text = "Your account has been blocked. Share OTP immediately."
        inputs = tokenizer(dummy_text, return_tensors="pt", max_length=128,
                           padding="max_length", truncation=True)

        print(f"\n📤 Exporting to ONNX: {out_path}")
        with torch.no_grad():
            torch.onnx.export(
                model,
                (inputs["input_ids"], inputs["attention_mask"]),
                out_path,
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids":      {0: "batch"},
                    "attention_mask": {0: "batch"},
                    "logits":         {0: "batch"},
                },
                opset_version=13,
                do_constant_folding=True,
            )

        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"✅ ONNX model exported: {out_path} ({size_mb:.1f}MB)")
        print("\n⚠️  NOTE: This is a BASE model (not fine-tuned on scam data).")
        print("   The rule engine in nlp_scam_detector.py handles classification.")
        print("   For production, fine-tune using training/train_scam_classifier.py")
        return True

    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("   Install: pip install torch transformers onnx")
        return False
    except Exception as e:
        print(f"❌ Export failed: {e}")
        return False


def quantize_onnx_model():
    """Quantize ONNX model to INT8 for faster Jetson inference."""
    source = MODELS_DIR / "scam_classifier.onnx"
    target = MODELS_DIR / "scam_classifier_int8.onnx"

    if not source.exists():
        print("❌ scam_classifier.onnx not found. Run export first.")
        return

    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        print(f"\n🔄 Quantizing to INT8 for faster edge inference...")
        quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)
        orig_mb = source.stat().st_size / (1024*1024)
        quant_mb = target.stat().st_size / (1024*1024)
        print(f"✅ Quantized model saved: {target}")
        print(f"   Original: {orig_mb:.1f}MB → INT8: {quant_mb:.1f}MB "
              f"({100*(1-quant_mb/orig_mb):.0f}% smaller)")
    except ImportError:
        print("❌ onnxruntime not installed: pip install onnxruntime")
    except Exception as e:
        print(f"❌ Quantization failed: {e}")


def verify_onnx_model():
    """Test ONNX model with a sample input."""
    model_path = MODELS_DIR / "scam_classifier.onnx"
    if not model_path.exists():
        # Try INT8 version
        model_path = MODELS_DIR / "scam_classifier_int8.onnx"
    if not model_path.exists():
        print("❌ No ONNX model found. Run export first.")
        return

    try:
        import onnxruntime as ort
        import numpy as np

        print(f"\n🧪 Verifying ONNX model: {model_path.name}")
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

        # Dummy input
        dummy_ids   = np.zeros((1, 128), dtype=np.int64)
        dummy_mask  = np.ones((1, 128), dtype=np.int64)
        outputs = session.run(None, {"input_ids": dummy_ids, "attention_mask": dummy_mask})
        logits = outputs[0]
        print(f"✅ Model OK — Output shape: {logits.shape}")
        print(f"   Providers: {session.get_providers()}")

        # Latency test
        import time
        runs = 20
        t0 = time.perf_counter()
        for _ in range(runs):
            session.run(None, {"input_ids": dummy_ids, "attention_mask": dummy_mask})
        t1 = time.perf_counter()
        avg_ms = (t1 - t0) / runs * 1000
        print(f"   Average inference latency: {avg_ms:.1f}ms ({runs} runs)")
        return True

    except ImportError:
        print("❌ onnxruntime not installed: pip install onnxruntime")
        return False
    except Exception as e:
        print(f"❌ Verification failed: {e}")
        return False


if __name__ == "__main__":
    print("╔══════════════════════════════════════════════╗")
    print("║   MEDUSA Model Manager                       ║")
    print("╚══════════════════════════════════════════════╝\n")
    print("Select action:")
    print("  1. Export DistilBERT base model to ONNX")
    print("  2. Quantize ONNX model to INT8 (smaller, faster for Jetson)")
    print("  3. Verify ONNX model")
    print("  4. Do all (export → quantize → verify)")
    print("  5. Exit")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        export_distilbert_onnx()
    elif choice == "2":
        quantize_onnx_model()
    elif choice == "3":
        verify_onnx_model()
    elif choice == "4":
        if export_distilbert_onnx():
            quantize_onnx_model()
            verify_onnx_model()
    elif choice == "5":
        sys.exit(0)
    else:
        print("Invalid choice")
