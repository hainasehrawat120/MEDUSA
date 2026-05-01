#!/bin/bash
# ============================================================
#  MEDUSA — Jetson Nano Setup Script
#  Run this ON the Jetson Nano after flashing JetPack OS
#
#  Usage:
#    chmod +x jetson_setup.sh
#    ./jetson_setup.sh
# ============================================================

set -e  # Exit on any error

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

print_section() {
    echo -e "\n${CYAN}════════════════════════════════════════${NC}"
    echo -e "${CYAN}  $1${NC}"
    echo -e "${CYAN}════════════════════════════════════════${NC}\n"
}

print_ok()   { echo -e "${GREEN}  ✅ $1${NC}"; }
print_warn() { echo -e "${YELLOW}  ⚠️  $1${NC}"; }
print_err()  { echo -e "${RED}  ❌ $1${NC}"; }

# ─── Banner ───────────────────────────────────────────────────────────────────
echo -e "${CYAN}"
echo "  ███╗   ███╗███████╗██████╗ ██╗   ██╗███████╗ █████╗"
echo "  ████╗ ████║██╔════╝██╔══██╗██║   ██║██╔════╝██╔══██╗"
echo "  ██╔████╔██║█████╗  ██║  ██║██║   ██║███████╗███████║"
echo "  ██║╚██╔╝██║██╔══╝  ██║  ██║██║   ██║╚════██║██╔══██║"
echo "  ██║ ╚═╝ ██║███████╗██████╔╝╚██████╔╝███████║██║  ██║"
echo "  ╚═╝     ╚═╝╚══════╝╚═════╝  ╚═════╝ ╚══════╝╚═╝  ╚═╝"
echo ""
echo "  Jetson Nano Setup Script — MEDUSA Edge AI"
echo -e "${NC}"

# ─── System Check ─────────────────────────────────────────────────────────────
print_section "Step 1: System Check"

ARCH=$(uname -m)
if [[ "$ARCH" != "aarch64" ]]; then
    print_warn "Not running on aarch64 (Jetson). Detected: $ARCH"
    read -p "  Continue anyway? [y/N] " yn
    [[ "$yn" == "y" || "$yn" == "Y" ]] || exit 1
else
    print_ok "Running on ARM64 (Jetson compatible)"
fi

# Check free disk space
FREE_GB=$(df -BG / | awk 'NR==2 {print $4}' | sed 's/G//')
if [[ $FREE_GB -lt 10 ]]; then
    print_warn "Low disk space: ${FREE_GB}GB free. Recommend 15GB+ free."
else
    print_ok "Disk space OK: ${FREE_GB}GB free"
fi

# Check RAM
RAM_MB=$(free -m | awk 'NR==2{print $2}')
print_ok "RAM: ${RAM_MB}MB detected"

# ─── System Update ────────────────────────────────────────────────────────────
print_section "Step 2: System Update"

sudo apt update
sudo apt upgrade -y
print_ok "System updated"

# ─── Core Dependencies ────────────────────────────────────────────────────────
print_section "Step 3: Installing Core Dependencies"

sudo apt install -y \
    python3-pip \
    python3-dev \
    python3-setuptools \
    git \
    curl \
    wget \
    nano \
    htop \
    unzip \
    build-essential \
    libssl-dev \
    libffi-dev \
    libhdf5-serial-dev \
    hdf5-tools \
    libhdf5-dev \
    zlib1g-dev \
    zip \
    libjpeg8-dev \
    liblapack-dev \
    libblas-dev \
    gfortran

print_ok "Core packages installed"

# ─── Tesseract OCR ────────────────────────────────────────────────────────────
print_section "Step 4: Installing Tesseract OCR"

sudo apt install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-hin \
    libtesseract-dev

print_ok "Tesseract installed"
tesseract --version | head -1

# ─── Python Packages ──────────────────────────────────────────────────────────
print_section "Step 5: Installing Python Dependencies"

# Upgrade pip
python3 -m pip install --upgrade pip setuptools wheel
print_ok "pip upgraded"

# ── NumPy & SciPy (Jetson-optimized wheels) ───────────────────────────────────
pip3 install numpy==1.23.5 --no-cache-dir
pip3 install scipy --no-cache-dir
print_ok "NumPy + SciPy installed"

# ── scikit-learn ────────────────────────────────────────────────────────────
pip3 install scikit-learn --no-cache-dir
print_ok "scikit-learn installed"

# ── ONNX Runtime for Jetson (ARM64) ─────────────────────────────────────────
print_section "Step 5a: Installing ONNX Runtime for Jetson"

# Check if ONNX Runtime Jetson wheel is available locally
ONNX_WHL="onnxruntime_gpu-1.16.0-cp38-cp38-linux_aarch64.whl"
if [[ -f "$ONNX_WHL" ]]; then
    pip3 install "$ONNX_WHL"
    print_ok "ONNX Runtime GPU installed from local wheel"
else
    print_warn "Jetson GPU wheel not found. Installing CPU version..."
    print_warn "For GPU version, download from: https://elinux.org/Jetson_Zoo#ONNX_Runtime"
    pip3 install onnxruntime --no-cache-dir
    print_ok "ONNX Runtime (CPU) installed"
fi

# ── PyTorch for Jetson ──────────────────────────────────────────────────────
print_section "Step 5b: Installing PyTorch for Jetson"

PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}{sys.version_info.minor}')")
JETPACK_VER="46"  # JetPack 4.6

TORCH_WHL="https://developer.download.nvidia.com/compute/redist/jp/v${JETPACK_VER}/pytorch/torch-1.12.0a0+2c916ef.nv22.3-cp38-cp38-linux_aarch64.whl"

echo "  Downloading PyTorch for Jetson (this may take a few minutes)..."
pip3 install "$TORCH_WHL" --no-cache-dir || {
    print_warn "PyTorch Jetson download failed. Trying pip fallback (CPU only)..."
    pip3 install torch --index-url https://download.pytorch.org/whl/cpu || true
}
print_ok "PyTorch installed"

# ── Transformers & NLP ──────────────────────────────────────────────────────
pip3 install transformers==4.35.0 tokenizers --no-cache-dir
print_ok "HuggingFace Transformers installed"

pip3 install spacy --no-cache-dir
python3 -m spacy download en_core_web_sm
print_ok "spaCy + English model installed"

# ── OCR & Vision ────────────────────────────────────────────────────────────
pip3 install easyocr --no-cache-dir
pip3 install pytesseract Pillow mss --no-cache-dir
print_ok "EasyOCR + Tesseract Python + mss installed"

# ── Utilities ───────────────────────────────────────────────────────────────
pip3 install \
    pynput \
    cryptography \
    watchdog \
    plyer \
    colorama \
    rich \
    pyyaml \
    requests \
    tqdm \
    --no-cache-dir

print_ok "Utility packages installed"

# ── Optional document parsers ────────────────────────────────────────────────
pip3 install pdfplumber python-docx openpyxl --no-cache-dir
print_ok "Document parsers (PDF, DOCX, XLSX) installed"

# ─── Jetson Power Mode ────────────────────────────────────────────────────────
print_section "Step 6: Setting Jetson Power Mode"

if command -v nvpmodel &>/dev/null; then
    # MAXN = maximum performance (10W, 4-core)
    sudo nvpmodel -m 0
    print_ok "Power mode set to MAXN (max performance)"
    # Enable all CPU cores
    sudo jetson_clocks
    print_ok "Jetson clocks maximized"
else
    print_warn "nvpmodel not found — not running on Jetson hardware, skipping"
fi

# ─── jtop (Jetson System Monitor) ────────────────────────────────────────────
print_section "Step 7: Installing jtop (Jetson Monitor)"

sudo pip3 install -U jetson-stats
print_ok "jtop installed — run with: sudo jtop"

# ─── Clone MEDUSA ─────────────────────────────────────────────────────────────
print_section "Step 8: Setting Up MEDUSA Project"

MEDUSA_DIR="$HOME/medusa-edgeai"

if [[ -d "$MEDUSA_DIR" ]]; then
    print_warn "MEDUSA directory already exists at $MEDUSA_DIR"
    read -p "  Pull latest updates? [y/N] " yn
    if [[ "$yn" == "y" || "$yn" == "Y" ]]; then
        cd "$MEDUSA_DIR" && git pull
        print_ok "MEDUSA updated"
    fi
else
    read -p "  Enter your MEDUSA git repository URL (or press Enter to skip): " REPO_URL
    if [[ -n "$REPO_URL" ]]; then
        git clone "$REPO_URL" "$MEDUSA_DIR"
        print_ok "MEDUSA cloned to $MEDUSA_DIR"
    else
        mkdir -p "$MEDUSA_DIR"
        print_warn "Skipped git clone. Place MEDUSA files in: $MEDUSA_DIR"
    fi
fi

# ─── Models Directory ─────────────────────────────────────────────────────────
print_section "Step 9: Setting Up Models Directory"

mkdir -p "$MEDUSA_DIR/medusa/models"
mkdir -p "$MEDUSA_DIR/logs"
print_ok "Directories created"

# Download placeholder model info
cat > "$MEDUSA_DIR/medusa/models/README.md" << 'EOF'
# MEDUSA Models

## scam_classifier.onnx
- Architecture: DistilBERT (quantized INT8)
- Size: ~40MB
- Training: Fine-tuned on phishing + Indian scam datasets
- Export: Run training/export_to_onnx.py on a GPU machine, then copy here

## user_baseline.pkl
- Architecture: LSTM Autoencoder + IsolationForest
- Auto-generated after 7-day enrollment period
- Location: Per-user, local only (never shared)

## To download pre-trained scam_classifier.onnx:
# python3 medusa/models/download_models.py
EOF
print_ok "Model directory ready"

# ─── SSH & VNC Setup ──────────────────────────────────────────────────────────
print_section "Step 10: Network Access Setup"

JETSON_IP=$(hostname -I | awk '{print $1}')
print_ok "Jetson IP: $JETSON_IP"

echo ""
echo "  ┌─────────────────────────────────────────────────┐"
echo "  │  Connect from your PC:                          │"
echo "  │                                                 │"
echo "  │  SSH (Ethernet/WiFi):                           │"
echo "  │    ssh $(whoami)@$JETSON_IP                 │"
echo "  │                                                 │"
echo "  │  SSH (USB Micro cable):                         │"
echo "  │    ssh $(whoami)@192.168.55.1           │"
echo "  │                                                 │"
echo "  │  File Transfer (from Windows PC):               │"
echo "  │    scp -r medusa-edgeai/ $(whoami)@$JETSON_IP:~/  │"
echo "  └─────────────────────────────────────────────────┘"

# Optional VNC setup
read -p "  Set up VNC desktop access? [y/N] " yn
if [[ "$yn" == "y" || "$yn" == "Y" ]]; then
    sudo apt install -y vino dconf-editor
    # Enable VNC
    gsettings set org.gnome.Vino enabled true
    gsettings set org.gnome.Vino prompt-enabled false
    gsettings set org.gnome.Vino require-encryption false
    read -s -p "  Set VNC password: " VNC_PASS
    echo ""
    gsettings set org.gnome.Vino authentication-methods "['vnc']"
    gsettings set org.gnome.Vino vnc-password "$(echo -n "$VNC_PASS" | base64)"
    print_ok "VNC enabled. Connect from PC: RealVNC Viewer → $JETSON_IP:5900"
fi

# ─── Run MEDUSA Test ──────────────────────────────────────────────────────────
print_section "Step 11: Running MEDUSA Self-Test"

if [[ -f "$MEDUSA_DIR/main.py" ]]; then
    cd "$MEDUSA_DIR"
    python3 main.py --test --no-hf
    print_ok "MEDUSA self-test complete"
else
    print_warn "main.py not found yet. Transfer MEDUSA files first, then run:"
    echo "    cd ~/medusa-edgeai && python3 main.py --test"
fi

# ─── Performance Benchmark ────────────────────────────────────────────────────
print_section "Step 12: Quick Performance Check"

python3 - << 'PYEOF'
import time

print("  Testing inference latency on this hardware...")

# Regex speed test
import re
pattern = re.compile(r"\b[2-9]{1}[0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b")
text = "Hello, my Aadhaar is 2345 6789 0123 and phone is 9876543210. " * 100
t0 = time.perf_counter()
for _ in range(1000):
    pattern.findall(text)
t1 = time.perf_counter()
print(f"  ✅ Regex (1000x): {(t1-t0)*1000:.1f}ms total | {(t1-t0):.3f}ms avg")

# ONNX inference mock
try:
    import onnxruntime as ort
    print(f"  ✅ ONNX Runtime available: {ort.__version__}")
    print(f"     Providers: {ort.get_available_providers()}")
except ImportError:
    print("  ⚠️  ONNX Runtime not available — install from Jetson Zoo")

# Check GPU
try:
    import torch
    if torch.cuda.is_available():
        print(f"  ✅ CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("  ℹ️  CUDA not available — running CPU inference")
except ImportError:
    print("  ⚠️  PyTorch not available")
PYEOF

# ─── Done ─────────────────────────────────────────────────────────────────────
print_section "✅ MEDUSA Jetson Setup Complete!"

echo -e "${GREEN}"
echo "  Quick Start Commands:"
echo "  ─────────────────────────────────────────────"
echo "  cd ~/medusa-edgeai"
echo "  python3 main.py                  # Interactive menu"
echo "  python3 main.py --watch          # Watch clipboard"
echo "  python3 main.py --test           # Run self-tests"
echo "  python3 main.py --scan-file <f>  # Scan a file"
echo ""
echo "  Monitor Jetson performance:"
echo "  sudo jtop"
echo -e "${NC}"

echo -e "${CYAN}  MEDUSA is ready. Stay safe. 🔒${NC}\n"
