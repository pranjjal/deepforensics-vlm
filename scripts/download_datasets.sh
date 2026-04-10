#!/usr/bin/env bash
# ============================================================
# Dataset Download Script for DeepForensics-VLM
# ============================================================
# Run: bash scripts/download_datasets.sh
# ============================================================

set -e

DATA_DIR="${DATA_DIR:-/data}"
mkdir -p "$DATA_DIR"

echo "============================================================"
echo "DeepForensics-VLM Dataset Downloader"
echo "DATA_DIR = $DATA_DIR"
echo "============================================================"

# ----------------------------------------------------------
# 1. Celeb-DF v2 (freely available)
# ----------------------------------------------------------

echo ""
echo "[1/4] Celeb-DF v2"
echo "  → Download from: https://github.com/yuezunli/celeb-deepfakeforensics"
echo "  → Complete the Google Form to get the download link"
echo "  → Extract to: $DATA_DIR/Celeb-DF-v2/"
read -p "  Press Enter once Celeb-DF is downloaded and extracted..."

# ----------------------------------------------------------
# 2. FaceForensics++ (requires request)
# ----------------------------------------------------------

echo ""
echo "[2/4] FaceForensics++"
echo "  → Request from: https://github.com/ondyari/FaceForensics"
echo "  → Fill out the usage agreement to get download credentials"
echo "  → Once you have the script, run:"
echo "    python faceforensics_download_v4.py $DATA_DIR/FaceForensics++ -d all -c c23 -t videos"
read -p "  Press Enter once FaceForensics++ is downloaded..."

# ----------------------------------------------------------
# 3. DFDC (on Kaggle)
# ----------------------------------------------------------

echo ""
echo "[3/4] DFDC"
echo "  → Accept competition at: https://www.kaggle.com/c/deepfake-detection-challenge"
echo "  → Run: kaggle competitions download -c deepfake-detection-challenge -p $DATA_DIR/DFDC"
if command -v kaggle &> /dev/null; then
    read -p "  Download DFDC? (y/n) " choice
    if [[ "$choice" == "y" ]]; then
        mkdir -p "$DATA_DIR/DFDC"
        kaggle competitions download -c deepfake-detection-challenge -p "$DATA_DIR/DFDC"
        echo "Extracting DFDC... (this will take a while)"
        cd "$DATA_DIR/DFDC" && for f in *.zip; do unzip -q "$f" -d . && rm "$f"; done
    fi
else
    echo "  Kaggle CLI not available. Install with: pip install kaggle"
fi

# ----------------------------------------------------------
# 4. WildDeepfake
# ----------------------------------------------------------

echo ""
echo "[4/4] WildDeepfake"
WILD_DIR="$DATA_DIR/WildDeepfake"
mkdir -p "$WILD_DIR"

if command -v gdown &> /dev/null; then
    echo "  Downloading WildDeepfake from Google Drive..."
    # Official Google Drive link from: https://github.com/deepfakeinthewild/deepfake-in-the-wild
    gdown --fuzzy "https://drive.google.com/drive/folders/1KIo-HyMO0sIStGQZHCjFjGP7VBM_pN22" -O "$WILD_DIR" --folder || {
        echo "  gdown failed. Install with: pip install gdown"
        echo "  Then run: gdown --fuzzy <share-link> -O $WILD_DIR --folder"
    }
else
    echo "  gdown not available. Install with: pip install gdown"
    echo "  Then run: gdown --fuzzy <share-link> -O $WILD_DIR --folder"
fi

# ----------------------------------------------------------
# 5. GenImage (HuggingFace)
# ----------------------------------------------------------

echo ""
echo "[5/5] GenImage (Diffusion dataset)"
echo "  → Downloading from HuggingFace..."
if python -c "import datasets" &> /dev/null; then
    python -c "
from datasets import load_dataset
ds = load_dataset('ImageNet-E/GenImage', split='train', trust_remote_code=True)
ds.save_to_disk('$DATA_DIR/GenImage')
print('GenImage saved.')
" || echo "  Failed. Try manually: huggingface-cli download GenImage-Dataset/GenImage"
else
    echo "  HuggingFace datasets not available. pip install datasets"
fi

echo ""
echo "============================================================"
echo "Dataset download complete!"
echo "Update configs/data.yaml with your paths."
echo "============================================================"
