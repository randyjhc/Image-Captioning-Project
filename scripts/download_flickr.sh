#!/bin/bash

# Download Flickr8k or Flickr30k dataset from Kaggle.
# Usage: ./download_flickr.sh <8k|30k>

set -e

DATASET="${1:-}"
if [[ "$DATASET" != "8k" && "$DATASET" != "30k" ]]; then
    echo "Usage: $0 <8k|30k>"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

if [[ "$DATASET" == "8k" ]]; then
    DATASET_NAME="adityajn105/flickr8k"
    TARGET_DIR="data/datasets/flickr8k"
else
    DATASET_NAME="eeshawn/flickr30k"
    TARGET_DIR="data/datasets/flickr30k"
fi

# Check kaggle CLI
if ! command -v kaggle &> /dev/null; then
    echo "Error: Kaggle CLI not found. Install with: uv pip install kaggle"
    exit 1
fi

# Check credentials
KAGGLE_JSON="$HOME/.kaggle/kaggle.json"
if [ ! -f "$KAGGLE_JSON" ]; then
    echo "Error: Kaggle credentials not found at $KAGGLE_JSON"
    echo "See https://www.kaggle.com/settings/account to create an API key."
    exit 1
fi

# Fix permissions if needed
PERMS=$(stat -c "%a" "$KAGGLE_JSON" 2>/dev/null || stat -f "%Lp" "$KAGGLE_JSON" 2>/dev/null)
if [ "$PERMS" != "600" ]; then
    chmod 600 "$KAGGLE_JSON"
fi

cd "$PROJECT_ROOT"
mkdir -p "$TARGET_DIR"

# Prompt before overwriting existing data
if [ -d "$TARGET_DIR" ] && [ "$(ls -A $TARGET_DIR)" ]; then
    echo "Warning: $TARGET_DIR is not empty."
    ls -lh "$TARGET_DIR"
    read -p "Re-download and overwrite? (y/N): " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Skipping download."
        exit 0
    fi
    rm -rf "$TARGET_DIR"/*
fi

echo "Downloading $DATASET_NAME to $TARGET_DIR..."
kaggle datasets download -d "$DATASET_NAME" -p "$TARGET_DIR" --unzip
echo "Download complete."

# flickr30k: flatten double-nested image directory and rename to Images/
if [[ "$DATASET" == "30k" ]]; then
    IMAGE_SRC="$TARGET_DIR/flickr30k_images"
    if [ -d "$IMAGE_SRC/flickr30k_images" ]; then
        mv "$IMAGE_SRC/flickr30k_images" "$TARGET_DIR/flickr30k_images_tmp"
        rm -rf "$IMAGE_SRC"
        mv "$TARGET_DIR/flickr30k_images_tmp" "$IMAGE_SRC"
    fi
    if [ -d "$IMAGE_SRC" ] && [ ! -d "$TARGET_DIR/Images" ]; then
        mv "$IMAGE_SRC" "$TARGET_DIR/Images"
    fi
fi

echo ""
echo "Downloaded files:"
ls -lh "$TARGET_DIR"
echo ""
echo "Dataset ready at: $TARGET_DIR"
echo "Set \"data_root\": \"$TARGET_DIR\" in your JSON config."
