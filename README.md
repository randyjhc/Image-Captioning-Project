# Image-Captioning-Proejct

PyTorch implementations of image captioning models trained on the Flickr8k/Flickr30k datasets. Two architectures are supported: a **ViT + Transformer decoder** and a **CNN-LSTM** model.

## Prerequisites

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/getting-started/installation/) - Fast Python package installer and resolver
- pre-commit - Git hook scripts for identifying simple issues before submission

## Usage

### Installing Packages

Install all development dependencies using uv:

```bash
uv sync
source .venv/bin/activate
```

This will install all dependencies and activate the virtual environment.


## Dataset Setup

### Downloading the Flickr8k / Flickr30k Dataset

This project uses the Flickr8k/Flickr30k dataset, which contains 8k/30k images with 5 captions each.

#### 1. Set Up Kaggle API Credentials

Before downloading the dataset, you need to configure your Kaggle API credentials:

1. Go to [https://www.kaggle.com/settings/account](https://www.kaggle.com/settings/account)
2. Scroll to the "API" section and click "Create New API Token"
3. This will automatically download a `kaggle.json` file to your Downloads folder
4. Move the downloaded file to the correct location:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

#### 2. Download the Dataset

Run the download script:

```bash
./scripts/download_flickr.sh [8k|30k]
```

The dataset will be downloaded and extracted to `data/datasets/flickr8k/` or `data/datasets/flickr30k/`.

## Training and Generation

A single CLI entry point handles both architectures and both modes:

```bash
python image_caption.py [cnn|vit] [train|gen] [--config CONFIG]
```

The `--config` flag accepts a path to a JSON file that overrides any default hyperparameter. Omit it to use defaults.

### CNN-LSTM

```bash
# Training
python image_caption.py cnn train --config configs/cnn_config

# Generating captions
python image_caption.py cnn gen --config configs/cnn_config
```

### ViT + Transformer Decoder

```bash
# Training
python image_caption.py vit train --config configs/vit_config

# Generating captions
python image_caption.py vit gen --config configs/vit_config
```


### Config Customization

Configs are JSON files that override default hyperparameters. For example:

```json
{
  "batch_size": 64,
  "num_epochs": 50,
  "lr": 2.6e-4,
  "vit_model_name": "vit_large_patch16_224",
  "freeze_encoder": true,
  "data_root": "data/datasets/flickr30k",
  "checkpoint_dir": "checkpoints/vit",
  "image_paths": ["path/to/image1.jpg", "path/to/image2.jpg"]
}
```

Unknown keys are ignored, so you only need to include the values you want to change.

## Evaluation

Evaluate a trained model on the held-out test split using BLEU-1 through BLEU-4, ROUGE-L, and CIDEr metrics. The test split uses the same seed as training (seed=42), so there is no overlap with training data.

```bash
# Evaluate a ViT model
python evaluate.py vit \
  --checkpoint checkpoints/vit/best.pt \
  --data-root data/datasets/flickr8k \
  --batch-size 64 \
  --max-len 34 \
  --num-workers 0 \
  --device cuda \
  --seed 42

# Evaluate a CNN-LSTM model
python evaluate.py cnn \
  --checkpoint checkpoints/cnn_lstm/best.pt \
  --data-root data/datasets/flickr8k \
  --batch-size 64 \
  --max-len 34 \
  --num-workers 0 \
  --device cuda \
  --seed 42
```

See `scripts/run_eval.sh` for additional examples, including cross-dataset evaluation.

## Project Structure

```
image_caption.py          # CLI entry point
evaluate.py               # evaluation script
utils.py                  # shared utilities

data/                     # data pipeline
├── flickr_dataset.py     # main dataset class
├── dataloader.py         # dataloader and splitting
├── image/
│   ├── image_utils.py    # image-related preprocessing
│   └── transforms.py     # image-related transforms: clipping, resizing, etc
└── text/
    └── vocabulary.py     # vocabulary and tokenizer

model_vit/                # ViT image captioning model
├── builder.py            # build_model_from_config()
├── decoder.py            # CaptionDecoder (transformer decoder)
├── generator.py          # greedy caption generation
├── model.py              # combined encoder + decoder
└── vit_encoder.py        # pretrained ViT backbone

model_cnn_lstm/           # CNN-LSTM image captioning model
├── cnn_encoder.py        # pretrained ResNet backbone
├── lstm_decoder.py       # LSTM decoder
└── model.py              # combined encoder + decoder

train_vit/                # ViT training
├── config.py             # all hyperparameters
└── trainer.py            # full training loop

train_cnn/                # CNN-LSTM training
├── config.py             # all hyperparameters
└── trainer.py            # full training loop

configs/                  # JSON config files
scripts/                  # Helper scripts (download, evaluate)
```
