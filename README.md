# Character-Level GPT (Generative Pre-trained Transformer)

A light-weight, clean, and extensible implementation of a **Character-Level Generative Pre-trained Transformer (GPT)** built from scratch using **PyTorch**, complete with data pre-processing, training scripts, checkpoint loading, text generation, and a **FastAPI** REST endpoint for model serving.

---

## 🚀 Features

- **Built from Scratch in PyTorch**: Includes custom implementations of Multi-Head Self-Attention, Feed-Forward Neural Networks, Transformer Blocks, Layer Normalization, and Token/Positional Embeddings.
- **Efficient Data Pipeline**: Fast character-level tokenizer with automatic dataset downloading (falls back to `Salesforce/wikitext-103-raw-v1` if local `input.txt` is missing).
- **Flexible Hyperparameter Configuration**: Easily configure embedding dimensions, layer counts, context window size, learning rate, and dropout in `config.py`.
- **Text Generation**: Inference module with context prompt encoding, temperature-controlled sampling, and automatic checkpoint detection.
- **REST API Serving**: Simple deployment ready via FastAPI and Uvicorn (`/generate` endpoint).

---

## 🛠️ Repository Architecture

```text
├── layers/
│   ├── __init__.py
│   ├── Head.py                # Single causal self-attention head
│   ├── MultiHeadAttention.py  # Parallel multi-head attention module
│   ├── FeedForward.py         # Linear projection & GELU/ReLU block
│   └── Block.py               # Transformer block combining Attention & FeedForward
├── app.py                     # FastAPI REST server for text generation
├── config.py                  # Model hyperparameters and training configuration
├── data.py                    # Character tokenization, dataset loading, and batching
├── generate.py                # Text generation and checkpoint loading utilities
├── model.py                   # Main GPTLanguageModel module
├── train.py                   # Model training and validation loop
├── requirements.txt           # Project Python dependencies
└── .gitignore                 # Excluded files (checkpoints, pycache, data)
```

---

## ⚙️ Model Hyperparameters (`config.py`)

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `n_emb` | `384` | Embedding dimension size |
| `n_head` | `6` | Number of parallel attention heads |
| `n_layer` | `6` | Number of stacked Transformer blocks |
| `block_size` | `256` | Maximum context length (tokens) |
| `batch_size` | `64` | Training batch size |
| `lr` | `3e-4` | Learning rate for AdamW optimizer |
| `drop_out` | `0.2` | Dropout probability |
| `max_iter` | `10000` | Total training iterations |
| `eval_interval`| `500` | Evaluation checkpoint frequency |

---

## ⚡ Quick Start

### 1. Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/devMohamedYusri/char-level-gpt.git
cd char-level-gpt
pip install -r requirements.txt
```

### 2. Prepare Data & Train

Run the training script. If `input.txt` is not found locally, the script automatically downloads the `wikitext` dataset and initializes character vocabulary:

```bash
python train.py
```

### 3. Generate Text

Generate text using the latest trained model checkpoint:

```bash
python generate.py
```

---

## 🌐 Serving via FastAPI

Start the REST API server:

```bash
uvicorn app:app --reload
```

### Request Example (`POST /generate`)

Send a JSON payload to the `/generate` endpoint:

```json
{
  "prompt": "The discovery of",
  "max_tokens": 200
}
```

**cURL Request:**
```bash
curl -X POST "http://127.0.0.1:8000/generate" \
     -H "Content-Type: application/json" \
     -d '{"prompt": "The discovery of", "max_tokens": 200}'
```

**Response:**
```json
{
  "prompt": "The discovery of",
  "generated_text": "The discovery of new ancient elements across the galaxy..."
}
```

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
