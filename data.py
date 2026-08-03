import os
import re
import torch
from config import batch_size, block_size
from datasets import load_dataset

if os.path.exists('input.txt'):
    with open('input.txt', 'r', encoding='utf-8') as f:
        text = f.read()
else:
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    train_texts = dataset['train']['text']
    text = "".join(train_texts)
    text = re.sub(r'[^\x20-\x7E\n]', '', text)
    with open('input.txt', 'w', encoding='utf-8') as f:
        f.write(text)

# Character-level encoding
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join([itos[i] for i in l])

# Lazy-loaded training data tensors
_data = None
_train = None
_test = None

def load_data_tensors():
    global _data, _train, _test
    if _data is None:
        lut = torch.zeros(256, dtype=torch.long)
        for ch, i in stoi.items():
            if ord(ch) < 256:
                lut[ord(ch)] = i

        text_bytes = torch.frombuffer(text.encode('utf-8'), dtype=torch.uint8)
        _data = lut[text_bytes.long()]
        n = int(0.9 * len(_data))
        _train = _data[:n]
        _test = _data[n:]
    return _train, _test

# Batch extraction
torch.manual_seed(22232)

def get_batch(split):
    train, test = load_data_tensors()
    data_split = train if split == 'train' else test
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i:i + block_size] for i in ix])
    y = torch.stack([data_split[i + 1:i + block_size + 1] for i in ix])
    return x, y
