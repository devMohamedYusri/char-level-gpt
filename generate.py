import os
import glob
import torch
from model import GPTLanguageModel
from data import encode, decode, vocab_size

device = "cuda" if torch.cuda.is_available() else "cpu"

def get_latest_checkpoint(checkpoints_dir="checkpoints"):
    files = glob.glob(os.path.join(checkpoints_dir, "*.pth"))
    if not files:
        raise FileNotFoundError("No .pth checkpoint files found in checkpoints directory.")
    return max(files, key=os.path.getmtime)

def load_model(checkpoint_path=None):
    if checkpoint_path is None:
        checkpoint_path = get_latest_checkpoint()
    
    model = GPTLanguageModel(vocab_size)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def generate_text(prompt="", max_new_tokens=200, checkpoint_path=None):
    model = load_model(checkpoint_path)
    
    if prompt:
        context_tokens = encode(prompt)
        idx = torch.tensor([context_tokens], dtype=torch.long, device=device)
    else:
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    
    with torch.no_grad():
        generated_tokens = model.generate(idx, max_new_tokens=max_new_tokens)[0].tolist()
        
    return decode(generated_tokens)

generate = generate_text
