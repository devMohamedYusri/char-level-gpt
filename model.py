import torch
import torch.nn as nn
from torch.nn import functional as F
from layers import *
from config import *
from data import get_batch,chars,vocab_size
device="cuda" if torch.cuda.is_available() else 'cpu'

class GPTLanguageModel(nn.Module):
  def __init__(self,vocab_size):
    super().__init__()
    self.token_embedding_table=nn.Embedding(vocab_size,n_emb)
    self.pos_embedding=nn.Embedding(block_size,n_emb)
    self.blocks = nn.Sequential(*[Block(n_emb, n_head=n_head) for _ in range(n_layer)])
    self.norm=nn.LayerNorm(n_emb)
    self.lm_head=nn.Linear(n_emb,vocab_size)

  def forward(self,idx,targets=None):
    B,T=idx.shape
    pos=torch.arange(T,device=idx.device)
    tok_emb=self.token_embedding_table(idx)
    pos_emb=self.pos_embedding(pos)
    x=tok_emb+pos_emb
    x=self.blocks(x) 
    logits=self.lm_head(x)
    if targets is None:
      loss=None
    else:
      B,T,C=logits.shape
      logits=logits.view(B*T,C)
      targets=targets.view(B*T)
      loss=F.cross_entropy(logits,targets)
    return logits,loss

  def generate(self,idx,max_new_tokens):
    for _ in range(max_new_tokens):
      idx_cond = idx[:, -block_size:]
      logits,loss=self(idx_cond)
      logits=logits[:,-1,:]
      probs=F.softmax(logits,dim=-1)
      idx_next=torch.multinomial(probs,num_samples=1)
      idx=torch.cat((idx,idx_next),dim=1)
    return idx

model=GPTLanguageModel(len(chars))
model=model.to(device)
# Re-initialize optimizer for the new model instance
optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)

# Test initialization
if __name__ == "__main__":
    xb, yb = get_batch('train')
    xb, yb = xb.to(device), yb.to(device)
    logits,loss=model(xb,yb)
    print(f"initial loss : {loss} logits : {logits.shape}")