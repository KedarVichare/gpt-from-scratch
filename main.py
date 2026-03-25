with open("shakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("Dataset length:", len(text))
print(text[:500])
chars = sorted(list(set(text)))
vocab_size = len(chars)

char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

print("Vocabulary Size:", vocab_size)
import torch

data = torch.tensor([char_to_idx[c] for c in text], dtype=torch.long)

print("Encoded data shape:", data.shape)
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

class ShakespeareDataset(Dataset):
    def __init__(self, data, seq_length):
        self.data = data
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data) - self.seq_length

    def __getitem__(self, idx):
        x = self.data[idx:idx+self.seq_length]
        y = self.data[idx+1:idx+self.seq_length+1]
        return x, y
seq_length = 128

dataset = ShakespeareDataset(data, seq_length)

print("Training samples:", len(dataset))
def decode(tokens):
    return ''.join([idx_to_char[int(t)] for t in tokens])

x1, y1 = dataset[0]
x2, y2 = dataset[1]

print("Example 1 Input:")
print(decode(x1))
print("Example 1 Output:")
print(decode(y1))


print("Example 2 Input:")
print(decode(x2))
print("Example 2 Output:")
print(decode(y2))
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadMaskedSelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = att @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        out = self.dropout(out)
        return out
class DecoderBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.attn = MultiHeadMaskedSelfAttention(hidden_dim, num_heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, seq_length, hidden_dim=128, num_heads=4, num_layers=2, ff_mult=4, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.pos_emb = nn.Embedding(seq_length, hidden_dim)
        self.drop = nn.Dropout(dropout)

        ff_dim = ff_mult * hidden_dim
        self.blocks = nn.ModuleList([
            DecoderBlock(hidden_dim, num_heads, ff_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
def count_params(model):
    return sum(p.numel() for p in model.parameters())

hidden_dim = 128
num_heads = 4
num_layers = 2
seq_length = 128

model = MiniGPT(vocab_size=vocab_size, seq_length=seq_length, hidden_dim=hidden_dim, num_heads=num_heads, num_layers=num_layers)

print("Model Parameter Count:", count_params(model))
print("Embedding Size (Hidden Dim):", model.hidden_dim)
print("Attention Heads:", model.num_heads)
print("Transformer Layers:", model.num_layers)
from torch.utils.data import random_split, DataLoader
import math
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

batch_size = 32

n = len(dataset)
train_size = int(0.9 * n)
val_size = n - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

print("Number of Training Samples:", len(train_ds))
print("Number of Validation Samples:", len(val_ds))
print("Computation Device:", device)
import torch.nn.functional as F
import torch.optim as optim


epochs = 8
lr = 3e-4

optimizer = optim.Adam(model.parameters(), lr=lr)

train_losses = []
val_losses = []

for epoch in range(1, epochs + 1):
    model.train()
    total_train_loss = 0.0
    steps = 0

    for xb, yb in train_loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        _, loss = model(xb, yb)
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()
        steps += 1

    avg_train_loss = total_train_loss / steps
    train_losses.append(avg_train_loss)

    model.eval()
    total_val_loss = 0.0
    vsteps = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            _, loss = model(xb, yb)
            total_val_loss += loss.item()
            vsteps += 1

    avg_val_loss = total_val_loss / vsteps
    val_losses.append(avg_val_loss)

    print(f"Epoch {epoch}/{epochs} | Avg. Training Loss: {avg_train_loss:.4f} | Avg. Validation Loss: {avg_val_loss:.4f}")
plt.figure()
plt.plot(range(1, epochs + 1), train_losses, marker="o")
plt.xlabel("Epoch Index")
plt.ylabel("Loss (Train)")
plt.title("Training Loss Curve")
plt.show()
def encode(s):
    return torch.tensor([char_to_idx[c] for c in s], dtype=torch.long)

def decode(tokens):
    return "".join(idx_to_char[int(t)] for t in tokens)

@torch.no_grad()
def get_next_logits(model, idx):
    logits, _ = model(idx)
    return logits[:, -1, :]
@torch.no_grad()
def generate_text_top_k_sampling(model, prompt, k=20, temperature=1.0, max_tokens=400):
    model.eval()
    input_ids = encode(prompt).unsqueeze(0).to(device)

    for _ in range(max_tokens):
        logits = get_next_logits(model, input_ids) / temperature

        top_values, top_indices = torch.topk(logits, k, dim=-1)
        probabilities = F.softmax(top_values, dim=-1)
        sampled_index = torch.multinomial(probabilities, num_samples=1)
        next_token = top_indices.gather(-1, sampled_index)

        input_ids = torch.cat([input_ids, next_token], dim=1)

        if input_ids.size(1) >= model.seq_length:
            input_ids = input_ids[:, -model.seq_length:]

    return decode(input_ids[0].cpu())
top_k_values = [10, 40]

for k_val in top_k_values:
    print("\n" + "="*60 + "\n")
    print(f"Top-k Sampling (k = {k_val})")
    print(generate_text_top_k_sampling(model, "ROMEO:", k=k_val, temperature=1.0, max_tokens=400))
@torch.no_grad()
def generate_greedy_decode(model, start_text, max_tokens=400):
    model.eval()
    token_ids = encode(start_text).unsqueeze(0).to(device)

    for _ in range(max_tokens):
        logits = get_next_logits(model, token_ids)
        next_token_id = torch.argmax(logits, dim=-1, keepdim=True)
        token_ids = torch.cat([token_ids, next_token_id], dim=1)

        if token_ids.size(1) >= model.seq_length:
            token_ids = token_ids[:, -model.seq_length:]

    return decode(token_ids[0].cpu())
print(generate_greedy_decode(model, "ROMEO:", max_tokens=400))
@torch.no_grad()
def generate_with_temperature_sampling(model, start_text, temp=1.0, max_tokens=400):
    model.eval()
    token_ids = encode(start_text).unsqueeze(0).to(device)

    for _ in range(max_tokens):
        logits = get_next_logits(model, token_ids)
        probabilities = F.softmax(logits / temp, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        token_ids = torch.cat([token_ids, next_token], dim=1)

        if token_ids.size(1) >= model.seq_length:
            token_ids = token_ids[:, -model.seq_length:]

    return decode(token_ids[0].cpu())
temp_values = [0.6, 1.0, 1.3]

for temp in temp_values:
    print("\n" + "-"*60 + "\n")
    print(f"Temperature Setting: {temp}")
    print(generate_with_temperature_sampling(
        model,
        "ROMEO:",
        temp=temp,
        max_tokens=400
    ))

