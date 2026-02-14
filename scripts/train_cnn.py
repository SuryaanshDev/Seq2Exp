import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

def one_hot_encode(seq):
    mapping = {
        "A": [1,0,0,0],
        "C": [0,1,0,0],
        "G": [0,0,1,0],
        "T": [0,0,0,1]
    }
    return np.array([mapping.get(b, [0,0,0,0]) for b in seq], dtype=np.float32)

def reverse_complement_onehot(x):
    x = x[::-1]
    return x[:, [3,2,1,0]]

class PromoterDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.sequences = df["sequence"].values

        targets = df["expression"].values.astype(np.float32)
        self.mean = targets.mean()
        self.std = targets.std() + 1e-8
        self.targets = (targets - self.mean) / self.std

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        seq = one_hot_encode(self.sequences[idx])

        if np.random.rand() < 0.5:
            seq = reverse_complement_onehot(seq)

        seq = torch.tensor(seq).permute(1, 0)
        y = torch.tensor(self.targets[idx])
        return seq, y

class DilatedBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, 3,
                      padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 1),
            nn.GroupNorm(8, channels)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))

class MiniBasenji(nn.Module):
    def __init__(self):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(4, 128, 8, padding=3),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(128, 256, 8, padding=3),
            nn.GroupNorm(8, 256),
            nn.ReLU(),
            nn.MaxPool1d(4),
        )

        self.dilated = nn.Sequential(
            DilatedBlock(256, 1),
            DilatedBlock(256, 2),
            DilatedBlock(256, 4),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.dilated(x)
        x = self.pool(x)
        x = self.head(x)
        return x.squeeze()

print("Loading dataset...")
dataset = PromoterDataset("../data/promoter_expression_dataset.csv")

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

model = MiniBasenji().to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
loss_fn = nn.MSELoss()

EPOCHS = 25 

for epoch in range(EPOCHS):
    model.train()
    losses = []

    for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        x, y = x.to(DEVICE), y.to(DEVICE)

        pred = model(x)
        loss = loss_fn(pred, y)

        if torch.isnan(loss):
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss.item())

    print(f"\nEpoch {epoch+1} Train Loss: {np.mean(losses):.4f}")

model.eval()
preds, trues = [], []

with torch.no_grad():
    for x, y in val_loader:
        x = x.to(DEVICE)
        pred = model(x).cpu().numpy()
        preds.extend(pred)
        trues.extend(y.numpy())

preds = np.array(preds)
trues = np.array(trues)

mask = np.isfinite(preds) & np.isfinite(trues)
preds = preds[mask]
trues = trues[mask]

if len(preds) > 2:
    r, _ = pearsonr(trues, preds)
    r2 = r2_score(trues, preds)
    print("\nValidation Pearson r:", r)
    print("Validation R2:", r2)
else:
    print("\nNot enough valid predictions.")

np.save("../results/preds.npy", preds)
np.save("../results/trues.npy", trues)

torch.save(model.state_dict(), "../results/minibasenji_model.pt")