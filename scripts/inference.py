import numpy as np
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def one_hot_encode(seq):
    mapping = {
        "A": [1,0,0,0],
        "C": [0,1,0,0],
        "G": [0,0,1,0],
        "T": [0,0,0,1]
    }
    return np.array([mapping.get(b, [0,0,0,0]) for b in seq], dtype=np.float32)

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

def load_model(model_path="../results/minibasenji_model.pt"):
    model = MiniBasenji().to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model

def predict_expression(model, sequence):
    seq = one_hot_encode(sequence)
    seq = torch.tensor(seq).permute(1, 0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(seq).cpu().item()

    return float(pred)