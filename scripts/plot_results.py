import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import pearsonr

os.makedirs("../results", exist_ok=True)

preds = np.load("../results/preds.npy")
trues = np.load("../results/trues.npy")

mask = np.isfinite(preds) & np.isfinite(trues)
preds = preds[mask]
trues = trues[mask]

r, _ = pearsonr(trues, preds)

plt.figure(figsize=(6,6))
plt.scatter(trues, preds, alpha=0.3, s=10)
plt.xlabel("True Expression (normalized)")
plt.ylabel("Predicted Expression")
plt.title(f"Promoter → Expression (Pearson r = {r:.3f})")

min_v = min(trues.min(), preds.min())
max_v = max(trues.max(), preds.max())
plt.plot([min_v, max_v], [min_v, max_v], linestyle="--")

plt.tight_layout()
plt.savefig("../results/prediction_scatter.png", dpi=300)
plt.show()

print(f"Saved plot. Pearson r = {r:.4f}")