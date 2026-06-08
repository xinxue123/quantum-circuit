#!/usr/bin/env python3
"""Train a supervised readout of the heterogeneous graph's operator features to
predict operator importance (replacing the failed PPO policy). Pairwise ranking
loss (order is what matters for selection). Saves model + feature scaler."""
import sys, pickle, argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

class Readout(nn.Module):
    def __init__(self, d=9, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--pairs", type=int, default=200)
    a = ap.parse_args()
    data = []
    for dpath in a.data.split(","):
        data += pickle.load(open(dpath.strip(), "rb"))
    print(f"loaded {len(data)} molecules from {a.data}")
    Xall = np.concatenate([d["X"] for d in data], axis=0)
    mu = Xall.mean(0); sd = Xall.std(0) + 1e-8
    mols = [(torch.tensor((d["X"] - mu) / sd, dtype=torch.float32),
             torch.tensor(d["y"], dtype=torch.float32)) for d in data]
    model = Readout(d=Xall.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        tot = 0.0
        for X, y in mols:
            n = len(y)
            if n < 2: continue
            i = rng.integers(0, n, a.pairs); j = rng.integers(0, n, a.pairs)
            m = y[i] != y[j]
            if m.sum() == 0: continue
            i, j = i[m.numpy() if hasattr(m, "numpy") else m], j[m.numpy() if hasattr(m, "numpy") else m]
            s = model(X)
            si, sj = s[i], s[j]
            target = torch.sign(y[i] - y[j])  # +1 if i more important
            loss = nn.functional.margin_ranking_loss(si, sj, target, margin=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        if ep % 50 == 0 or ep == a.epochs - 1:
            # training ranking quality: mean Spearman-ish (fraction of correctly ordered pairs)
            acc = []
            with torch.no_grad():
                for X, y in mols:
                    s = model(X).numpy(); yy = y.numpy()
                    ii = rng.integers(0, len(yy), 300); jj = rng.integers(0, len(yy), 300)
                    mm = yy[ii] != yy[jj]
                    if mm.sum() == 0: continue
                    acc.append(np.mean((s[ii][mm] > s[jj][mm]) == (yy[ii][mm] > yy[jj][mm])))
            print(f"ep {ep:3d} loss={tot:.3f} pair-order-acc={np.mean(acc):.3f}", flush=True)
    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "d": Xall.shape[1]}, a.out)
    print(f"saved -> {a.out}")

if __name__ == "__main__":
    main()
