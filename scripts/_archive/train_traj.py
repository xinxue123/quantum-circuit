#!/usr/bin/env python3
"""Train the contextual trajectory model: a pointer-style scorer that picks the next
operator given (a) each candidate's static features (the coupling 'map') and (b) a
context aggregated from the operators already selected and their amplitudes (the
'dynamic refinement'). Trained by teacher-forcing on ADAPT trajectories (cross-entropy
to ADAPT's next-operator choice). This is the supervised, quantum-free emulator of
dynamic re-screening."""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
DATA = ROOT / "outputs/phase1_20260531_085133/traj_66.json"
OUT = ROOT / "outputs/phase1_20260531_085133/traj_model.pt"

traj = json.load(open(DATA))
# feature standardization over all pool features
allf = np.array([v for d in traj for v in d["poolfeat"].values()], float)
mu, sd = allf.mean(0), allf.std(0) + 1e-8

def examples():
    """Yield (cand_feats[N,9], hist[K,10], label_idx_in_cands)."""
    for d in traj:
        pf = {int(k): np.array(v, float) for k, v in d["poolfeat"].items()}
        seq = d["seq"]
        sel = []
        for k, step in enumerate(seq):
            cand_ids = [i for i in pf if i not in sel]
            if step["idx"] not in cand_ids:
                sel.append(step["idx"]); continue
            cf = np.stack([(pf[i] - mu) / sd for i in cand_ids])
            if k == 0:
                hist = np.zeros((0, 10), float)
            else:
                th = seq[k - 1]["theta"]
                hist = np.stack([np.concatenate([(pf[sel[j]] - mu) / sd, [th[j]]]) for j in range(len(sel))])
            label = cand_ids.index(step["idx"])
            yield cf, hist, label
            sel.append(step["idx"])

EX = list(examples())
print(f"{len(EX)} training examples from {len(traj)} molecules")

class TrajModel(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.op = nn.Sequential(nn.Linear(9, d), nn.ReLU(), nn.Linear(d, d))
        self.hist = nn.Sequential(nn.Linear(10, d), nn.ReLU(), nn.Linear(d, d))
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.d = d
    def forward(self, cf, hist):
        e = self.op(cf)                                   # [N,d]
        c = self.hist(hist).mean(0) if hist.shape[0] > 0 else torch.zeros(self.d)
        c = c.unsqueeze(0).expand(e.shape[0], -1)         # [N,d]
        return self.score(torch.cat([e, c], -1)).squeeze(-1)  # [N]

torch.manual_seed(0)
m = TrajModel()
opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-5)
lossf = nn.CrossEntropyLoss()
for ep in range(400):
    np.random.shuffle(EX); tot = 0.0; correct = 0
    opt.zero_grad()
    for cf, hist, lab in EX:
        logits = m(torch.tensor(cf, dtype=torch.float32), torch.tensor(hist, dtype=torch.float32))
        loss = lossf(logits.unsqueeze(0), torch.tensor([lab]))
        loss.backward(); tot += float(loss)
        if int(logits.argmax()) == lab:
            correct += 1
    opt.step()
    if ep % 50 == 0 or ep == 399:
        print(f"ep {ep}: loss={tot/len(EX):.4f} top1-acc={correct/len(EX):.3f}", flush=True)
torch.save({"state": m.state_dict(), "mu": mu, "sd": sd, "d": m.d}, OUT)
print("WROTE", OUT)
