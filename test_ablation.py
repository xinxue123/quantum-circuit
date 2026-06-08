#!/usr/bin/env python3
"""
Quick hetero vs homo ablation: run BC for 1 epoch on paper_small, single seed.
Report OOD mean_reward for hetero vs homo.
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch, json, argparse
from pathlib import Path
from benchmark.run_bc_ppo_benchmark import run_protocol, parse_args, setup_logging

def main():
    args = parse_args()
    setup_logging()
    results = run_protocol(
        protocol_name="paper_small",
        seed=0,
        args=args,
        traj_dir=args.traj_dir,
    )
    
    out = {}
    for mode_name in ["hetero", "homo"]:
        mode_res = results["results"][mode_name]
        bc_ood = mode_res.get("bc_eval", {}).get("ood", {})
        agg = bc_ood.get("aggregate", {})
        out[mode_name] = {
            "ood_reward": agg.get("mean_reward"),
            "ood_improvement": agg.get("mean_improvement"),
            "ood_sr": agg.get("success_rate"),
            "ood_n": agg.get("n"),
        }
        ppo_ood = mode_res.get("ppo_eval", {}).get("ood", {})
        ppo_agg = ppo_ood.get("aggregate", {})
        out[mode_name]["ppo_ood_reward"] = ppo_agg.get("mean_reward")
    
    print(json.dumps(out, indent=2))
    
    # Delta
    for stage in ["ood_reward", "ppo_ood_reward"]:
        h = out["hetero"].get(stage)
        o = out["homo"].get(stage)
        if h is not None and o is not None:
            delta = h - o
            winner = "HETERO" if delta > 0 else "HOMO"
            print(f"\n{stage}: hetero={h:.6f} homo={o:.6f} delta={delta:+.6f} [{winner} WINS]")

if __name__ == "__main__":
    main()