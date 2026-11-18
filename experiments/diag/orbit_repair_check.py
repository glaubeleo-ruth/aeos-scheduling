"""궤도 정확 수리를 넣은 ALNS를 E4와 같은 조건(M1000, 시드 5개)에서 돌린다.

--mode repair: 매 반복 수리 연산자 중 하나로 (결과 E4_orbit). --mode sweep: 정체 때만 궤도 훑기 (기본 ALNS, 결과 E4_sweep).

사용 (저장소 루트에서):
    python experiments/diag/orbit_repair_check.py --workers 8 --time-limits 60 300
결과: experiments/results/E4_orbit/results.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from aeos.alns import solve as alns_solve  # noqa: E402
from aeos.instance import load_eosbench  # noqa: E402
from run_e4 import CITIES, REFERENCE  # noqa: E402



def run_one(job):
    mode = job["mode"]
    inst = load_eosbench(CITIES, end_h=job["horizon_h"])
    ref = REFERENCE[job["horizon_h"]]["value"]
    extra = dict(repair=("greedy", "regret", "slack", "orbit"), orbit_sweep_after=None) if mode == "repair" else {}
    r = alns_solve(inst, time_limit=job["time_limit"], seed=job["seed"], **extra)
    sw = r.history["sweeps"]
    h = r.history
    orbit_its = [i for i, n in enumerate(h["repair"]) if n == "orbit"]
    gains = [h["candidate"][i] - (h["current"][i - 1] if i else r.initial_profit) for i in orbit_its]
    return dict(
        job, method="ALNS+orbit" if mode == "repair" else "ALNS+sweep",
        n_sweeps=len(sw["iteration"]), sweep_gain=sum(a - b for a, b in zip(sw["after"], sw["before"])), best=r.best_profit, initial=r.initial_profit, iterations=r.iterations,
        feasible=r.evaluation.feasible, gap_pct=round(100 * (ref - r.best_profit) / ref, 3),
        orbit_share=round(len(orbit_its) / max(1, r.iterations), 3),
        orbit_better=round(float(np.mean([g > 0 for g in gains])), 3) if gains else None,
        last_weights=r.weights["repair"][-1] if r.weights["repair"] else None,
        time_to_best_s=round(min(
            [t for t, b in zip(h["time"], h["best"]) if b >= r.best_profit]
            + [t for t, b in zip(sw["time"], sw["after"]) if b >= r.best_profit] + [r.runtime]), 1),  # 훑기에서 찾은 최고해는 반복 기록에 없다
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--mode", choices=["repair", "sweep"], default="sweep")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--time-limits", type=int, nargs="+", default=[60])
    ap.add_argument("--horizons", type=int, nargs="+", default=[12, 24, 48, 168])
    args = ap.parse_args()
    out = ROOT / "experiments" / "results" / ("E4_orbit" if args.mode == "repair" else "E4_sweep")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [dict(horizon_h=h, seed=s, time_limit=L, mode=args.mode) for L in sorted(args.time_limits, reverse=True)
            for h in args.horizons for s in range(args.seeds)]
    with open(out / "results.jsonl", "w") as f, Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            print(f"[{i}/{len(jobs)}] {row['horizon_h']}h limit={row['time_limit']} seed={row['seed']} "
                  f"best={row['best']:.0f} gap={row['gap_pct']}% iters={row['iterations']} "
                  f"t_best={row['time_to_best_s']}s sweeps={row['n_sweeps']} (+{row['sweep_gain']:.0f})", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
