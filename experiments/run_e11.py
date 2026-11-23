"""실험 E11: 라그랑주 분해 휴리스틱 대 ALNS, Gurobi가 힘든 경우에서.

E10에서 전력 한도를 풀면 (12시간, 위성 5대) Gurobi는 10초 -> 1648초 -> 30분 초과로 느려지고
ALNS 60초 갭은 1.3% -> 5~6%로 나빠졌다. 이 경우들에서 다음을 비교한다.

- LAG: 라그랑주 반복 70% + 최선 가능해에서 시작한 ALNS 다듬기 30% (lagrange.py)
- LAG-pure: 다듬기 없이 라그랑주만 (60초, 시드 무관이라 한 번)
- ALNS: 기본 ALNS (궤도 훑기 시간 초과를 고친 판)
제한 시간 60초, 300초, 시드 3개. 기준값은 E10의 Gurobi Δt=10초 결과 (results/E10/results.jsonl).
LAG는 상한도 내므로, Gurobi 없이 증명한 갭과 Gurobi 상한을 비교할 수 있다.

사용 (저장소 루트에서):
    python experiments/run_e11.py --workers 8
결과: experiments/results/E11/results.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from aeos.alns import solve as alns_solve  # noqa: E402
from aeos.lagrange import solve as lag_solve  # noqa: E402
from run_e10 import factor_name, load  # noqa: E402

OUT = ROOT / "experiments" / "results" / "E11"
INF = float("inf")
CASES = [(12, 1), (12, 2), (12, 4), (12, INF), (24, 2)]
# E10 Gurobi Δt=10초: (최선해, 상한)
REFERENCE = {(12, "x1"): (2064, 2064), (12, "x2"): (3293, 3293), (12, "x4"): (4003, 4003),
             (12, "inf"): (4072, 4078), (24, "x2"): (4803, 4803)}


def run_one(job):
    inst = load(job)
    t0 = time.time()
    row = dict(job, power_factor=factor_name(job["power_factor"]), instance=inst.name)
    if job["method"].startswith("LAG"):
        r = lag_solve(inst, time_limit=job["time_limit"], seed=job["seed"],
                      polish_share=0.0 if job["method"] == "LAG-pure" else 0.3)
        row.update(best=r.best_profit, lagrange_best=r.lagrange_profit, upper_bound=r.upper_bound,
                   proven_gap_pct=round(100 * r.gap, 3), iterations=r.iterations, n_orbits=r.n_orbits,
                   build_s=round(r.history["build_s"], 1),
                   curve=dict(time=[round(t, 1) for t in r.history["time"]], upper=r.history["upper"],
                              lower=r.history["lower"]))
        ev = r.evaluation
    else:
        r = alns_solve(inst, time_limit=job["time_limit"], seed=job["seed"])
        row.update(best=r.best_profit, iterations=r.iterations, n_sweeps=len(r.history["sweeps"]["iteration"]))
        ev = r.evaluation
    best_ref, bound_ref = REFERENCE[(job["horizon_h"], row["power_factor"])]
    row.update(feasible=ev.feasible, gap_pct=round(100 * (best_ref - row["best"]) / best_ref, 3),
               gurobi_best=best_ref, gurobi_bound=bound_ref, wall_s=round(time.time() - t0, 1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--time-limits", type=int, nargs="+", default=[60, 300])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [dict(horizon_h=h, power_factor=k, method=m, seed=s, time_limit=L)
            for L in sorted(args.time_limits, reverse=True) for h, k in CASES for m in ("LAG", "ALNS")
            for s in range(args.seeds)]
    jobs += [dict(horizon_h=h, power_factor=k, method="LAG-pure", seed=0, time_limit=60) for h, k in CASES]
    with open(OUT / "results.jsonl", "w") as f, Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            extra = (f"ub={row['upper_bound']:.0f} proven={row['proven_gap_pct']}% iters={row['iterations']}"
                     if row["method"].startswith("LAG") else f"iters={row['iterations']}")
            print(f"[{i}/{len(jobs)}] {row['horizon_h']}h P{row['power_factor']:4} {row['method']:8} "
                  f"L={row['time_limit']} seed={row['seed']} best={row['best']:.0f} gap={row['gap_pct']}% "
                  f"{extra} feasible={row['feasible']} {row['wall_s']}s", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
