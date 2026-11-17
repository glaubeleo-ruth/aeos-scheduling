"""실험 E4: ALNS, SA, 탐욕을 최적값과 비교한다.

사용 (저장소 루트에서):
    python experiments/run_e4.py --workers 4

인스턴스: output_re_s1의 도시 파일 10개를 합친 M1000, 계획 기간 12시간, 24시간, 48시간, 7일.
방법: 탐욕 4종, SA, ALNS. SA와 ALNS는 시드 5개, 시간 한도 60초와 300초.
결과: experiments/results/E4/results.jsonl (실행 하나에 한 줄), history/*.npz (수렴 기록).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aeos.alns import SA_CONFIG, solve as alns_solve  # noqa: E402
from aeos.evaluate import evaluate  # noqa: E402
from aeos.greedy import KEYS, greedy_schedule  # noqa: E402
from aeos.instance import load_eosbench  # noqa: E402

CITIES = sorted((ROOT / "data" / "raw" / "output_re_s1").glob("Sats1_M100_T7.0d_cities_*.json"))
OUT = ROOT / "experiments" / "results" / "E4"

# Gurobi 충돌 쌍 모형으로 구한 기준값 (experiment.md의 E2 기록).
REFERENCE = {
    12: {"value": 710, "kind": "optimal, dt=1s"},
    24: {"value": 1302, "kind": "optimal, dt=1s"},
    48: {"value": 2428, "kind": "optimal, dt=1s"},
    168: {"value": 4421, "kind": "optimal, dt=10s (lower bound on the dt=1s optimum)"},
}
METHODS = {"ALNS": {}, "SA": SA_CONFIG}


def run_one(job: dict) -> dict:
    inst = load_eosbench(CITIES, end_h=job["horizon_h"])
    ref = REFERENCE[job["horizon_h"]]
    row = dict(job, instance=inst.name, n_tasks=inst.n_tasks, reference=ref["value"], reference_kind=ref["kind"])
    t0 = time.time()
    if job["method"].startswith("greedy"):
        schedule = greedy_schedule(inst, job["method"].split(":")[1])
        ev = evaluate(inst, schedule.solution())
        row.update(best=ev.profit, initial=ev.profit, iterations=0)
    else:
        r = alns_solve(inst, time_limit=job["time_limit"], seed=job["seed"], **METHODS[job["method"]])
        ev = r.evaluation
        row.update(best=r.best_profit, initial=r.initial_profit, iterations=r.iterations)
        h = r.history
        improved = [t for t, b, p in zip(h["time"], h["best"], [r.initial_profit] + h["best"][:-1]) if b > p]
        row["last_improvement_s"] = round(improved[-1], 1) if improved else 0.0
        row["accept_rate"] = round(float(np.mean(h["accepted"])), 3) if h["accepted"] else None
        name = f"{job['method']}_{job['horizon_h']}h_{job['time_limit']}s_seed{job['seed']}"
        (OUT / "history").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            OUT / "history" / f"{name}.npz",
            time=np.array(h["time"]), best=np.array(h["best"]), current=np.array(h["current"]),
            destroy=np.array(h["destroy"]), repair=np.array(h["repair"]), accepted=np.array(h["accepted"]),
            weights=json.dumps(r.weights),
        )
    row.update(
        feasible=ev.feasible, n_observed=ev.n_observed,
        gap_pct=round(100 * (ref["value"] - row["best"]) / ref["value"], 3),
        wall_s=round(time.time() - t0, 1),
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--time-limits", type=int, nargs="+", default=[60, 300])
    ap.add_argument("--horizons", type=int, nargs="+", default=[12, 24, 48, 168])
    args = ap.parse_args()
    if len(CITIES) != 10:
        raise SystemExit("output_re_s1 not found; run scripts/fetch_data.py first")

    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [dict(horizon_h=h, method=f"greedy:{k}", seed=None, time_limit=None) for h in args.horizons for k in KEYS]
    # 긴 실행을 먼저 넣어 마지막에 일꾼이 놀지 않게 한다.
    for limit in sorted(args.time_limits, reverse=True):
        for h in args.horizons:
            for method in METHODS:
                for seed in range(args.seeds):
                    jobs.append(dict(horizon_h=h, method=method, seed=seed, time_limit=limit))

    meta = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), workers=args.workers, cpus=os.cpu_count(), jobs=len(jobs))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    done = 0
    with open(OUT / "results.jsonl", "w") as f, Pool(args.workers) as pool:
        for row in pool.imap_unordered(run_one, jobs):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            print(f"[{done}/{len(jobs)}] {row['method']} {row['horizon_h']}h limit={row['time_limit']} seed={row['seed']} "
                  f"best={row['best']:.0f} gap={row['gap_pct']}%", flush=True)
    (OUT / "meta.json").write_text(json.dumps(dict(meta, finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
