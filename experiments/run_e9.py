"""실험 E9 (첫 실행): 위성 수를 늘리면 이익과 풀이 난이도가 어떻게 바뀌나.

사용 (저장소 루트에서):
    python experiments/run_e9.py --workers 8

인스턴스: output_s3 (위성 3대, 7일)의 dist0과 dist1을 합친 M400. 계획 기간 6시간, 12시간, 24시간.
(파일 하나(M200)는 위성 3대면 12시간에도 탐욕이 닿을 수 있는 요청을 전부 찍어 너무 쉽다.)
위성 조합: 위성 0 하나, 위성 2 하나, 위성 3대 전부.
방법: 탐욕 4종 중 최고, 충돌 쌍 MIP (Δt=10초, 1초), ALNS·SA 60초 시드 3개.
결과: experiments/results/E9/results.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aeos.alns import SA_CONFIG, solve as alns_solve  # noqa: E402
from aeos.evaluate import evaluate  # noqa: E402
from aeos.greedy import KEYS, greedy_schedule  # noqa: E402
from aeos.instance import load_eosbench_multi, satellite_of  # noqa: E402

DATA = ROOT / "data" / "raw" / "output_s3"
OUT = ROOT / "experiments" / "results" / "E9"
SAT_SETS = {"sat0": [0], "sat2": [2], "all3": [0, 1, 2]}


FILES = {"M400": ["Sats3_M200_T7d_dist0.json", "Sats3_M200_T7d_dist1.json"]}


def load(job):
    return load_eosbench_multi([DATA / f for f in FILES[job["dist"]]], satellites=SAT_SETS[job["sats"]],
                               end_h=job["horizon_h"])


def per_satellite(inst, solution):
    counts: dict[int, int] = {}
    for o in solution.observations:
        s = satellite_of(inst.task(o.task_id).windows[o.window])
        counts[s] = counts.get(s, 0) + 1
    return counts


def run_one(job):
    inst = load(job)
    row = dict(job, instance=inst.name, n_tasks=inst.n_tasks, n_windows=inst.n_windows,
               total_priority=sum(t.priority for t in inst.tasks))
    t0 = time.time()
    if job["method"] == "greedy":
        best = max((greedy_schedule(inst, k) for k in KEYS), key=lambda s: s.profit)
        sol = best.solution()
        row.update(best=best.profit)
    elif job["method"].startswith("MIP"):
        from aeos.mip import solve as mip_solve
        r = mip_solve(inst, "conflict", dt=job["dt"], time_limit=job["time_limit"], threads=job.get("threads", 0))
        sol = r.solution
        row.update(best=r.objective, bound=r.bound, mip_gap=r.gap, status=r.status, n_nodes=r.n_nodes,
                   n_vars=r.n_vars, build_s=round(r.build_time, 1))
    else:
        extra = SA_CONFIG if job["method"] == "SA" else {}
        r = alns_solve(inst, time_limit=job["time_limit"], seed=job["seed"], **extra)
        sol = r.solution
        row.update(best=r.best_profit, iterations=r.iterations, n_sweeps=len(r.history["sweeps"]["iteration"]))
    ev = evaluate(inst, sol)
    row.update(feasible=ev.feasible, n_observed=ev.n_observed, per_satellite=per_satellite(inst, sol),
               wall_s=round(time.time() - t0, 1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--time-limit", type=int, default=60)
    ap.add_argument("--horizons", type=int, nargs="+", default=[6, 12, 24])
    ap.add_argument("--mip-dts", type=float, nargs="+", default=[10.0, 1.0])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [dict(dist=d, horizon_h=h, sats=s) for d in FILES for h in args.horizons for s in SAT_SETS]
    mips = [dict(c, method=f"MIP dt={dt:g}", dt=dt, time_limit=1800, threads=args.workers) for c in cases
            for dt in args.mip_dts]
    pool_jobs = [dict(c, method="greedy") for c in cases]
    pool_jobs += [dict(c, method=m, seed=s, time_limit=args.time_limit) for c in cases for m in ("ALNS", "SA")
                  for s in range(args.seeds)]

    with open(OUT / "results.jsonl", "w") as f:
        def emit(row):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{row['dist']} {row['horizon_h']}h {row['sats']:5} {row['method']:10} seed={row.get('seed')} "
                  f"best={row['best']:.0f} feasible={row['feasible']} sats={row['per_satellite']} "
                  f"{row.get('status', '')} {row['wall_s']}s", flush=True)
        # MIP은 코어를 다 쓰므로 하나씩, 나머지는 병렬로
        for job in mips:
            try:
                emit(run_one(job))
            except Exception as e:  # 메모리 부족 등. 기록하고 넘어간다
                print(f"{job['dist']} {job['horizon_h']}h {job['sats']} {job['method']} FAILED: {e!r}", flush=True)
        with Pool(args.workers) as pool:
            for row in pool.imap_unordered(run_one, pool_jobs):
                emit(row)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
