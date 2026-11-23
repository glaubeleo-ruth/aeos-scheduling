"""실험 E10: 자원 한도를 풀면 Gurobi가 언제부터 힘들어지고, 그때 휴리스틱은 얼마나 쓸모 있나.

지금 인스턴스는 궤도당 전력 500W (한 장 50W, 즉 10장)가 모든 것을 정해 "어느 10장을 고를까"에 가깝다.
전력 한도를 ×1, ×2, ×4, 무제한으로 풀면 순서(자세 전환 충돌)가 지배하게 되어 LP 완화가 약해질 것으로 본다.
저장 한도는 한 장이 0.0002GB 이하라 1000GB에 닿지 않으므로 그대로 둔다.

사용 (저장소 루트에서):
    python experiments/run_e10.py --workers 8
인스턴스: output_s5 dist0+dist1 (M1000), 위성 5대, 계획 기간 12시간, 24시간.
방법: 충돌 쌍 MIP Δt=10초 (30분 제한, 하나씩), 탐욕 4종 중 최고, ALNS·SA 60초 시드 3개 (병렬).
결과: experiments/results/E10/results.jsonl, Gurobi 로그는 experiments/results/E10/gurobi_logs/
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aeos.alns import SA_CONFIG, solve as alns_solve  # noqa: E402
from aeos.evaluate import evaluate  # noqa: E402
from aeos.greedy import KEYS, greedy_schedule  # noqa: E402
from aeos.instance import load_eosbench_multi  # noqa: E402

DATA = ROOT / "data" / "raw" / "output_s5"
FILES = ["Sats5_M500_T7d_dist0.json", "Sats5_M500_T7d_dist1.json"]
OUT = ROOT / "experiments" / "results" / "E10"
SATS = [0, 1, 2, 3, 4]
UNLIMITED = 1e9  # 전력 한도 없음


def factor_name(k: float) -> str:
    return "inf" if k == float("inf") else f"x{k:g}"


def load(job):
    inst = load_eosbench_multi([DATA / f for f in FILES], satellites=SATS, end_h=job["horizon_h"])
    k = job["power_factor"]
    power = UNLIMITED if k == float("inf") else inst.power_per_orbit * k
    return dataclasses.replace(inst, power_per_orbit=power,
                               name=f"{inst.name}_P{factor_name(k)}")


def run_one(job):
    inst = load(job)
    row = dict(job, power_factor=factor_name(job["power_factor"]), instance=inst.name,
               power_per_orbit=inst.power_per_orbit, n_tasks=inst.n_tasks, n_windows=inst.n_windows)
    t0 = time.time()
    if job["method"] == "greedy":
        best = max((greedy_schedule(inst, k) for k in KEYS), key=lambda s: s.profit)
        sol = best.solution()
        row.update(best=best.profit)
    elif job["method"] == "MIP":
        from aeos.mip import solve as mip_solve
        log = OUT / "gurobi_logs" / f"{job['horizon_h']}h_P{factor_name(job['power_factor'])}_dt{job['dt']:g}.log"
        log.unlink(missing_ok=True)
        r = mip_solve(inst, "conflict", dt=job["dt"], time_limit=job["time_limit"], threads=job["threads"],
                      log_file=log)
        sol = r.solution
        row.update(best=r.objective, bound=r.bound, mip_gap=r.gap, status=r.status, n_nodes=r.n_nodes,
                   n_vars=r.n_vars, n_constrs=r.n_constrs, build_s=round(r.build_time, 1),
                   solve_s=round(r.runtime, 1))
    else:
        extra = SA_CONFIG if job["method"] == "SA" else {}
        r = alns_solve(inst, time_limit=job["time_limit"], seed=job["seed"], **extra)
        sol = r.solution
        row.update(best=r.best_profit, iterations=r.iterations)
    ev = evaluate(inst, sol)
    shots = [len(o) for o in _per_orbit(inst, sol).values()]
    row.update(feasible=ev.feasible, n_observed=ev.n_observed, max_shots_per_orbit=max(shots, default=0),
               wall_s=round(time.time() - t0, 1))
    return row


def _per_orbit(inst, sol):
    out: dict[int, list] = {}
    for o in sol.observations:
        out.setdefault(inst.task(o.task_id).windows[o.window].orbit, []).append(o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--time-limit", type=int, default=60)
    ap.add_argument("--mip-time-limit", type=int, default=1800)
    ap.add_argument("--horizons", type=int, nargs="+", default=[12, 24])
    ap.add_argument("--factors", type=float, nargs="+", default=[1, 2, 4, float("inf")])
    ap.add_argument("--dt", type=float, default=10.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [dict(horizon_h=h, power_factor=k) for h in args.horizons for k in args.factors]
    mips = [dict(c, method="MIP", dt=args.dt, time_limit=args.mip_time_limit, threads=args.workers) for c in cases]
    pool_jobs = [dict(c, method="greedy") for c in cases]
    pool_jobs += [dict(c, method=m, seed=s, time_limit=args.time_limit) for c in cases for m in ("ALNS", "SA")
                  for s in range(args.seeds)]

    with open(OUT / "results.jsonl", "w") as f:
        def emit(row):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            extra = (f"bound={row['bound']:.0f} gap={100 * row['mip_gap']:.2f}% {row['status']} "
                     f"vars={row['n_vars']}" if row["method"] == "MIP" else "")
            print(f"{row['horizon_h']}h P{row['power_factor']:4} {row['method']:6} seed={row.get('seed')} "
                  f"best={row['best']:.0f} shots/orbit<={row['max_shots_per_orbit']} feasible={row['feasible']} "
                  f"{extra} {row['wall_s']}s", flush=True)
        # 휴리스틱을 먼저 (10분 정도), 그다음 MIP을 하나씩
        with Pool(args.workers) as pool:
            for row in pool.imap_unordered(run_one, pool_jobs):
                emit(row)
        for job in mips:
            try:
                emit(run_one(job))
            except Exception as e:  # 메모리 부족 등
                print(f"{job['horizon_h']}h P{factor_name(job['power_factor'])} MIP FAILED: {e!r}", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
