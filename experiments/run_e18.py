"""E18: 보고서 C·D절을 위한 실험 세 가지. 도시 시간창을 다시 계산한 데이터 (E17)를 쓴다.

    AEOS_CITIES=fixed python experiments/run_e18.py ablation   # LR-DP 파라미터 민감도 (24h 0·24·48시, 60초, 1스레드)
    AEOS_CITIES=fixed python experiments/run_e18.py exact      # 작은 칸에서 Gurobi 최적해와 비교
    AEOS_CITIES=fixed python experiments/run_e18.py scenario   # 시나리오 세 가지 (24h 0시)

결과는 experiments/results/E18/{ablation,exact,scenario}.jsonl. 끊기면 다시 돌리면 끝난 줄은 건너뛴다.
설계와 판정 기준은 experiment.md의 E18 기록.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
os.environ.setdefault("AEOS_CITIES", "fixed")

from run_e12 import LADDER, POOL, best_at, make, max_rss_gb, stats  # noqa: E402
from run_e15 import min_at  # noqa: E402

from aeos.instance import load_eosbench_multi, satellite_of  # noqa: E402

OUT = Path(os.environ.get("E18_OUT", ROOT / "experiments" / "results" / "E18"))
SCALE = float(os.environ.get("E18_SCALE", "1"))  # 시험용: 모든 시간 한도에 곱한다


def T(x):
    return max(2.0, x * SCALE)

# ---------------------------------------------------------------- 공통

DEFAULT = dict(theta0=1.0, patience=5, deflect=0.5, average=0.1, warmup=6, primal_every=3)
ABLATION = {  # 이름: 기본값에서 바꾸는 것
    "default": {},
    "deflect0": dict(deflect=0.0), "deflect0.3": dict(deflect=0.3), "deflect0.7": dict(deflect=0.7),
    "deflect0.9": dict(deflect=0.9),
    "avg0": dict(average=0.0), "avg0.03": dict(average=0.03), "avg0.3": dict(average=0.3),
    "primal1": dict(primal_every=1), "primal10": dict(primal_every=10),
    "theta0.5": dict(theta0=0.5), "theta2": dict(theta0=2.0),
    "patience2": dict(patience=2), "patience10": dict(patience=10),
}


def load(horizon_h, start_h, sats="S16", power=1):
    pool = load_eosbench_multi(POOL, satellites=LADDER["S16"], start_h=start_h, end_h=start_h + horizon_h)
    job = dict(horizon_h=horizon_h, start_h=start_h, sats=sats, M=3000, power_factor=power, dt=10.0)
    return make(pool, job)


def run_lrdp(inst, time_limit, threads=1, **kw):
    from aeos.lrdp import solve
    t0 = time.time()
    r = solve(inst, time_limit=time_limit, threads=threads, **{**DEFAULT, **kw})
    H = r.history
    mask = lambda d: {T: (v if float(T) <= time_limit else None) for T, v in d.items()}  # noqa: E731
    return dict(best=r.best_profit, upper_bound=r.upper_bound, iterations=r.iterations, feasible=r.evaluation.feasible,
                best_at=mask(best_at(H["time"], H["lower"])), ub_at=mask(min_at(H["time"], H["upper"])),
                shots=len(r.solution.observations), wall_s=round(time.time() - t0, 1), max_rss_gb=max_rss_gb(),
                solution=[[o.start, o.task_id, o.window] for o in r.solution.observations])


def runner(name):
    out = OUT / f"{name}.jsonl"
    done = set()
    if out.exists():
        done = {r["key"] for r in map(json.loads, out.read_text().splitlines()) if r}
    f = open(out, "a")

    def emit(row):
        row = {k: v for k, v in row.items()}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        print(row["key"], {k: row[k] for k in ("best", "upper_bound", "iterations") if k in row}, flush=True)

    return done, emit


# ---------------------------------------------------------------- A. 파라미터 민감도

_I = None


def _init(inst):
    global _I
    _I = inst


def _abl(task):
    cfg, tl = task
    return cfg, run_lrdp(_I, tl, threads=1, **ABLATION[cfg])


def cmd_ablation(args):
    done, emit = runner("ablation")
    for start in args.starts:
        inst = load(24, start)
        tasks = []
        for cfg in ABLATION:
            k = f"24h_s{start}|{cfg}"
            if k not in done:
                tasks.append((cfg, T(300.0) if cfg == "default" else T(60.0)))
        if not tasks:
            continue
        print(f"24h_s{start}: {len(tasks)} configs, tasks={inst.n_tasks}", flush=True)
        with get_context("spawn").Pool(args.workers, initializer=_init, initargs=(inst,)) as p:
            for cfg, row in p.imap_unordered(_abl, tasks):
                row.pop("solution")
                emit(dict(key=f"24h_s{start}|{cfg}", instance=f"24h_s{start}", config=cfg, params={**DEFAULT, **ABLATION[cfg]},
                          time_limit=T(300.0) if cfg == "default" else T(60.0), **row))
        del inst


# ---------------------------------------------------------------- B. 작은 칸의 최적해와 비교

EXACT_CELLS = [(12, "S3"), (24, "S3"), (48, "S3"), (12, "S7"), (24, "S7"), (12, "S16")]


def cmd_exact(args):
    from run_e12 import run_alns
    from run_e13 import run_variant
    import run_e13
    from aeos.greedy import KEYS, greedy_schedule
    from aeos.network import build_network
    run_e13.OUT = OUT  # Gurobi 로그를 E18 아래에
    done, emit = runner("exact")
    pools = {}
    for h, sats in EXACT_CELLS:
        k = f"{h}h_s0_{sats}"
        if h not in pools:
            pools = {h: load_eosbench_multi(POOL, satellites=LADDER["S16"], start_h=0, end_h=h)}
        job = dict(horizon_h=h, start_h=0, sats=sats, M=3000, power_factor=1, dt=10.0, mip_time_limit=T(args.mip_time_limit),
                   threads=8)
        inst = make(pools[h], job)
        base = dict(cell=k, horizon_h=h, sats=sats, **stats(inst))
        if f"{k}|GRB" not in done:
            t0 = time.time()
            net = build_network(inst, 10.0)
            nb = time.time() - t0
            t0 = time.time()
            greedy = max((greedy_schedule(inst, kk) for kk in KEYS), key=lambda s: s.profit)
            gs = time.time() - t0
            row = run_variant(inst, net, nb, job, "clique_start", greedy, gs)
            row["n_nodes"] = net.n_nodes
            del net
            emit(dict(key=f"{k}|GRB", method="GRB", **base, **row))
        for tl0 in (60.0, 300.0):
            tl = T(tl0)
            kk = f"{k}|LRDP-1|{int(tl0)}"
            if kk not in done:
                row = run_lrdp(inst, tl, threads=1)
                row.pop("solution")
                emit(dict(key=kk, method="LRDP-1", time_limit=tl, **base, **row))
        if f"{k}|ALNS" not in done:
            rows = run_alns(inst, [0, 1, 2], T(60.0))
            emit(dict(key=f"{k}|ALNS", method="ALNS", time_limit=T(60.0), **base, seeds=rows,
                      best=float(np.mean([r["best"] for r in rows]))))


# ---------------------------------------------------------------- C. 시나리오

URGENT = dict(name="Kahramanmaras", lat=37.58, lon=36.93, radius_km=800.0, priority=10.0)
FAILED = "TERRASAR-X_31698"


def coords():
    out = {}
    for p in POOL:
        raw = json.loads(Path(p).read_text())
        tag = "_".join(Path(p).stem.split("_")[3:])
        for m in raw["missions"]:
            out[f"{tag}:{m['id']}"] = (m["target_location"]["latitude"], m["target_location"]["longitude"])
        del raw
    return out


def haversine(a, b, c, d):
    a, b, c, d = map(math.radians, (a, b, c, d))
    return 2 * 6371.0 * math.asin(math.sqrt(math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2))


def drop_satellite(inst, sat_index):
    tasks = []
    for t in inst.tasks:
        ws = [w for w in t.windows if satellite_of(w) != sat_index]
        if ws:
            tasks.append(dataclasses.replace(t, windows=tuple(dataclasses.replace(w, index=i) for i, w in enumerate(ws))))
    return dataclasses.replace(inst, tasks=tuple(tasks), name=inst.name + "_fail")


def carry_plan(old_inst, new_inst, plan):
    """old_inst의 해를 new_inst에서 그대로 쓸 수 있는 부분만 옮긴다 (빠진 위성의 촬영은 버림)."""
    from aeos.evaluate import evaluate
    from aeos.instance import Observation, Solution
    new_ids = {t.id: t for t in new_inst.tasks}
    obs = []
    for start, tid, wi in plan:
        w = old_inst.task(tid).windows[wi]
        nt = new_ids.get(tid)
        if nt is None:
            continue
        m = [x.index for x in nt.windows if x.orbit == w.orbit and abs(x.start - w.start) < 1e-6]
        if m:
            obs.append(Observation(float(start), tid, m[0]))
    sol = Solution(obs)
    return sol, evaluate(new_inst, sol)


def cmd_scenario(args):
    from run_e12 import run_alns
    from aeos.evaluate import evaluate
    from aeos.instance import Observation, Solution
    done, emit = runner("scenario")
    base = load(24, 0)
    names = base.meta["satellites"]
    sat_ix = base.meta["satellite_index"]
    plans = {}
    if (OUT / "scenario_plans.json").exists():
        plans = json.loads((OUT / "scenario_plans.json").read_text())

    def keep(name, row):
        plans[name] = row.pop("solution")
        (OUT / "scenario_plans.json").write_text(json.dumps(plans))

    def info(inst):
        return dict(**stats(inst))

    # 0. 기준
    if "base|LRDP" not in done:
        row = run_lrdp(base, T(args.time), threads=1)
        keep("base", row)
        emit(dict(key="base|LRDP", scenario="base", method="LRDP-1", time_limit=args.time, **info(base), **row))
    P0 = plans["base"]

    # 1. 위성 한 대 고장 (계획 시작부터 못 씀)
    fail_ix = sat_ix[names.index(FAILED)]
    inst1 = drop_satellite(base, fail_ix)
    if "fail|keep" not in done:
        sol, ev = carry_plan(base, inst1, P0)
        emit(dict(key="fail|keep", scenario="fail", method="keep", failed=FAILED, best=ev.profit, feasible=ev.feasible,
                  shots=len(sol.observations), **info(inst1)))
    if "fail|LRDP" not in done:
        row = run_lrdp(inst1, T(args.time), threads=1)
        keep("fail", row)
        emit(dict(key="fail|LRDP", scenario="fail", method="LRDP-1", failed=FAILED, time_limit=args.time, **info(inst1), **row))
    del inst1

    # 2. 재난 지역의 요청이 모두 긴급 (우선순위 10)이 된다
    xy = coords()
    urgent = {t.id for t in base.tasks if haversine(URGENT["lat"], URGENT["lon"], *xy[t.id]) <= URGENT["radius_km"]}
    inst2 = dataclasses.replace(base, tasks=tuple(dataclasses.replace(t, priority=URGENT["priority"]) if t.id in urgent else t
                                                  for t in base.tasks), name=base.name + "_urgent")
    meta2 = dict(urgent=URGENT, n_urgent=len(urgent), old_priority_sum=sum(base.task(i).priority for i in urgent))
    if "urgent|keep" not in done:
        sol = Solution([Observation(float(s), t, w) for s, t, w in P0])
        ev = evaluate(inst2, sol)
        served = {o.task_id for o in sol.observations}
        emit(dict(key="urgent|keep", scenario="urgent", method="keep", best=ev.profit, feasible=ev.feasible,
                  urgent_served=len(urgent & served), **meta2, **info(inst2)))
    if "urgent|LRDP" not in done:
        row = run_lrdp(inst2, T(args.time), threads=1)
        served = {s[1] for s in row["solution"]}
        base_served = {s[1] for s in P0}
        row.update(urgent_served=len(urgent & served), dropped_from_base=len(base_served - served),
                   added_vs_base=len(served - base_served))
        keep("urgent", row)
        emit(dict(key="urgent|LRDP", scenario="urgent", method="LRDP-1", time_limit=args.time, **meta2, **info(inst2), **row))
    del inst2

    # 3. 궤도당 촬영 한도 2배 (전력 ×2)
    inst3 = load(24, 0, power=2)
    for tl0 in (60.0, 300.0):
        tl = T(tl0)
        if f"power2|LRDP|{int(tl0)}" not in done:
            row = run_lrdp(inst3, tl, threads=1)
            if tl0 == 300.0:
                keep("power2", row)
            else:
                row.pop("solution")
            emit(dict(key=f"power2|LRDP|{int(tl0)}", scenario="power2", method="LRDP-1", time_limit=tl, **info(inst3), **row))
    if "power2|ALNS" not in done:
        rows = run_alns(inst3, [0, 1, 2], T(300.0))
        emit(dict(key="power2|ALNS", scenario="power2", method="ALNS", time_limit=300.0, seeds=rows,
                  best=float(np.mean([r["best"] for r in rows])), **info(inst3)))
    if "base|ALNS" not in done:
        rows = run_alns(base, [0, 1, 2], T(300.0))
        emit(dict(key="base|ALNS", scenario="base", method="ALNS", time_limit=300.0, seeds=rows,
                  best=float(np.mean([r["best"] for r in rows])), **info(base)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ablation")
    a.add_argument("--starts", type=int, nargs="+", default=[0, 24, 48])
    a.add_argument("--workers", type=int, default=4)
    e = sub.add_parser("exact")
    e.add_argument("--mip-time-limit", type=float, default=1200.0)
    s = sub.add_parser("scenario")
    s.add_argument("--time", type=float, default=60.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"ablation": cmd_ablation, "exact": cmd_exact, "scenario": cmd_scenario}[args.cmd](args)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
