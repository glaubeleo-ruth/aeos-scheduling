"""E19: 휴리스틱과 MIP를 함께 쓰는 세 가지 방법. 도시 시간창을 다시 계산한 데이터 (E17과 같음).

    AEOS_CITIES=fixed python experiments/run_e19.py warm      # 1. Heuristic → MIP: LR-DP 해를 Gurobi의 시작해로
    AEOS_CITIES=fixed python experiments/run_e19.py fixopt    # 3. Heuristic 안의 MIP: LR-DP + fix-and-optimize
    (2. MIP → Heuristic 검증은 E18 B: 작은 칸의 Gurobi 최적해와 비교)

결과는 experiments/results/E19/{warm,fixopt}.jsonl. 끊기면 다시 돌리면 끝난 줄은 건너뛴다. 설계는 experiment.md의 E19 기록.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
os.environ.setdefault("AEOS_CITIES", "fixed")

from run_e12 import best_at, max_rss_gb, stats  # noqa: E402
from run_e18 import load  # noqa: E402

OUT = Path(os.environ.get("E19_OUT", ROOT / "experiments" / "results" / "E19"))
SCALE = float(os.environ.get("E19_SCALE", "1"))


def T(x):
    return max(2.0, x * SCALE)


def runner(name):
    out = OUT / f"{name}.jsonl"
    done = set()
    if out.exists():
        done = {r["key"] for r in map(json.loads, out.read_text().splitlines()) if r}
    f = open(out, "a")

    def emit(row):
        f.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
        f.flush()
        print(row["key"], {k: row.get(k) for k in ("best", "bound", "start_value", "improved_moves")}, flush=True)

    return done, emit


# ---------------------------------------------------------------- 1. LR-DP 해를 Gurobi 시작해로

def cmd_warm(args):
    from run_e13 import presolve_stats
    from aeos.gurobi_log import parse_file
    from aeos.lrdp import solve as lrdp
    from aeos.mip import snap_nearest, solve as mip_solve
    from aeos.network import build_network
    done, emit = runner("warm")
    (OUT / "gurobi_logs").mkdir(parents=True, exist_ok=True)
    for start in args.starts:
        k = f"24h_s{start}|warm_lrdp"
        if k in done:
            continue
        inst = load(24, start)
        t0 = time.time()
        net = build_network(inst, 10.0)
        nb = time.time() - t0
        t0 = time.time()
        r = lrdp(inst, time_limit=T(60.0), threads=8, network=net)  # 시작해: LR-DP 8스레드 60초 (Gurobi와 같은 자원)
        ls = time.time() - t0
        snapped = snap_nearest(net, r.solution)
        log = OUT / "gurobi_logs" / f"24h_s{start}_lrdp_start.log"
        log.unlink(missing_ok=True)
        trace: list = []
        m = mip_solve(inst, "clique", time_limit=T(args.mip_time_limit), threads=8, network=net, log_file=log, trace=trace,
                      start=r.solution, params={"MIPFocus": 1}, snap="nearest")
        g = parse_file(log)
        offset = nb + m.build_time + ls
        has = m.objective == m.objective
        emit(dict(key=k, instance=f"24h_s{start}", method="GRB_lrdp_start", lrdp_best=r.best_profit, lrdp_ub=r.upper_bound,
                  lrdp_s=round(ls, 1), start_value=float(net.profit[snapped].sum()), n_start=int(snapped.size),
                  best=m.objective if has else None, bound=min((bd for _, _, bd in trace), default=m.bound),
                  status=m.status, solve_s=round(m.runtime, 1), model_build_s=round(m.build_time, 1), net_build_s=round(nb, 1),
                  n_vars=m.n_vars, n_constrs=m.n_constrs,
                  best_at=best_at([t for t, _, _ in trace], [b for _, b, _ in trace], offset=offset,
                                  budgets=(60, 120, 300, 600, 900, 1200, 1500)),
                  trace=[(round(t + offset, 1), b, round(bd, 2)) for t, b, bd in trace],
                  root_lp=g["root_lp"], root_bound=g["root_bound"], bb_nodes=g["bb_nodes"], **presolve_stats(log),
                  max_rss_gb=max_rss_gb(), **stats(inst)))
        del net, inst


# ---------------------------------------------------------------- 3. fix-and-optimize

ARMS = {  # 이름: (LR-DP 시간, fix-and-optimize 시간)
    "lrdp300": (300.0, 0.0),
    "lrdp60+fo240": (60.0, 240.0),
    "lrdp300+fo300": (300.0, 300.0),
}

_I = None


def _init(inst):
    global _I
    _I = inst


def _arm(task):
    name, window_min, sub_time = task
    from aeos.fixopt import improve
    from aeos.lrdp import solve as lrdp
    from aeos.network import build_network
    t_lr, t_fo = (T(x) if x else 0.0 for x in ARMS[name])
    t0 = time.time()
    net = build_network(_I, 10.0)
    r = lrdp(_I, time_limit=t_lr, threads=1, network=net)
    out = dict(lrdp_best=r.best_profit, lrdp_ub=r.upper_bound, lrdp_iters=r.iterations,
               lrdp_at=best_at(r.history["time"], r.history["lower"]))
    best = r.best_profit
    if t_fo > 0:
        f = improve(_I, r.solution, time_limit=t_fo, window_min=window_min, sub_time=sub_time, threads=1, network=net)
        best = f.best_profit
        off = t_lr
        out.update(fo_moves=f.moves, improved_moves=f.improved_moves, fo_empty=f.history.get("empty_moves"), fo_feasible=f.evaluation.feasible,
                   fo_at=best_at([off + t for t in f.history["time"]], f.history["best"],
                                 budgets=(60, 120, 300, 420, 600)))
    out.update(best=best, wall_s=round(time.time() - t0, 1), max_rss_gb=max_rss_gb())
    return name, out


def cmd_fixopt(args):
    done, emit = runner("fixopt")
    for start in args.starts:
        todo = [a for a in ARMS if f"24h_s{start}|{a}" not in done]
        if not todo:
            continue
        inst = load(24, start)
        print(f"24h_s{start}: {todo}", flush=True)
        with get_context("spawn").Pool(len(todo), initializer=_init, initargs=(inst,)) as p:
            for name, row in p.imap_unordered(_arm, [(a, args.window, args.sub_time) for a in todo]):
                emit(dict(key=f"24h_s{start}|{name}", instance=f"24h_s{start}", arm=name, window_min=args.window,
                          sub_time=args.sub_time, **row))
        del inst


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("warm")
    w.add_argument("--starts", type=int, nargs="+", default=[0, 24, 48])
    w.add_argument("--mip-time-limit", type=float, default=1200.0)
    f = sub.add_parser("fixopt")
    f.add_argument("--starts", type=int, nargs="+", default=[0, 24, 48, 72, 96, 120])
    f.add_argument("--window", type=float, default=120.0, help="풀어 주는 구간 길이 (분)")
    f.add_argument("--sub-time", type=float, default=20.0, help="작은 MIP 하나의 시간 한도 (초)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"warm": cmd_warm, "fixopt": cmd_fixopt}[args.cmd](args)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
