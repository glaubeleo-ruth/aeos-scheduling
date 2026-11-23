"""실험 E13: E12의 공정성 확인. Gurobi를 제대로 쓰면 E12의 경계 (Gurobi가 예산 안에 좋은 해를 못 냄)가 남는가.

E12에서 Gurobi는 8칸 모두 뿌리 노드에서 끝났고, 시간은 탐색이 아니라 모형 구성 (파이썬, 10~82초), 프리솔브,
뿌리 LP에 쓰였다. 그러면 "모형을 크게 만들어서 진 것"이라는 반론이 나온다. 그래서 Gurobi 쪽만 두 가지로 다시 돌린다.

- clique: 충돌 쌍을 (노드 u, 상대 시간창)마다 묶은 모형 (mip.py의 "clique"). 정수해 집합은 같고 행이 3~4배 적다.
  충돌 쌍은 벡터로 구하고 (Network.conflict_pairs, 반복문보다 4~6배 빠름) 희소 행렬로 한 번에 넣는다. 파라미터는 기본값.
- clique_start: clique + 탐욕 4종 중 최고 해를 MIP start로 주고 MIPFocus=1 (좋은 해 먼저). 탐욕 시간도 예산에 넣는다.

칸, 시간 예산, 기록 방식은 E12와 같다 (시각 = 네트워크 + 모형 구성 + 풀이의 벽시계 시간, 8스레드, 600초).
ALNS와 탐욕은 다시 돌리지 않고 E12 결과와 비교한다 (같은 인스턴스).

판정 (실행 전에 정함): E12와 같은 기준을 두 Gurobi 판의 더 좋은 쪽에 적용한다. T=60, 300초에서 Gurobi가 해가 없거나
갭이 ALNS 시드 평균보다 크면 "휴리스틱 필요". 상한은 E12와 E13의 Gurobi 상한 중 가장 작은 것.

사용 (저장소 루트에서, 고용량 CPU 세션):
    python experiments/run_e13.py        # 프로세스가 죽으면 다시 실행하면 그 칸을 crashed로 적고 넘어간다
결과: experiments/results/E13/results.jsonl, gurobi_logs/
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_e12 import (LADDER, POOL, best_at, factor_name, grid, key, make, max_rss_gb,  # noqa: E402
                     stats)

from aeos.greedy import KEYS, greedy_schedule  # noqa: E402
from aeos.gurobi_log import parse_file  # noqa: E402
from aeos.instance import load_eosbench_multi  # noqa: E402
from aeos.network import build_network  # noqa: E402

OUT = ROOT / "experiments" / "results" / "E13"
VARIANTS = {
    "clique": dict(start=False, params={}),
    "clique_start": dict(start=True, params={"MIPFocus": 1}),
}


def presolve_stats(log: Path) -> dict:
    text = log.read_text() if log.exists() else ""
    times = [float(x) for x in re.findall(r"^Presolve time: ([\d.]+)s", text, re.M)]
    rows = re.findall(r"^Presolved: (\d+) rows, (\d+) columns, (\d+) nonzeros", text, re.M)
    out = dict(presolve_s=round(sum(times), 1) if times else None)
    if rows:
        out.update(presolved_rows=int(rows[-1][0]), presolved_cols=int(rows[-1][1]), presolved_nnz=int(rows[-1][2]))
    return out


def run_variant(inst, net, net_build_s: float, job: dict, name: str, greedy, greedy_s: float) -> dict:
    from aeos.mip import solve as mip_solve
    v = VARIANTS[name]
    log = OUT / "gurobi_logs" / f"{key(job)}_{name}.log"
    log.unlink(missing_ok=True)
    trace: list = []
    r = mip_solve(inst, "clique", dt=job["dt"], time_limit=job["mip_time_limit"], threads=job["threads"],
                  network=net, log_file=log, trace=trace, start=greedy.solution() if v["start"] else None,
                  params=v["params"])
    g = parse_file(log)
    offset = net_build_s + r.build_time + (greedy_s if v["start"] else 0.0)
    first = next((t for t, b, _ in trace if b is not None), None)
    bound = min((bd for _, _, bd in trace), default=r.bound)
    has_sol = r.objective == r.objective
    return dict(
        best=r.objective if has_sol else None, bound=bound, mip_gap_pct=round(100 * r.gap, 3) if has_sol else None,
        status=r.status, solve_s=round(r.runtime, 1), model_build_s=round(r.build_time, 1),
        net_build_s=round(net_build_s, 1), greedy_s=round(greedy_s, 1) if v["start"] else None,
        n_vars=r.n_vars, n_constrs=r.n_constrs, feasible=r.evaluation.feasible if has_sol else None,
        first_incumbent_s=round(first + offset, 1) if first is not None else None,
        best_at=best_at([t for t, _, _ in trace], [b for _, b, _ in trace], offset=offset),
        trace=[(round(t + offset, 1), b, round(bd, 2)) for t, b, bd in trace],
        root_lp=g["root_lp"], root_bound=g["root_bound"], bb_nodes=g["bb_nodes"], **presolve_stats(log),
        max_rss_gb=max_rss_gb(),
    )


def rkey(k: str, method: str) -> str:
    return f"{k}|{method}"


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[12, 24, 48])
    ap.add_argument("--sats", nargs="+", default=list(LADDER), choices=list(LADDER))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--mip-time-limit", type=float, default=600.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    # E12의 grid를 그대로 쓴다 (요청 3000건, 전력 ×1, Δt=10초, 시작 0시)
    args.sizes, args.factors, args.start, args.dt, args.alns_time_limit = [3000], [1], 0, 10.0, 300.0
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [p for p in POOL if not p.exists()]
    if missing:
        sys.exit(f"잘라 낸 데이터가 없다: {missing[0]}")
    res_path, started_path = OUT / "results.jsonl", OUT / "started.txt"
    done = set()
    if res_path.exists():
        done = {rkey(r["key"], r["method"]) for r in map(json.loads, res_path.read_text().splitlines()) if r}
    crashed = set()
    if started_path.exists():
        crashed = {s.strip() for s in started_path.read_text().splitlines() if s.strip()} - done

    jobs = grid(args)
    print(f"칸 {len(jobs)}개, 이미 끝난 기록 {len(done)}줄, 지난번에 죽은 풀이 {len(crashed)}개", flush=True)
    pool, pool_h = None, None
    with open(res_path, "a") as f:
        def emit(row):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        for i, job in enumerate(jobs, 1):
            k = key(job)
            todo = [v for v in args.variants if rkey(k, v) not in done]
            if not todo:
                continue
            base = dict(job, power_factor=factor_name(job["power_factor"]), key=k)
            for v in [v for v in todo if rkey(k, v) in crashed]:
                emit(dict(base, method=v, status="crashed"))
                print(f"[{i}] {k} {v} CRASHED (지난 실행에서 프로세스 종료)", flush=True)
            todo = [v for v in todo if rkey(k, v) not in crashed]
            if not todo:
                continue
            if pool_h != job["horizon_h"]:
                t0, pool = time.time(), None
                pool = load_eosbench_multi(POOL, satellites=LADDER["S16"], start_h=job["start_h"],
                                           end_h=job["start_h"] + job["horizon_h"])
                pool_h = job["horizon_h"]
                print(f"풀 읽기 {pool_h}h: 요청 {pool.n_tasks}건, {time.time() - t0:.0f}초", flush=True)
            inst = make(pool, job)
            t0 = time.time()
            net = build_network(inst, job["dt"])
            net_build_s = time.time() - t0
            base.update(stats(inst), n_nodes=net.n_nodes)
            t0 = time.time()
            greedy = max((greedy_schedule(inst, kk) for kk in KEYS), key=lambda s: s.profit)
            greedy_s = time.time() - t0
            print(f"[{i}/{len(jobs)}] {k} nodes={net.n_nodes} greedy={greedy.profit:.0f} ({greedy_s:.1f}s)", flush=True)
            for v in todo:
                with open(started_path, "a") as s:
                    s.write(rkey(k, v) + "\n")
                t0 = time.time()
                try:
                    row = run_variant(inst, net, net_build_s, job, v, greedy, greedy_s)
                except Exception as e:  # noqa: BLE001
                    row = dict(status="failed", error=repr(e))
                emit(dict(base, method=v, wall_s=round(time.time() - t0, 1), **row))
                print(f"    {v} {row.get('status')} best={row.get('best')} bound={row.get('bound')} "
                      f"first={row.get('first_incumbent_s')}s @60={row.get('best_at', {}).get('60')} "
                      f"@300={row.get('best_at', {}).get('300')} build={row.get('model_build_s')}s "
                      f"rows={row.get('n_constrs')} presolve={row.get('presolve_s')}s rss={row.get('max_rss_gb')}GB "
                      f"{row.get('error', '')}", flush=True)
            del net
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
