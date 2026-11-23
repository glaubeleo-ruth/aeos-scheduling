"""실험 E15: 본 비교. 주 문제 (위성 16대, 요청 3000건, 전력 ×1, Δt=10초)의 인스턴스 집합에서
탐욕, ALNS, LR-DP, Gurobi를 같은 시간 예산 (60, 300초)으로 비교한다.

인스턴스 (시작 시각을 바꿔 7일 데이터에서 잘라 냄):
- 24시간: 0, 24, 48, 72, 96, 120시 시작 (6개)
- 48시간: 0, 48, 96시 시작 (3개)

인스턴스마다 차례로 (서로 CPU를 다투지 않게):
- greedy: 탐욕 4종 중 최고
- ALNS: 시드 5개, 각 300초, 1스레드, 병렬 프로세스 5개
- LRDP-1, LRDP-8: LR-DP (src/aeos/lrdp.py, 기본 설정) 300초, numba 1스레드 / 8스레드. 결정적이라 시드 없음.
  네트워크 구성 시간도 300초에 들어간다. 기록에서 60초의 값을 읽는다 (60초에 멈춘 실행과 같다: 시간 한도는 끝내는 시각만 정한다)
- GRB: Gurobi 묶은 클리크 모형 + 탐욕 시작해 + MIPFocus=1 (E13의 clique_start), 8스레드, 기본 1200초.
  기록에서 60, 300초의 값을 읽고 (시간 예산 기준), 최종 값과 상한은 기준값으로 쓴다 (E14를 겸함)

갭의 기준 상한 = 그 인스턴스의 Gurobi 상한과 LR-DP 상한 중 작은 것 (둘 다 Δt=10초 격자의 상한).
판정 (실행 전에 정함, experiment.md에도 적음): T = 60, 300초마다 인스턴스 9개의 평균 갭을 비교한다.
LR-DP (1스레드)가 ALNS (시드 5개 평균)보다 평균 갭이 작고, 인스턴스 9개 중 7개 이상에서 갭이 작으면 "LR-DP가 낫다".

사용 (저장소 루트에서, 고용량 CPU 세션):
    python scripts/fetch_data.py output_s20 output_re_s20
    python scripts/slice_data.py --end-h 144 output_s20 output_re_s20
    python experiments/run_e15.py --horizons 24     # 세션 하나
    python experiments/run_e15.py --horizons 48     # 다른 세션
결과: experiments/results/E15/results.jsonl, gurobi_logs/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import run_e13  # noqa: E402
from run_e12 import LADDER, POOL, best_at, factor_name, key, make, max_rss_gb, run_alns, stats  # noqa: E402

from aeos.greedy import KEYS, greedy_schedule  # noqa: E402
from aeos.instance import load_eosbench_multi  # noqa: E402
from aeos.network import build_network  # noqa: E402

OUT = ROOT / "experiments" / "results" / "E15"
STARTS = {24: [0, 24, 48, 72, 96, 120], 48: [0, 48, 96]}


def min_at(times, values, offset=0.0) -> dict:
    """T초까지 나온 값 가운데 가장 작은 것 (상한 기록용)."""
    out = {}
    for T in (10, 30, 60, 120, 300, 600):
        vals = [v for t, v in zip(times, values) if t + offset <= T and v is not None]
        out[str(T)] = min(vals) if vals else None
    return out


def run_lrdp(inst, threads: int, time_limit: float) -> dict:
    from aeos.lrdp import solve
    r = solve(inst, time_limit=time_limit, threads=threads)
    H = r.history
    mask = lambda d: {T: (v if float(T) <= time_limit else None) for T, v in d.items()}  # noqa: E731  돌리지 않은 예산은 비운다
    return dict(best=r.best_profit, upper_bound=r.upper_bound, self_gap_pct=round(100 * r.gap, 3),
                iterations=r.iterations, runtime=round(r.runtime, 1), feasible=r.evaluation.feasible,
                best_at=mask(best_at(H["time"], H["lower"])), ub_at=mask(min_at(H["time"], H["upper"])),
                build_s=round(H["build_s"], 1), dp_s=round(H["dp_s"], 1), primal_s=round(H["primal_s"], 1),
                max_rss_gb=max_rss_gb())


def rkey(k: str, method: str) -> str:
    return f"{k}|{method}"


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[24, 48])
    ap.add_argument("--starts", type=int, nargs="+", default=None, help="시작 시각 (기본: 기간마다 STARTS)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--time", type=float, default=300.0, help="ALNS, LR-DP의 시간 한도")
    ap.add_argument("--mip-time-limit", type=float, default=1200.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--sizes", type=int, default=3000)
    ap.add_argument("--no-mip", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    OUT = args.out
    run_e13.OUT = OUT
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

    jobs = [dict(horizon_h=h, start_h=s, sats="S16", M=args.sizes, power_factor=1, dt=10.0,
                 mip_time_limit=args.mip_time_limit, threads=args.threads)
            for h in args.horizons for s in (args.starts or STARTS[h])]
    methods = ["greedy"] + [f"ALNS|{s}" for s in range(args.seeds)] + ["LRDP-1", "LRDP-8"]
    methods += [] if args.no_mip else ["GRB"]
    print(f"인스턴스 {len(jobs)}개, 이미 끝난 기록 {len(done)}줄, 지난번에 죽은 실행 {len(crashed)}개", flush=True)
    with open(res_path, "a") as f:
        def emit(row):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        def started(m):
            with open(started_path, "a") as s:
                s.write(rkey(k, m) + "\n")

        for i, job in enumerate(jobs, 1):
            k = key(job)
            todo = [m for m in methods if rkey(k, m) not in done]
            if not todo:
                continue
            base = dict(job, power_factor=factor_name(job["power_factor"]), key=k, time_limit=args.time)
            for m in [m for m in todo if rkey(k, m) in crashed]:
                emit(dict(base, method=m, status="crashed"))
                print(f"[{i}] {k} {m} CRASHED", flush=True)
            todo = [m for m in todo if rkey(k, m) not in crashed]
            if not todo:
                continue
            t0 = time.time()
            pool = load_eosbench_multi(POOL, satellites=LADDER["S16"], start_h=job["start_h"],
                                       end_h=job["start_h"] + job["horizon_h"])
            inst = make(pool, job)
            del pool
            base.update(stats(inst))
            print(f"[{i}/{len(jobs)}] {k} tasks={inst.n_tasks} demand/supply={base['demand_ratio']} "
                  f"(load {time.time() - t0:.0f}s)", flush=True)
            t0 = time.time()
            greedy = max((greedy_schedule(inst, kk) for kk in KEYS), key=lambda s: s.profit)
            greedy_s = time.time() - t0
            if "greedy" in todo:
                emit(dict(base, method="greedy", best=greedy.profit, wall_s=round(greedy_s, 1)))
                print(f"    greedy {greedy.profit:.0f}", flush=True)
            seeds = [int(m.split("|")[1]) for m in todo if m.startswith("ALNS|")]
            if seeds:
                for m in (f"ALNS|{s}" for s in seeds):
                    started(m)
                for r in run_alns(inst, seeds, args.time):
                    emit(dict(base, method=f"ALNS|{r['seed']}", **r))
                    print(f"    ALNS seed={r['seed']} best={r['best']:.0f} @60={r['best_at']['60']} "
                          f"@300={r['best_at']['300']} iters={r['iterations']}", flush=True)
            for m, th in (("LRDP-1", 1), ("LRDP-8", args.threads)):
                if m not in todo:
                    continue
                started(m)
                try:
                    row = run_lrdp(inst, th, args.time)
                except Exception as e:  # noqa: BLE001
                    row = dict(status="failed", error=repr(e))
                emit(dict(base, method=m, **row))
                print(f"    {m} best={row.get('best')} UB={row.get('upper_bound')} @60={row.get('best_at', {}).get('60')} "
                      f"@300={row.get('best_at', {}).get('300')} iters={row.get('iterations')} {row.get('error', '')}",
                      flush=True)
            if "GRB" in todo:
                started("GRB")
                t0 = time.time()
                net = build_network(inst, job["dt"])
                net_build_s = time.time() - t0
                try:
                    row = run_e13.run_variant(inst, net, net_build_s, job, "clique_start", greedy, greedy_s)
                except Exception as e:  # noqa: BLE001
                    row = dict(status="failed", error=repr(e))
                emit(dict(base, method="GRB", **row))
                print(f"    GRB {row.get('status')} best={row.get('best')} bound={row.get('bound')} "
                      f"@60={row.get('best_at', {}).get('60')} @300={row.get('best_at', {}).get('300')} "
                      f"rss={row.get('max_rss_gb')}GB {row.get('error', '')}", flush=True)
                del net
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
