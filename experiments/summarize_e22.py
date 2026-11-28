"""E22 판정 (experiment.md의 미리 정한 기준). 사용: python experiments/summarize_e22.py experiments/results/E22"""
import json, sys
from pathlib import Path
from statistics import mean
R = [json.loads(l) for p in sorted(Path(sys.argv[1]).glob("primal_p*.jsonl")) for l in p.read_text().splitlines() if l]
get = {(r["horizon_h"], r["start_h"], r["variant"], r["rep"], r["time_limit"]): r for r in R}
print(f"rows {len(R)}/36, 모두 가능: {all(r['feasible'] for r in R)}")
INST = ((24, 0), (24, 24), (48, 0))
VARIANTS = (("base", 0), ("base", 1), ("xbar", 0), ("profit", 0), ("nofill", 0), ("exact", 0))
NAME = {"xbar": "x̄ 순서만", "profit": "x̄×이익 순서만", "nofill": "탐욕 채우기 끔", "exact": "시각 옮기기 끔"}
f = lambda r, x, fmt="{:.3f}": fmt.format(r[x]) if r else "-"  # noqa: E731
print("인스턴스 | 변형 | 이익 60 / 300 | 갭 60 / 300 | 상한 (기준 대비 %) 60 / 300 | 반복 60 / 300 | 가능해 단계 초 60 / 300")
for h, s in INST:
    for v, k in VARIANTS:
        a, b = get.get((h, s, v, k, 60)), get.get((h, s, v, k, 300))
        print(f"{h}h {s}시 | {v}{k} | {f(a,'best','{:.0f}')} / {f(b,'best','{:.0f}')} | {f(a,'gap')} / {f(b,'gap')} | "
              f"{f(a,'ub_gap','{:.2f}')} / {f(b,'ub_gap','{:.2f}')} | {f(a,'iterations','{}')} / {f(b,'iterations','{}')} | "
              f"{f(a,'primal_s','{:.1f}')} / {f(b,'primal_s','{:.1f}')}")


def g(s, v, k, T, x="gap"):
    r = get.get((24, s, v, k, T))
    return r[x] if r else None


for T in (60, 300):
    b0, b1 = [g(s, "base", 0, T) for s in (0, 24)], [g(s, "base", 1, T) for s in (0, 24)]
    if None in b0 + b1:
        print(f"{T}초: 기준 행이 아직 다 없다")
        continue
    noise = mean(abs(x - y) for x, y in zip(b0, b1))
    base = mean((x + y) / 2 for x, y in zip(b0, b1))
    th = max(0.05, 2 * noise)
    ub = mean((g(s, "base", 0, T, "ub_gap") + g(s, "base", 1, T, "ub_gap")) / 2 for s in (0, 24))
    print(f"\n{T}초 (24h 두 인스턴스 평균): 기준 갭 {base:.3f} (반복 {mean(b0):.3f} / {mean(b1):.3f}, 잡음 {noise:.3f}), "
          f"상한 {ub:+.2f}%, 판정 폭 max(0.05, 2×잡음) = {th:.3f}%p")
    for v in ("xbar", "profit", "nofill", "exact"):
        gv = [g(s, v, 0, T) for s in (0, 24)]
        if None in gv:
            print(f"  {NAME[v]}: 행이 아직 없다")
            continue
        d = mean(gv) - base
        uv = mean(g(s, v, 0, T, "ub_gap") for s in (0, 24))
        verdict = ("그 부분이 기여한다" if d >= th else "빼는 편이 낫다" if d <= -th else "차이 없음")
        print(f"  {NAME[v]}: 갭 {mean(gv):.3f} ({d:+.3f}%p) 상한 {uv:+.2f}% ({uv - ub:+.2f}%p)"
              + (f" → {verdict}" if T == 60 else ""))
