"""E21 판정 (experiment.md의 미리 정한 기준). 사용: python experiments/summarize_e21.py experiments/results/E21"""
import json, sys
from pathlib import Path
from statistics import mean
R = [json.loads(l) for p in sorted(Path(sys.argv[1]).glob("target_p*.jsonl")) for l in p.read_text().splitlines() if l]
get = {(r["horizon_h"], r["start_h"], r["target"], r["rep"], r["time_limit"]): r for r in R}
print(f"rows {len(R)}/24")
INST = ((24, 0), (24, 24), (48, 0))
print("인스턴스 | 목표 | 60초 갭 | 300초 갭 | 상한 (기준 대비 %) 60 / 300 | 반복 60 / 300 | L-목표≤0 | 일찍 끝남 | 마지막 목표 60 / 300")
for h, s in INST:
    for t, k in (("best", 0), ("best", 1), ("grid", 0), ("greedy", 0)):
        a, b = get.get((h, s, t, k, 60)), get.get((h, s, t, k, 300))
        f = lambda r, x, fmt="{:.3f}": fmt.format(r[x]) if r else "-"
        print(f"{h}h {s}시 | {t}{k} | {f(a,'gap')} | {f(b,'gap')} | {f(a,'ub_gap','{:.2f}')} / {f(b,'ub_gap','{:.2f}')} | "
              f"{f(a,'iterations','{}')} / {f(b,'iterations','{}')} | {(a or {}).get('n_nonpos','-')}/{(b or {}).get('n_nonpos','-')} | "
              f"{(a or {}).get('stopped_early','-')}/{(b or {}).get('stopped_early','-')} | {f(a,'final_target','{:.0f}')} / {f(b,'final_target','{:.0f}')}")
def g(h, s, t, k, T):
    r = get.get((h, s, t, k, T)); return r["gap"] if r else None
for T in (60, 300):
    b0 = [g(24, s, "best", 0, T) for s in (0, 24)]; b1 = [g(24, s, "best", 1, T) for s in (0, 24)]
    gr = [g(24, s, "grid", 0, T) for s in (0, 24)]; gd = [g(24, s, "greedy", 0, T) for s in (0, 24)]
    if None in b0 + b1 + gr:
        print(f"{T}초: 24h 행이 아직 다 없다"); continue
    noise = mean(abs(x - y) for x, y in zip(b0, b1))
    best = mean((x + y) / 2 for x, y in zip(b0, b1))
    diff = mean(gr) - best
    th = max(0.05, 2 * noise)
    line = f"{T}초 (24h 두 인스턴스 평균): best {best:.3f} (반복 {mean(b0):.3f} / {mean(b1):.3f}, 잡음 {noise:.3f}), grid {mean(gr):.3f}, 차이 {diff:+.3f}%p"
    if None not in gd: line += f", greedy {mean(gd):.3f} ({mean(gd) - best:+.3f}%p)"
    print(line)
    if T == 60:
        print(f"  Q1 기준 max(0.05, 2×잡음) = {th:.3f}%p → " + ("격자 목표는 LR-DP를 느리게 한다" if diff >= th else "격자 목표로 써도 된다"))
