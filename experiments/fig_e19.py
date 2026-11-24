"""보고서 D.6절의 그림 (E19, 휴리스틱과 MIP를 함께 쓰기): 그림 22 (LR-DP 해를 Gurobi 시작해로), 23 (fix-and-optimize).
fig_cd.py figures --only e19에서 부른다. 결과 파일이 없는 그림은 건너뛴다."""
from __future__ import annotations

import json

import numpy as np

from fig_e18 import e17_ub, rows
from fig_report import C_ALNS, C_GRB, C_GREEDY, C_LRDP, C_MUTED, OUT, ROOT

E17 = ROOT / "experiments" / "results" / "E17"
E19 = ROOT / "experiments" / "results" / "E19"


def _step(trace, ub, t_end):
    """trace [(t, best, bound)] → 계단 그래프용 (t, 갭%). 해가 없는 동안은 그리지 않는다."""
    ts, gs = [], []
    for t, b, _ in trace:
        if b is None or b != b or b <= 0:
            continue
        ts.append(t)
        gs.append(100 * (ub - b) / ub)
    if ts:
        ts.append(t_end)
        gs.append(gs[-1])
    return ts, gs


def warm_table():
    w = rows(E19 / "warm.jsonl")
    if not w:
        return None
    e17 = {r["key"].split("_S16")[0]: r for r in rows(E17 / "results.jsonl") if r["method"] == "GRB"}
    ub = e17_ub()
    out = []
    for r in sorted(w, key=lambda r: int(r["instance"].split("_s")[1])):
        k = r["instance"]
        g = e17.get(k)
        row = dict(instance=k, ub=ub[k], lrdp=r["lrdp_best"], start=r["start_value"], warm=r, greedy=g)
        for T in ("300", "600", "1200", "1500"):
            row[f"warm_{T}"] = r["best_at"].get(T)
            row[f"greedy_{T}"] = g["best_at"].get(T) if g else None
        out.append(row)
    return out


def fig_warm(plt):
    t = warm_table()
    if t is None:
        return None
    fig, axs = plt.subplots(1, len(t), figsize=(4.6 * len(t), 3.9), sharey=True, squeeze=False)
    axs = axs[0]
    for ax, row in zip(axs, t):
        ub = row["ub"]
        end = max(row["warm"]["trace"][-1][0] if row["warm"]["trace"] else 0,
                  row["greedy"]["trace"][-1][0] if row["greedy"] else 0) + 30
        if row["greedy"]:
            ts, gs = _step(row["greedy"]["trace"], ub, end)
            ax.step(ts, gs, where="post", color=C_GREEDY, lw=1.8, label="Gurobi, 탐욕 시작해 (E17)")
        ts, gs = _step(row["warm"]["trace"], ub, end)
        ax.step(ts, gs, where="post", color=C_GRB, lw=1.8, label="Gurobi, LR-DP 시작해 (E19)")
        lg = 100 * (ub - row["lrdp"]) / ub
        ax.axhline(lg, color=C_LRDP, ls="--", lw=1.2, label="LR-DP 60초 해 (시작해로 준 것)")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_yticks([0, 0.1, 0.3, 1, 3, 10], ["0", "0.1", "0.3", "1", "3", "10"])
        ax.set_ylim(-0.01, 12)
        ax.set_xlim(0, end)
        ax.set_xlabel("벽시계 시간 (초, 모형 구성 포함)", fontsize=9)
        ax.set_title(row["instance"].replace("_s", " ") + "시", loc="left", fontsize=11)
    axs[0].set_ylabel("기준 상한 대비 갭 (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=8.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.01, "자료: experiments/results/E19/warm.jsonl, E17/results.jsonl (Colab CPU 8코어, Gurobi 8스레드, MIPFocus=1, 1200초). "
             "선이 없는 구간은 Gurobi가 아직 해를 갖지 못한 시간이다.", fontsize=8, color=C_MUTED)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "fig22_warm.png", dpi=170)
    plt.close(fig)
    return [{k: v for k, v in r.items() if k not in ("warm", "greedy")} for r in t]


ARMS = [("lrdp300", "LR-DP 300초", C_LRDP, "o"), ("lrdp60+fo240", "LR-DP 60초 + 구간 MIP 240초", C_GRB, "s"),
        ("lrdp300+fo300", "LR-DP 300초 + 구간 MIP 300초 (총 600초)", C_ALNS, "D")]


def fixopt_table():
    f = rows(E19 / "fixopt.jsonl")
    if not f:
        return None
    ub = e17_ub()
    g = {}
    for r in f:
        g.setdefault(r["instance"], {})[r["arm"]] = 100 * (ub[r["instance"]] - r["best"]) / ub[r["instance"]]
    return g, f


def fig_fixopt(plt):
    t = fixopt_table()
    if t is None:
        return None
    g, f = t
    keys = sorted(g, key=lambda k: int(k.split("_s")[1]))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), width_ratios=[1.25, 1])
    ax = axs[0]
    for i, k in enumerate(keys):
        for arm, label, c, m in ARMS:
            if arm in g[k]:
                ax.scatter([g[k][arm]], [i], color=c, marker=m, s=46, zorder=3, label=label if i == 0 else None)
    ax.set_yticks(range(len(keys)), [k.replace("_s", " ") + "시" for k in keys])
    ax.invert_yaxis()
    ax.set_xlabel("기준 상한 대비 갭 (%)")
    ax.set_title("인스턴스별 최종 갭 (1스레드)", loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
    # 오른쪽: 0시 인스턴스의 시간별 갭
    ax = axs[1]
    k0 = keys[0]
    ub = e17_ub()[k0]
    for arm, label, c, m in ARMS:
        r = next((r for r in f if r["instance"] == k0 and r["arm"] == arm), None)
        if r is None:
            continue
        pts = {int(T): v for T, v in r["lrdp_at"].items() if v}
        for T, v in (r.get("fo_at") or {}).items():
            if v:
                pts[int(T)] = max(v, pts.get(int(T), 0))
        Ts = sorted(pts)
        ax.plot(Ts, [100 * (ub - pts[T]) / ub for T in Ts], marker=m, ms=4.5, lw=1.5, color=c, label=label)
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 60, 120, 300, 600], ["10", "30", "60", "120", "300", "600"])
    ax.set_xlabel("시간 (초)", fontsize=9)
    ax.set_title(f"{k0.replace('_s', ' ')}시: 시간에 따른 갭", loc="left", fontsize=11)
    ax.axvline(60, color=C_MUTED, ls="--", lw=1)
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=8.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.01, "자료: experiments/results/E19/fixopt.jsonl (Colab CPU, 모두 1스레드). 구간 MIP: 120분 구간을 풀어 주고 Gurobi로 한 번 20초까지 푼다. "
             "기준 상한은 E17.", fontsize=8, color=C_MUTED)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "fig23_fixopt.png", dpi=170)
    plt.close(fig)
    return {k: {a: round(v, 3) for a, v in d.items()} for k, d in g.items()}


def draw(plt):
    print("warm", json.dumps(fig_warm(plt), ensure_ascii=False, default=float))
    print("fixopt", fig_fixopt(plt))
