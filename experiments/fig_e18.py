"""보고서 C·D절의 실험 그림: 그림 15 (파라미터 민감도, E18 A), 18 (본 비교, E17), 19 (최적해 비교, E18 B),
21 (시나리오, E18 C). fig_cd.py figures에서 부른다. 결과 파일이 없는 그림은 건너뛴다."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fig_report import C_ALNS, C_BAD, C_GRB, C_GREEDY, C_INK, C_LRDP, C_MUTED, OUT, ROOT

E17 = ROOT / "experiments" / "results" / "E17"
E18 = ROOT / "experiments" / "results" / "E18"
C_OK = "#3f7a52"


def rows(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def e17_ub():
    return {f"{d['k'][0]}h_s{d['k'][1]}": d["ub"] for d in json.loads((E17 / "summary.json").read_text())}


# ---------------------------------------------------------------- 그림 15: 파라미터 민감도

GROUPS = [
    ("굴절 계수", "deflect", [("deflect0", 0.0), ("deflect0.3", 0.3), ("default", 0.5), ("deflect0.7", 0.7), ("deflect0.9", 0.9)]),
    ("평균 가중치 α", "average", [("avg0", 0.0), ("avg0.03", 0.03), ("default", 0.1), ("avg0.3", 0.3)]),
    ("가능해 주기 (반복)", "primal_every", [("primal1", 1), ("default", 3), ("primal10", 10)]),
    ("보폭 계수 θ0", "theta0", [("theta0.5", 0.5), ("default", 1.0), ("theta2", 2.0)]),
    ("인내 (반복)", "patience", [("patience2", 2), ("default", 5), ("patience10", 10)]),
]


def ablation_table():
    rs = rows(E18 / "ablation.jsonl")
    if not rs:
        return None
    ub = e17_ub()
    g = {}
    for r in rs:
        v = r["best_at"].get("60")
        if v is None:
            continue
        g.setdefault(r["config"], {})[r["instance"]] = 100 * (ub[r["instance"]] - v) / ub[r["instance"]]
    return g, rs


def fig_ablation(plt):
    t = ablation_table()
    if t is None:
        return None
    g, rs = t
    insts = sorted({r["instance"] for r in rs}, key=lambda k: int(k.split("_s")[1]))
    fig, axs = plt.subplots(1, len(GROUPS) + 1, figsize=(15, 3.6), width_ratios=[1] * len(GROUPS) + [1.35])
    summary = {}
    for ax, (title, _, items) in zip(axs, GROUPS):
        xs, means = [], []
        for name, val in items:
            if name not in g:
                continue
            vals = [g[name][i] for i in insts if i in g[name]]
            xs.append(str(val))
            means.append(np.mean(vals))
            for i, ins in enumerate(insts):
                if ins in g[name]:
                    ax.scatter([len(xs) - 1], [g[name][ins]], s=12, color=C_GREEDY, zorder=2)
            summary[name] = np.mean(vals)
        cols = [C_LRDP if it[0] == "default" else "#9cc3ef" for it in items if it[0] in g]
        ax.bar(range(len(xs)), means, color=cols, width=0.65, zorder=1)
        ax.set_xticks(range(len(xs)), xs, fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("60초 갭 (%, 세 인스턴스 평균)")
    ymax = max(summary.values()) * 1.15
    for ax in axs[:len(GROUPS)]:
        ax.set_ylim(0, ymax)
    # 종료 시각: 기본값 300초 실행의 시간별 갭
    ax = axs[-1]
    ub = e17_ub()
    Ts = [10, 30, 60, 120, 300]
    marks = iter("os^")
    for r in sorted((r for r in rs if r["config"] == "default"), key=lambda r: int(r["instance"].split("_s")[1])):
        ins = r["instance"]
        ys = [100 * (ub[ins] - r["best_at"][str(T)]) / ub[ins] if r["best_at"].get(str(T)) else np.nan for T in Ts]
        ax.plot(Ts, ys, marker=next(marks), ms=4.5, lw=1.5, color=C_LRDP, alpha=0.75, label=ins.replace("_s", " ") + "시")
    ax.set_xscale("log")
    ax.set_xticks(Ts, [str(T) for T in Ts], fontsize=8)
    ax.axvline(60, color=C_MUTED, ls="--", lw=1)
    ax.axvline(300, color=C_MUTED, ls="--", lw=1)
    ax.set_xlabel("시간 한도 (초)", fontsize=9)
    ax.set_title("기본값: 시간에 따른 갭", loc="left", fontsize=10)
    ax.legend(fontsize=7)
    fig.text(0.01, 0.01, "자료: experiments/results/E18 (Colab CPU, LR-DP 1스레드, 24h 0·24·48시). 진한 막대 = 기본값, 회색 점 = 인스턴스 하나. "
             "기준 상한은 E17.", fontsize=8, color=C_MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig15_ablation.png", dpi=170)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------- 그림 18: 본 비교 (E17)

def fig_compare(plt):
    rs = rows(E17 / "results.jsonl")
    ub = e17_ub()
    keys = [f"24h_s{s}" for s in (0, 24, 48, 72, 96, 120)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, T in zip(axs, ("60", "300")):
        for i, k in enumerate(keys):
            m = [r for r in rs if r["key"].startswith(k + "_")]
            u = ub[k]
            al = [100 * (u - r["best_at"][T]) / u for r in m if r["method"].startswith("ALNS")]
            l1 = next(100 * (u - r["best_at"][T]) / u for r in m if r["method"] == "LRDP-1")
            l8 = next(100 * (u - r["best_at"][T]) / u for r in m if r["method"] == "LRDP-8")
            ax.plot([min(al), max(al)], [i, i], color=C_ALNS, lw=2, alpha=0.4)
            ax.scatter([np.mean(al)], [i], color=C_ALNS, s=46, zorder=3, label="ALNS (1스레드, 시드 5개 평균·범위)" if i == 0 else None)
            ax.scatter([l1], [i], color=C_LRDP, s=46, zorder=4, label="LR-DP (1스레드)" if i == 0 else None)
            ax.scatter([l8], [i], color=C_LRDP, s=46, marker="D", facecolor="white", zorder=4, label="LR-DP (8스레드)" if i == 0 else None)
            g = next(r for r in m if r["method"] == "GRB")
            gv = g["best_at"].get(T)
            txt = "해 없음" if gv is None else f"{100 * (u - gv) / u:.1f}%"
            ax.text(2.62, i, f"Gurobi {txt}", va="center", fontsize=8, color=C_GRB)
        ax.set_yticks(range(len(keys)), [k.replace("_s", " ") + "시" for k in keys])
        ax.invert_yaxis()
        ax.set_xlim(-0.05, 3.25)
        ax.set_xlabel("기준 상한 대비 갭 (%)")
        ax.set_title(f"{T}초 예산", loc="left", fontsize=11)
        ax.grid(axis="y", visible=False)
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=8.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.01, "자료: experiments/results/E17 (Colab CPU 8코어). Gurobi (8스레드)는 축 밖이라 오른쪽에 숫자로 적었다. "
             "48시간 3개는 Gurobi 상한이 없어 본문의 표에 값으로 적었다.", fontsize=8, color=C_MUTED)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "fig18_compare.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- 그림 19: 최적해 비교

def exact_table():
    rs = rows(E18 / "exact.jsonl")
    cells = {}
    for r in rs:
        c = cells.setdefault(r["cell"], {"info": r})
        c[r["key"].split("|", 1)[1]] = r
    return cells


def fig_exact(plt):
    cells = exact_table()
    if not cells:
        return None
    order = [c for c in cells if "GRB" in cells[c]]
    order.sort(key=lambda c: cells[c]["GRB"].get("n_nodes") or 0)
    fig, ax = plt.subplots(figsize=(11, 4.0))
    w = 0.26
    out = []
    for i, c in enumerate(order):
        g = cells[c]["GRB"]
        opt = g["best"]
        proved = g["status"] == "optimal"
        vals = []
        for j, (k, lab, col) in enumerate((("LRDP-1|60", "LR-DP 60초", C_LRDP), ("LRDP-1|300", "LR-DP 300초", "#9cc3ef"),
                                           ("ALNS", "ALNS 60초 (시드 3개 평균)", C_ALNS))):
            if k not in cells[c]:
                continue
            v = cells[c][k]["best"]
            gap = 100 * (opt - v) / opt
            vals.append(gap)
            ax.bar(i + (j - 1) * w, gap, width=w * 0.92, color=col, label=lab if i == 0 else None)
        t_opt = g.get("solve_s")
        ax.text(i, max(vals + [0]) + 0.05, f"Gurobi {'최적' if proved else '상한'} {opt:,.0f}\n({g['solve_s']:.0f}초)",
                ha="center", fontsize=7.5, color=C_GRB)
        out.append((c, opt, proved, g.get("solve_s"), g.get("n_nodes"), [round(v, 3) for v in vals]))
    ax.axhline(0, color=C_INK, lw=0.8)
    ax.set_ylim(top=max(max(o[5]) for o in out) * 1.25 + 0.1)
    ax.set_xticks(range(len(order)), [c.replace("_s0_", " ") + f"\n노드 {cells[c]['GRB'].get('n_nodes', 0) / 1e3:,.0f}k" for c in order],
                  fontsize=8)
    ax.set_ylabel("Gurobi 최적해 대비 갭 (%)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_title("정확해법으로 풀리는 작은 칸에서 최적해와의 차이", loc="left", fontsize=11)
    fig.text(0.01, 0.01, "자료: experiments/results/E18 (Colab CPU). Gurobi 8스레드, 한도 1200초, 클리크 모형으로 6칸 모두 최적을 증명했다 (괄호는 증명 시간). "
             "LR-DP와 ALNS는 1스레드.", fontsize=8, color=C_MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig19_exact.png", dpi=170)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 그림 21: 시나리오

def scenario_table():
    return {r["key"]: r for r in rows(E18 / "scenario.jsonl")}


def fig_scenario(plt):
    s = scenario_table()
    if "base|LRDP" not in s:
        return None
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    base = s["base|LRDP"]["best"]
    a = axs[0]
    if "fail|LRDP" in s:
        vals = [base, s["fail|keep"]["best"], s["fail|LRDP"]["best"]]
        labs = ["평소 계획", "고장 위성의\n촬영만 뺌", "60초 재계획"]
        a.bar(range(3), vals, color=[C_GREEDY, C_BAD, C_LRDP], width=0.6)
        for i, v in enumerate(vals):
            a.text(i, v + 20, f"{v:,.0f}", ha="center", fontsize=8.5)
        a.set_xticks(range(3), labs, fontsize=8.5)
        a.set_ylim(min(vals) * 0.97, base * 1.01)
        a.set_ylabel("우선순위 합")
        a.set_title("위성 한 대 (TERRASAR-X) 고장", loc="left", fontsize=10.5)
        a.grid(axis="x", visible=False)
    b = axs[1]
    if "urgent|LRDP" in s:
        k, r = s["urgent|keep"], s["urgent|LRDP"]
        n = k["n_urgent"]
        b.bar([0, 1], [k["urgent_served"], r["urgent_served"]], color=[C_GREEDY, C_ALNS], width=0.55)
        b.axhline(n, color=C_INK, ls="--", lw=0.9)
        b.text(1.45, n, f"긴급 요청 {n}건", fontsize=8, va="bottom", ha="right")
        for i, v in enumerate([k["urgent_served"], r["urgent_served"]]):
            b.text(i, v + 0.8, f"{v}건", ha="center", fontsize=9)
        b.set_xticks([0, 1], ["평소 계획 그대로", "60초 재계획"], fontsize=8.5)
        b.set_ylim(0, n * 1.15)
        b.set_ylabel("찍는 긴급 요청 수")
        b.set_title("튀르키예 지진 지역 800km 안 요청이 긴급", loc="left", fontsize=10.5)
        b.grid(axis="x", visible=False)
    c = axs[2]
    if "power2|LRDP|300" in s:
        vals = [base, s["power2|LRDP|60"]["best"], s["power2|LRDP|300"]["best"], s.get("power2|ALNS", {}).get("best", np.nan)]
        labs = ["10장\nLR-DP 60초", "20장\nLR-DP 60초", "20장\nLR-DP 300초", "20장\nALNS 300초"]
        c.bar(range(4), vals, color=[C_GREEDY, "#9cc3ef", C_LRDP, C_ALNS], width=0.6)
        for i, v in enumerate(vals):
            c.text(i, v + 20, f"{v:,.0f}", ha="center", fontsize=8.5)
        c.set_xticks(range(4), labs, fontsize=8)
        c.set_ylim(base * 0.97, max(vals) * 1.02)
        c.set_ylabel("우선순위 합")
        c.set_title("궤도당 촬영 한도 2배 (전력 ×2)", loc="left", fontsize=10.5)
        c.grid(axis="x", visible=False)
    fig.text(0.01, 0.01, "자료: experiments/results/E18 (Colab CPU, 24시간 0시, LR-DP 1스레드). 재계획은 긴급 재계획 예산인 60초.",
             fontsize=8, color=C_MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig21_scenario.png", dpi=170)
    plt.close(fig)
    return s


def draw(plt):
    print("ablation", fig_ablation(plt))
    fig_compare(plt)
    print("exact", fig_exact(plt))
    r = fig_scenario(plt)
    print("scenario", {k: (v.get("best"), v.get("urgent_served"), v.get("shots")) for k, v in (r or {}).items()})
