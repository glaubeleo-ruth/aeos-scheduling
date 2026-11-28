"""보고서 C·D절 그림.

    python experiments/fig_cd.py trace     # LR-DP를 1스레드 60초 돌리며 반복마다 기록 (맥북, 그림용, 약 2분)
    python experiments/fig_cd.py figures   # figures/fig14_flow.png, fig15_ablation.png, fig16_search.gif·png,
                                           # fig17_bounds.png, fig18_compare.png, fig19_exact.png, fig20_solution.png,
                                           # fig21_scenario.png (15, 18, 19, 21은 fig_e18.py), fig22_warm.png, fig23_fixopt.png (fig_e19.py)

탐색 과정 기록은 맥북에서 잰 것으로 그림용이다. 비교 수치는 Colab의 E17·E18 기록을 쓴다.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
os.environ.setdefault("AEOS_CITIES", "fixed")

from fig_report import (C_ALNS, C_BAD, C_GRB, C_GREEDY, C_GRID, C_INK, C_LRDP, C_MUTED, CACHE, OUT, JOB,  # noqa: E402
                        load_instance, load_solution, pick_pass, sat_label, setup_mpl, task_label)

TRACE = CACHE / "lrdp_trace_24h_s0.npz"
E17 = ROOT / "experiments" / "results" / "E17"
E18 = ROOT / "experiments" / "results" / "E18"
C_OK = "#3f7a52"


# ---------------------------------------------------------------- 탐색 기록

def cmd_trace(args):
    from aeos.lrdp import solve
    from aeos.network import build_network
    from aeos.instance import SATELLITE_OFFSET, ORBIT_OFFSET
    inst = load_instance()
    d, sol = load_solution(inst)
    sat, seg, _ = pick_pass(inst, sol)
    net = build_network(inst, JOB["dt"])
    t_lo, t_hi = seg[0][0] - 40, seg[-1][0] + 40
    sel = np.flatnonzero((net.orbit // ORBIT_OFFSET == sat) & (net.start >= t_lo) & (net.start <= t_hi))
    tid2i = {t.id: i for i, t in enumerate(inst.tasks)}
    snaps = dict(it=[], dp=[], xbar=[], best=[], L=[], ub=[], lb=[])
    cache = {}

    def cb(it, nodes, xbar, best, L, ub):
        m = np.zeros(net.n_nodes, bool)
        m[nodes] = True
        snaps["it"].append(it)
        snaps["dp"].append(m[sel])
        snaps["xbar"].append(xbar[sel].astype(np.float32))
        if cache.get("id") != id(best):  # 최선 가능해가 바뀔 때만 다시 계산 (기록 때문에 반복이 느려지지 않게)
            chosen = np.zeros(len(sel), bool)
            bt = {tid2i[o.task_id]: o.start for o in best.solution().observations}
            for k, v in enumerate(sel):
                t = int(net.task[v])
                if t in bt and abs(bt[t] - net.start[v]) < 5.0:
                    chosen[k] = True
            cache.update(id=id(best), chosen=chosen)
        snaps["best"].append(cache["chosen"])
        snaps["L"].append(L)
        snaps["ub"].append(ub)
        snaps["lb"].append(best.profit)

    r = solve(inst, time_limit=args.time, threads=1, network=net, callback=cb)
    H = r.history
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        TRACE, sel=sel, task=net.task[sel], start=net.start[sel] - seg[0][0], profit=net.profit[sel],
        it=np.array(snaps["it"]), dp=np.array(snaps["dp"]), xbar=np.array(snaps["xbar"]), best=np.array(snaps["best"]),
        L=np.array(snaps["L"]), ub=np.array(snaps["ub"]), lb=np.array(snaps["lb"]),
        h_time=np.array(H["time"][1:]), h_dup=np.array(H["dup_tasks"][1:]), h_over=np.array(H["over_orbits"][1:]),
        h_theta=np.array(H["theta"][1:]), final=r.best_profit, final_ub=r.upper_bound, iters=r.iterations,
        lam=H["lam"], mu=H["mu"], task_priority=np.array([t.priority for t in inst.tasks]))
    print("trace", r.iterations, r.best_profit, r.upper_bound, len(sel))


# ---------------------------------------------------------------- 그림 14: 알고리즘 흐름

def fig_flow(plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    # 폭 8.4인치 (PDF 본문 폭에 거의 그대로), 위 줄: ① → ② ⇄ ③, 아래 줄: 평가기 ← ④, ⑤
    fig = plt.figure(figsize=(8.4, 6.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 78)
    ax.axis("off")

    def box(x, y, w, h, title, body, col, fill=0.1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=col, ec="none", alpha=fill))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc="none", ec=col, lw=1.8))
        ax.text(x + 1.8, y + h - 3.0, title, fontsize=12.5, color=C_INK, va="center")
        ax.text(x + 1.8, y + h - 6.6, body, fontsize=10, color=C_INK, va="top", linespacing=1.5)

    def arrow(p, q, text="", tx=None, ty=None, col=C_MUTED, rad=0.0, ha="center"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=17, color=col, lw=1.8,
                                     connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text(tx, ty, text, fontsize=10, color=col, ha=ha, va="center")

    W, H = 29.5, 26.5
    X = (1, 35.25, 69.5)
    Y1, Y2 = 49, 14
    box(X[0], Y1, W, H, "① 준비", "네트워크 만들기 (노드 53만)\n가까운 간선만 계산해 저장\n탐욕 해 = 첫 가능해\n가격 λ, μ = 0", C_GREEDY)
    box(X[1], Y1, W, H, "② 위성별 경로 DP", "노드 가중치 =\n  우선순위 - λ(요청) - μ(궤도)\n위성 16대를 따로, 정확히 푼다\n(numba 병렬, 한 번 0.1~0.3초)\n→ 상한 L(λ, μ)", C_LRDP)
    box(X[2], Y1, W, H, "③ 가격 갱신", "두 번 찍힌 요청 → λ 올림\n10장 넘친 궤도 → μ 올림\n안 찍힌 요청 → λ 내림\n굴절 부분 경사 + Polyak 보폭", C_ALNS)
    box(X[0], Y2, W, H, "평가기 (aeos.evaluate)", "시간창 · 자세 전환 시간 ·\n요청당 1회 · 궤도당 10장을\n모두 다시 검사한다\n최선 가능해 = 하한", C_OK, fill=0.05)
    box(X[1], Y2, W, H, "④ 가능해 만들기", "3번에 한 번, DP 해들의 평균에서\n평균이 큰 노드부터 일정에 넣는다\n· 이미 찍은 요청은 건너뜀\n· 같은 시간창의 가장 가까운\n  1초 시각으로 옮김\n남은 요청은 탐욕으로 채운다", C_OK)
    box(X[2], Y2, W, H, "⑤ 끝", "시간 한도 (60·300초)\n또는 상한 = 가능해이면 멈춘다\n→ 최선 가능해와\n   상한을 낸다", C_INK, fill=0.05)
    ym = Y1 + H / 2
    arrow((X[0] + W + 0.3, ym), (X[1] - 0.3, ym))
    arrow((X[1] + W + 0.3, ym + 4), (X[2] - 0.3, ym + 4))
    arrow((X[2] - 0.3, ym - 4), (X[1] + W + 0.3, ym - 4), "반복", X[1] + W + (X[2] - X[1] - W) / 2, ym - 7.5, col=C_ALNS)
    arrow((X[1] + W / 2, Y1 - 0.3), (X[1] + W / 2, Y2 + H + 0.3), "DP 해", X[1] + W / 2 + 2, Y1 - 3.5, col=C_OK, ha="left")
    arrow((X[1] - 0.3, Y2 + H / 2), (X[0] + W + 0.3, Y2 + H / 2), col=C_OK)
    arrow((X[2] + W / 2, Y1 - 0.3), (X[2] + W / 2, Y2 + H + 0.3), "멈출 때", X[2] + W / 2 + 2, Y1 - 3.5, ha="left")
    ax.text(1, 8.4, "상한 (L의 최솟값)과 하한 (최선 가능해)이 함께 나와, 지금 해가 최적에서 얼마나 떨어져 있는지 언제든 안다.",
            fontsize=10, color=C_INK)
    ax.text(1, 4.0, "완화한 두 제약 (요청당 1회, 궤도당 10장)은 가격으로만 다루고,", fontsize=9.5, color=C_MUTED)
    ax.text(1, 0.8, "나머지 제약 (시간창, 자세 전환)은 DP의 간선에 이미 들어 있다.", fontsize=9.5, color=C_MUTED)
    fig.savefig(OUT / "fig14_flow.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- 그림 15: 탐색 과정 애니메이션, 그림 16: 상한·하한

def _gap_axis(b, its, ub, lb, ref_ub, *, L=None, fs=10):
    """상한과 가능해를 기준 상한 대비 %로 (위는 +, 아래는 -). symlog라 처음의 큰 상한과 끝의 작은 차이가 함께 보인다."""
    if L is not None:
        b.plot(its, 100 * (L - ref_ub) / ref_ub, color="#f3b38f", lw=0.9, label="이번 반복의 L")
    b.plot(its, 100 * (ub - ref_ub) / ref_ub, color=C_ALNS, lw=2.0, label="상한 (L의 최솟값)")
    b.plot(its, -100 * (ref_ub - lb) / ref_ub, color=C_LRDP, lw=2.0, label="최선 가능해")
    b.axhline(0, color=C_INK, lw=0.9, ls="--")
    b.set_yscale("symlog", linthresh=1)
    b.set_yticks([-3, -1, 0, 1, 3, 10, 30, 100], ["-3", "-1", "0", "+1", "+3", "+10", "+30", "+100"])
    b.set_ylim(-4, 130)
    b.set_ylabel("기준 상한 대비 (%)", fontsize=fs)
    b.tick_params(labelsize=fs - 0.5)


def fig_search(plt):
    from PIL import Image
    z = np.load(TRACE, allow_pickle=True)
    inst = load_instance()
    task, start, profit = z["task"], z["start"], z["profit"]
    its, dp, xbar, best = z["it"], z["dp"], z["xbar"], z["best"]
    L, ub, lb = z["L"], z["ub"], z["lb"]
    ref = json.loads((E17 / "summary.json").read_text())
    ref_ub = next(d["ub"] for d in ref if d["k"] == [24, 0])
    # 행: 앞 네 장 구간의 요청 (그림 10과 같음)
    keep = start <= (np.sort(start[best[-1]])[3] + 45 if best[-1].sum() >= 4 else 170)
    rows_t = sorted(set(task[keep].tolist()), key=lambda t: start[task == t].min())
    row = {t: r for r, t in enumerate(rows_t)}
    m = np.isin(task, rows_t) & keep
    xs, ys = start[m], np.array([row[t] for t in task[m]])
    labels = [f"{task_label(inst.tasks[t].id)} (p={inst.tasks[t].priority:g})" for t in rows_t]
    pick = sorted(set(list(range(0, min(len(its), 40))) + list(range(40, len(its), 3)) + [len(its) - 1]))
    seq = pick + [pick[-1]] * 10
    frames = []
    for fi, k in enumerate(seq):
        # 세로로 긴 판: 위는 경로 (크게), 아래는 상한·가능해와 범례. PDF 쪽 폭 (약 7인치)에 맞춰 글자를 키웠다
        fig = plt.figure(figsize=(9.6, 10.4), dpi=100)
        a = fig.add_axes([0.25, 0.37, 0.72, 0.555])
        a.set_ylim(len(rows_t) - 0.4, -0.8)
        a.set_xlim(xs.min() - 8, xs.max() + 8)
        a.grid(axis="y", visible=False)
        a.set_yticks(range(len(rows_t)), labels, fontsize=10.5)
        a.tick_params(axis="x", labelsize=10)
        a.set_xlabel("시각 (구간의 첫 촬영 기준, 초)", fontsize=11)
        xb = xbar[k][m]
        a.scatter(xs, ys, s=14, color="#d4d3ce", zorder=1)
        a.scatter(xs[xb > 0.01], ys[xb > 0.01], s=40 + 330 * xb[xb > 0.01], color=C_OK, alpha=0.35, lw=0, zorder=2)
        d_ = dp[k][m]
        a.scatter(xs[d_], ys[d_], s=60, marker="s", facecolor="none", edgecolor=C_ALNS, lw=1.8, zorder=3)
        b_ = best[k][m]
        if b_.any():
            o = np.argsort(xs[b_])
            a.plot(xs[b_][o], ys[b_][o], color=C_LRDP, lw=2.0, zorder=4)
            a.scatter(xs[b_], ys[b_], s=54, color=C_LRDP, edgecolor="white", lw=0.9, zorder=5)
        a.set_title(f"반복 {its[k]}: 위성 GAOFEN-10R이 서울 근처를 지나는 구간", loc="left", fontsize=13)
        # 아래 왼쪽: 상한과 가능해
        b = fig.add_axes([0.1, 0.095, 0.44, 0.19])
        _gap_axis(b, its[: k + 1], ub[: k + 1], lb[: k + 1], ref_ub)
        b.set_xlim(0, its[-1])
        b.set_xlabel("반복", fontsize=10)
        b.set_title("상한과 가능해", loc="left", fontsize=11.5)
        b.legend(fontsize=10, loc="upper right")
        # 아래 오른쪽: 지금 값과 범례
        fig.text(0.61, 0.285, f"상한 {ub[k]:,.0f}\n가능해 {lb[k]:,.0f}\n차이 {100 * (ub[k] - lb[k]) / ub[k]:.2f}%",
                 fontsize=14, color=C_INK, va="top", linespacing=1.55)
        from matplotlib.lines import Line2D
        handles = [
            Line2D([], [], ls="", marker="o", ms=5, color="#d4d3ce", label="촬영 기회 (노드, 10초 간격)"),
            Line2D([], [], ls="", marker="s", ms=9, mfc="none", mec=C_ALNS, mew=1.8,
                   label="이번 반복의 DP가 고른 노드\n(요청 중복·궤도 초과 허용)"),
            Line2D([], [], ls="", marker="o", ms=12, color=C_OK, alpha=0.45, mew=0,
                   label="DP 해들의 평균 (클수록 자주 뽑힘)"),
            Line2D([], [], color=C_LRDP, lw=2.0, marker="o", ms=6, mec="white", label="지금까지의 최선 가능해"),
        ]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.6, 0.18), frameon=False, fontsize=10.5,
                   labelspacing=0.9, handletextpad=0.6, borderaxespad=0)
        fig.text(0.02, 0.972, "LR-DP의 탐색 과정: 가격을 고칠 때마다 DP 해가 흔들리고, 그 평균이 하나의 경로로 모인다",
                 fontsize=13.5, color=C_INK, va="center")
        fig.text(0.02, 0.008, "24시간 0시 인스턴스, LR-DP 1스레드 60초 (맥북에서 기록, 그림용). 기준 상한은 E17의 14,785.",
                 fontsize=10, color=C_MUTED)
        if fi == len(seq) - 1:
            fig.savefig(OUT / "fig16_search.png", dpi=250)  # PDF용 고해상도 마지막 장면
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=135)  # GIF 폭 약 1300px
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    pal = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(OUT / "fig16_search.gif", save_all=True, append_images=pal[1:], duration=[140] * (len(pal) - 1) + [2500],
                loop=0, optimize=True)
    print("search frames", len(frames), "rows", len(rows_t))


def fig_bounds(plt):
    z = np.load(TRACE, allow_pickle=True)
    ref = json.loads((E17 / "summary.json").read_text())
    ref_ub = next(d["ub"] for d in ref if d["k"] == [24, 0])
    t = z["h_time"]
    its = np.arange(1, len(t) + 1)
    # 세 칸을 위아래로 쌓아 모두 본문 폭 전체를 쓴다 (나란히 두면 칸이 좁아 제목이 꺾이고 범례가 막대를 가린다)
    fig = plt.figure(figsize=(8.4, 11.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 0.9, 0.9], hspace=0.5, left=0.1, right=0.98, top=0.965, bottom=0.1)
    a = fig.add_subplot(gs[0])
    _gap_axis(a, its, z["ub"], z["lb"], ref_ub, fs=11)  # 이번 반복의 L은 이 실행에서 매번 새 상한이라 (차이 최대 0.04%) 상한과 겹친다
    a.set_xlim(0, its[-1] + 1)
    a.set_xlabel("반복", fontsize=11)
    a.legend(fontsize=10, loc="upper right")
    a.set_title("(가) 상한과 가능해가 기준 상한 쪽으로 모인다", loc="left", fontsize=12.5)
    gu = 100 * (z["ub"][-1] - ref_ub) / ref_ub
    gl = 100 * (ref_ub - z["lb"][-1]) / ref_ub
    a.annotate(f"60초 끝: 상한 +{gu:.1f}%", (its[-1], gu), xytext=(-12, -30), textcoords="offset points",
               ha="right", fontsize=10.5, color=C_ALNS, arrowprops=dict(arrowstyle="-", color=C_ALNS, lw=0.8))
    a.annotate(f"가능해 -{gl:.2f}%", (its[-1], -gl), xytext=(-12, -26), textcoords="offset points",
               ha="right", fontsize=10.5, color=C_LRDP, arrowprops=dict(arrowstyle="-", color=C_LRDP, lw=0.8))
    a.text(its[-1], 0.12, "기준 상한 ", fontsize=9.5, va="bottom", ha="right", color=C_INK)
    b = fig.add_subplot(gs[1])
    b.plot(its, z["h_dup"], color=C_ALNS, lw=1.6, label="두 번 이상 찍힌 요청 수")
    b.plot(its, z["h_over"], color=C_GRB, lw=1.6, label="10장을 넘긴 궤도 수")
    b.set_yscale("log")
    b.set_yticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    b.set_ylim(15, 700)
    b.yaxis.set_minor_formatter(plt.NullFormatter())
    b.set_xlabel("반복", fontsize=11)
    b.set_ylabel("DP 해의 위반 수 (개)", fontsize=11)
    b.tick_params(labelsize=10)
    b.legend(fontsize=9.5, loc="center right")
    b.set_xlim(0, its[-1] + 1)
    b.set_title("(나) 궤도 초과는 빨리 줄고, 요청 중복은 남는다", loc="left", fontsize=12.5)
    c = fig.add_subplot(gs[2])
    lam = z["lam"]
    pr = z["task_priority"]
    for p_, col in ((10, C_ALNS), (5, C_GREEDY), (1, C_LRDP)):
        v = lam[pr == p_]
        c.hist(v, bins=np.linspace(0, 10.5, 43), alpha=0.6, color=col, label=f"우선순위 {p_}")
    c.set_xlabel("마지막 반복의 요청 가격 λ (우선순위 점수)", fontsize=11)
    c.set_ylabel("요청 수 (개)", fontsize=11)
    c.set_yscale("log")
    c.tick_params(labelsize=10)
    c.legend(fontsize=10, loc="upper left", bbox_to_anchor=(0.41, 0.98), frameon=False)  # 막대가 낮은 λ 4~6 구간 위쪽
    c.set_title("(다) 가격 = 그 요청을 찍으려고 포기하는 우선순위 점수 (기회비용)", loc="left", fontsize=12.5)
    fig.text(0.01, 0.022, f"24h 0시, LR-DP 1스레드 60초 (맥북, 반복 {int(z['iters'])}번). 기준 상한 14,785 (E17).",
             fontsize=9.5, color=C_MUTED)
    fig.text(0.01, 0.005, "세로축: (가)는 0 근처를 늘린 로그 눈금, (나)·(다)는 로그 눈금.", fontsize=9.5, color=C_MUTED)
    fig.savefig(OUT / "fig17_bounds.png", dpi=250)
    plt.close(fig)
    print("bounds: final", float(z["final"]), float(z["final_ub"]), "iters", int(z["iters"]),
          "lam>0 share", float((lam > 1e-9).mean()))


# ---------------------------------------------------------------- 그림 17: 해 분석

def fig_solution(plt):
    from aeos.instance import satellite_of, local_time
    from aeos.transition import transition_time
    inst = load_instance()
    d, sol = load_solution(inst)
    chosen = {o.task_id for o in sol.observations}
    pr = np.array([t.priority for t in inst.tasks])
    got = np.array([t.id in chosen for t in inst.tasks])
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 7.8))
    axs = axs.ravel()
    a = axs[0]
    ps = np.arange(1, 11)
    rate = [100 * got[pr == p].mean() for p in ps]
    a.bar(ps, rate, color=C_LRDP, width=0.75)
    a.set_xticks(ps)
    a.set_ylim(0, 110)
    a.set_xlabel("우선순위")
    a.set_ylabel("찍은 비율 (%)")
    a.set_title("(가) 중요한 요청일수록 더 많이 찍는다", loc="left", fontsize=11.5)
    for p, v in zip(ps, rate):
        a.text(p, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=C_INK)
    a.grid(axis="x", visible=False)
    # 버린 요청의 이유: 시간창 수
    b = axs[1]
    nw = np.array([len(t.windows) for t in inst.tasks])
    bins = np.arange(0, 41, 2)
    b.hist(nw[got], bins=bins, color=C_LRDP, alpha=0.7, density=True, label="찍은 요청")
    b.hist(nw[~got], bins=bins, color=C_BAD, alpha=0.6, density=True, label="버린 요청")
    b.set_xlabel("요청 하나의 시간창 수")
    b.set_ylabel("비율")
    b.legend(fontsize=9.5)
    b.set_title("(나) 버린 요청은 기회가 적었다", loc="left", fontsize=11.5)
    # 연속 촬영 사이 여유 시간
    c = axs[2]
    by_sat = {}
    for o in sol.observations:
        w = inst.task(o.task_id).windows[o.window]
        by_sat.setdefault(satellite_of(w), []).append((o.start, o, w))
    slack, turn = [], []
    for s, lst in by_sat.items():
        lst.sort(key=lambda x: x[0])
        for (s0, o0, w0), (s1, o1, w1) in zip(lst, lst[1:]):
            if w0.orbit != w1.orbit:
                continue
            e0 = s0 + inst.task(o0.task_id).duration
            a0, a1 = np.array(w0.attitude(e0)), np.array(w1.attitude(s1))
            need = transition_time(float(np.abs(a1 - a0).sum()), inst.agility)
            turn.append(need)
            slack.append(s1 - e0 - need)
    slack = np.array(slack)
    c.hist(np.clip(slack, 0, 300), bins=np.arange(0, 301, 10), color=C_OK)
    c.set_xlabel("다음 촬영까지 남는 시간 (초, 300 이상은 300)", fontsize=10.5)
    c.set_ylabel("연속 촬영 쌍 수")
    c.set_title(f"(다) {100 * (slack < 10).mean():.0f}%는 여유 10초 미만 (빽빽하다)", loc="left", fontsize=11.5)
    # 위성별 촬영 수
    e = axs[3]
    names = inst.meta["satellites"]
    idx = inst.meta["satellite_index"]
    cnt = {s: len(v) for s, v in by_sat.items()}
    orbits = {}
    for t in inst.tasks:
        for w in t.windows:
            orbits.setdefault(satellite_of(w), set()).add(w.orbit)
    order = sorted(cnt, key=lambda s: -cnt[s])
    e.barh(range(len(order)), [cnt[s] for s in order], color=C_LRDP, height=0.7)
    e.barh(range(len(order)), [10 * len(orbits[s]) for s in order], color="none", edgecolor=C_INK, height=0.7, lw=0.8)
    e.set_yticks(range(len(order)), [sat_label(names[idx.index(s)]) for s in order], fontsize=9)
    e.invert_yaxis()
    e.set_xlabel("촬영 수 (테두리 = 궤도 수 × 10)", fontsize=10.5)
    e.set_title("(라) 거의 모든 위성이 한도를 채운다", loc="left", fontsize=11.5)
    e.grid(axis="y", visible=False)
    fig.text(0.01, 0.032, f"24시간 0시, LR-DP 60초의 해 (촬영 {len(sol.observations):,}장, 우선순위 합 {d['profit']:,.0f}).",
             fontsize=9.5, color=C_MUTED)
    fig.text(0.01, 0.008, f"연속 촬영 쌍은 같은 궤도 안의 {len(slack):,}쌍. 평가기로 모든 제약을 다시 확인했다.", fontsize=9.5, color=C_MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2.2, w_pad=1.6)
    fig.savefig(OUT / "fig20_solution.png", dpi=250)
    plt.close(fig)
    print("solution: rate by prio", [round(x, 1) for x in rate], "windows got/drop median", np.median(nw[got]), np.median(nw[~got]),
          "slack<10", (slack < 10).mean(), "slack median", np.median(slack), "turn median", np.median(turn), "pairs", len(slack),
          "sat counts", sorted(cnt.values()), "dropped zero-ish windows", int((nw[~got] <= 2).sum()), int((~got).sum()))


def cmd_figures(args):
    plt = setup_mpl()
    only = args.only
    if only in (None, "flow"):
        fig_flow(plt)
    if only in (None, "search"):
        fig_search(plt)
        fig_bounds(plt)
    if only in (None, "solution"):
        fig_solution(plt)
    if only in (None, "e18"):
        import fig_e18
        fig_e18.draw(plt)
    if only in (None, "e19"):
        import fig_e19
        fig_e19.draw(plt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--time", type=float, default=60.0)
    f = sub.add_parser("figures")
    f.add_argument("--only", choices=["flow", "search", "solution", "e18", "e19"])
    args = ap.parse_args()
    {"trace": cmd_trace, "figures": cmd_figures}[args.cmd](args)


if __name__ == "__main__":
    main()
