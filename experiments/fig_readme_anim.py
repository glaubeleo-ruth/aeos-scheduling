"""README용 설명 애니메이션 (영문). 서울·부산 예시로 LR-DP의 '가격' 아이디어를 보인다.

    python experiments/fig_readme_anim.py            # figures/readme_idea.gif
    python experiments/fig_readme_anim.py --frames   # 장면별 정지 화면 PNG도 저장 (확인용)

배경: NASA Blue Marble Next Generation (report/img/korea-blue-marble.jpg, 보고서 요약 그림과 같은 이미지).
궤도와 도시 좌표는 보고서 요약의 SVG (580×350 좌표계)를 그대로 쓴다. 궤도는 설명용 예시다.
마지막 장면의 수치는 보고서 D.2 (E17)에서 가져왔다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BG = ROOT / "report" / "img" / "korea-blue-marble.jpg"
OUT = ROOT / "figures" / "readme_idea.gif"

# 보고서 SVG 좌표 (가로 580, 세로 350, y는 아래로 증가)
SEOUL = np.array([250.0, 109.0])
BUSAN = np.array([381.0, 287.0])
TRACK1 = (np.array([145, 25.0]), np.array([286, 116.0]), np.array([435, 323.0]))  # 위성 1 (보라)
TRACK2 = (np.array([478, 40.0]), np.array([288, 45.0]), np.array([133, 158.0]))   # 위성 2 (청록)
PURPLE, TEAL, GOLD, RED, INK = "#9b6cc0", "#1f9aa1", "#ffdc75", "#ff5a5a", "#16302e"

FPS = 8
# (장면 이름, 길이 초)
SCENES = [("intro", 3.0), ("both_seoul", 3.2), ("price", 3.2), ("switch", 3.6), ("scale", 4.5)]
CAPTIONS = {
    "intro": ("Two satellites, two photo requests",
              "Seoul is worth 8 points, Busan 6. Each satellite has time for ONE photo.\n"
              "Satellite 1 can see both cities. Satellite 2 can only see Seoul."),
    "both_seoul": ("Step 1 · each satellite picks its best target",
                   "Both pick Seoul. But a photo counts only once,\nso the plan is worth just 8 points."),
    "price": ("Step 2 · put a price on the contested target",
              "Seoul gets a price of 3. While planning, it now looks like 8 − 3 = 5.\n"
              "(The price only changes the ranking; real scores stay the same.)"),
    "switch": ("Step 3 · each satellite picks again",
               "For satellite 1, Busan (6) now beats Seoul (5), so it switches.\n"
               "Satellite 2 keeps Seoul. Both photos count: 6 + 8 = 14 points."),
    "scale": ("Real scale: 16 satellites, 2,783 requests, one day",
              "LR-DP repeats this pricing in rounds until the satellites agree.\n"
              "In 5 minutes it lands 0.14% from the best possible score (ALNS: 1.27%)."),
}


def bezier(track, t: float) -> np.ndarray:
    p0, p1, p2 = track
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def scene_at(frame: int) -> tuple[str, float, float]:
    """프레임 번호 → (장면, 장면 안 진행률 0~1, 전체 진행률 0~1)."""
    t = frame / FPS
    total = sum(d for _, d in SCENES)
    acc = 0.0
    for name, d in SCENES:
        if t < acc + d:
            return name, (t - acc) / d, t / total
        acc += d
    return SCENES[-1][0], 1.0, 1.0


def build(save_frames: bool = False) -> None:
    bg = plt.imread(BG)
    fig = plt.figure(figsize=(7.2, 5.6), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.25, 1.0, 0.75])
    cap = fig.add_axes([0.0, 0.0, 1.0, 0.25])

    n_frames = int(round(sum(d for _, d in SCENES) * FPS))

    def draw(frame: int):
        name, p, _ = scene_at(frame)
        ax.clear(); cap.clear()
        ax.imshow(bg, extent=(0, 580, 350, 0))
        ax.set_xlim(0, 580); ax.set_ylim(350, 0); ax.axis("off")
        cap.set_xlim(0, 1); cap.set_ylim(0, 1); cap.axis("off")

        # 궤도 (점선)
        ts = np.linspace(0, 1, 60)
        for track, color in ((TRACK1, PURPLE), (TRACK2, TEAL)):
            pts = np.array([bezier(track, t) for t in ts])
            ax.plot(pts[:, 0], pts[:, 1], ls=(0, (4, 4)), lw=1.6, color=color, alpha=0.9)

        # 위성 위치: 장면 전체에 걸쳐 궤도를 따라 이동 (설명용)
        u = frame / max(n_frames - 1, 1)  # 전체 진행률: 위성은 빈 곳에서 조금씩만 움직인다
        s1, s2 = bezier(TRACK1, 0.62 + 0.16 * u), bezier(TRACK2, 0.22 + 0.16 * u)

        # 목표 선택
        target1 = SEOUL
        if name == "switch":
            w = ease(p / 0.45)
            target1 = (1 - w) * SEOUL + w * BUSAN
        elif name == "scale":
            target1 = BUSAN
        show_beams = name in ("both_seoul", "price", "switch", "scale")

        if show_beams:
            for sat, tgt, color in ((s1, target1, PURPLE), (s2, SEOUL, TEAL)):
                ax.plot([sat[0], tgt[0]], [sat[1], tgt[1]], color=color, lw=3, alpha=0.95, solid_capstyle="round")
                ax.plot([sat[0], tgt[0]], [sat[1], tgt[1]], color="white", lw=1, alpha=0.6)

        # 도시
        conflict = name in ("both_seoul",) or (name == "price" and p < 0.3)
        for xy, label, pts in ((SEOUL, "Seoul", 8), (BUSAN, "Busan", 6)):
            ring = RED if (conflict and label == "Seoul" and (frame // 3) % 2 == 0) else GOLD
            ax.scatter(*xy, s=520, color=ring, alpha=0.55, zorder=4, edgecolors="none")
            ax.scatter(*xy, s=70, color=INK, edgecolors="white", linewidths=1.6, zorder=5)
            ax.text(xy[0], xy[1] + 26, f"{label}\n{pts} pts", ha="center", va="top", fontsize=11, fontweight="bold",
                    color="white", zorder=6, bbox=dict(boxstyle="round,pad=0.25", fc=INK, ec="none", alpha=0.75))

        # 가격표
        if name in ("price", "switch"):
            a = ease(p / 0.35) if name == "price" else 1.0
            ax.text(SEOUL[0] - 70, SEOUL[1] - 30, "price 3\n8 − 3 = 5", ha="center", va="center", fontsize=11,
                    fontweight="bold", color=INK, alpha=a, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.35", fc=GOLD, ec=INK, lw=1.2, alpha=a))

        # 위성
        for sat, label, color in ((s1, "Satellite 1", PURPLE), (s2, "Satellite 2", TEAL)):
            ax.add_patch(FancyBboxPatch((sat[0] - 9, sat[1] - 8), 18, 16, boxstyle="round,pad=1.5",
                                        fc=color, ec="white", lw=1.5, zorder=8))
            ax.plot([sat[0] - 26, sat[0] - 12], [sat[1], sat[1]], color=color, lw=6, zorder=7)
            ax.plot([sat[0] + 12, sat[0] + 26], [sat[1], sat[1]], color=color, lw=6, zorder=7)
            ax.text(sat[0], sat[1] - 20, label, ha="center", va="bottom", fontsize=10, fontweight="bold",
                    color="white", zorder=9, bbox=dict(boxstyle="round,pad=0.2", fc=color, ec="none"))

        # 점수판
        if name in ("both_seoul", "price"):
            score, sub, color = "8", "Seoul counted once", RED
        elif name == "switch":
            done = p > 0.5
            score, sub, color = ("14", "Busan 6 + Seoul 8", "#2e9e5b") if done else ("8", "re-planning…", RED)
        elif name == "scale":
            score, sub, color = "14", "Busan 6 + Seoul 8", "#2e9e5b"
        else:
            score = None
        if score:
            ax.text(560, 20, f"Score: {score}", ha="right", va="top", fontsize=17, fontweight="bold", color="white",
                    zorder=10, bbox=dict(boxstyle="round,pad=0.4", fc=color, ec="white", lw=1.5))
            ax.text(560, 62, sub, ha="right", va="top", fontsize=9.5, color="white", zorder=10)

        # 마지막 장면: 지도를 흐리게 하고 규모 요약
        if name == "scale":
            a = ease(p / 0.3)
            ax.add_patch(plt.Rectangle((0, 0), 580, 350, fc=INK, alpha=0.93 * a, zorder=11))
            if a > 0.05:
                rows = [("LR-DP (this project)", "0.14%", "#58c98a"), ("ALNS, standard heuristic", "1.27%", "#f2a65a"),
                        ("Gurobi solver, 8 threads", "6.88%", "#ff7b7b")]
                ax.text(290, 70, "Gap from the best possible score\nafter 5 minutes (smaller is better)", ha="center",
                        va="center", fontsize=12.5, fontweight="bold", color="white", alpha=a, zorder=12)
                for i, (lab, val, col) in enumerate(rows):
                    y = 150 + i * 55
                    ax.text(80, y, lab, ha="left", va="center", fontsize=12, color="white", alpha=a, zorder=12)
                    ax.text(500, y, val, ha="right", va="center", fontsize=17, fontweight="bold", color=col, alpha=a,
                            zorder=12)

        # 캡션
        title, body = CAPTIONS[name]
        cap.text(0.04, 0.80, title, ha="left", va="center", fontsize=13.5, fontweight="bold", color=INK)
        cap.text(0.04, 0.40, body, ha="left", va="center", fontsize=10.5, color="#33403e", linespacing=1.45)
        # 진행 점
        for i, (s, _) in enumerate(SCENES):
            cap.scatter(0.045 + i * 0.03, 0.09, s=30, color=INK if s == name else "#c9d2d0", zorder=3)
        cap.text(0.96, 0.08, "Illustrative orbits · Imagery: NASA Blue Marble", ha="right", va="bottom",
                 fontsize=7, color="#8a9593")
        return []

    if save_frames:
        acc = 0.0
        for s, d in SCENES:
            f = int((acc + d * 0.85) * FPS)
            draw(f)
            fig.savefig(OUT.with_name(f"readme_idea_{s}.png"), dpi=100)
            acc += d

    # 프레임을 모두 그린 뒤 한 팔레트로 양자화한다. 프레임마다 팔레트가 다르면 배경 사진의 점이 매번 바뀌어 GIF가 커진다
    from PIL import Image
    frames = []
    for f in range(n_frames):
        draw(f)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 3))
    for i, f in enumerate((frames[0], frames[n_frames // 2], frames[-1])):
        sample.paste(f, (0, i * frames[0].height))
    pal = sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    # 같은 프레임이 이어지면 하나로 합치고 표시 시간을 늘린다
    out, durs = [q[0]], [1000 // FPS]
    for f in q[1:]:
        if f.tobytes() == out[-1].tobytes():
            durs[-1] += 1000 // FPS
        else:
            out.append(f); durs.append(1000 // FPS)
    durs[-1] += 2500  # 마지막 장면에서 잠시 멈춘다
    out[0].save(OUT, save_all=True, append_images=out[1:], duration=durs, loop=0, optimize=True, disposal=1)
    plt.close(fig)
    print(f"만듦: {OUT.relative_to(ROOT)} ({len(out)}프레임, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", action="store_true", help="장면별 정지 화면 PNG도 저장")
    build(save_frames=ap.parse_args().frames)
