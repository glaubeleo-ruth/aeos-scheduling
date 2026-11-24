"""보고서 맨 앞 (표지)의 대표 그림: 위성 16대가 하루 동안 지구를 훑으며 요청을 찍어 가는 모습.

    python experiments/fig_hook.py     # figures/fig0_hook.gif (HTML), fig0_hook.png (PDF 표지, 마지막 장면)

위성 위치는 EOS-Bench 파일의 궤도 요소로 계산한 이체 궤도 (fig_orbit.py와 같음, 그림에만 쓴다).
요청 위치는 데이터 그대로, 촬영 시각은 24시간 0시 인스턴스의 LR-DP 해 (fig_report.py의 캐시, 맥북 60초 8스레드)다.
"""
from __future__ import annotations

import io
import os
import sys
from datetime import timedelta

import numpy as np

os.environ.setdefault("AEOS_CITIES", "fixed")
from fig_orbit import KST, ROOT, START, raw  # noqa: E402

import orbit  # noqa: E402
from fig_report import OUT, coords, load_instance, load_solution, setup_mpl  # noqa: E402

BG = "#0b1624"
LAND = "#1a2a3e"
DIM = "#4d5d70"
SHOT = "#ffc857"
DROP = "#ff5d73"
TAIL = "#5cc8f0"
TEXT = "#eef2f6"
SUB = "#9fb0c2"


def data():
    sys.path.insert(0, str(ROOT / "scripts"))
    from regen_windows import SatTrack
    from aeos.instance import local_time, satellite_of
    inst = load_instance()
    _, sol = load_solution(inst)
    xy = coords()
    r = raw()
    sats = [r["satellites"][i] for i in inst.meta["satellite_index"]]
    secs = np.arange(0.0, 86400.0 + 1, 30.0)
    mats = orbit.eci_to_ecef_matrices(START, secs)
    tracks = []
    for s in sats:
        tr = SatTrack(s, mats, secs)
        lat, lon, _ = orbit.ecef_to_latlon(tr.r_ecef)
        tracks.append((lat, lon))
    tasks = inst.tasks
    lat = np.array([xy[t.id][0] for t in tasks])
    lon = np.array([xy[t.id][1] for t in tasks])
    pri = np.array([t.priority for t in tasks])
    idx = {t.id: i for i, t in enumerate(tasks)}
    t_shot = np.full(len(tasks), np.inf)
    for o in sol.observations:
        w = inst.task(o.task_id).windows[o.window]
        t_shot[idx[o.task_id]] = local_time(w, o.start)
        satellite_of(w)
    return dict(secs=secs, tracks=tracks, lat=lat, lon=lon, pri=pri, t_shot=t_shot)


def _cut(lon, lat):
    """경도가 날짜변경선을 넘는 곳을 끊는다."""
    lon = lon.astype(float).copy()
    lat = lat.astype(float).copy()
    jump = np.abs(np.diff(lon)) > 180
    lon[1:][jump] = np.nan
    return lon, lat


def draw(D, *, frames=96, hold=24, gif=True):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from PIL import Image
    plt = setup_mpl()
    secs, tracks = D["secs"], D["tracks"]
    lat, lon, pri, t_shot = D["lat"], D["lon"], D["pri"], D["t_shot"]
    n_req = lat.size
    n_shot_total = int(np.isfinite(t_shot).sum())
    size = 3.0 + 1.6 * pri

    fig = plt.figure(figsize=(12.8, 7.0), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.0, 0.075, 1.0, 0.765], projection=ccrs.PlateCarree())
    ax.set_facecolor(BG)
    ax.set_extent([-180, 180, -66, 78], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor=LAND, edgecolor="none")
    ax.spines["geo"].set_visible(False)
    pc = ccrs.PlateCarree()
    # 요청: 아직 안 찍음 (어두운 점), 찍음 (노란 점), 끝에 못 찍은 것 (붉은 x)
    dim = ax.scatter(lon, lat, s=size * 0.55, color=DIM, lw=0, transform=pc, zorder=2)
    shot = ax.scatter([], [], s=[], color=SHOT, lw=0, alpha=0.95, transform=pc, zorder=4)
    glow = ax.scatter([], [], s=[], facecolor="none", edgecolor=SHOT, lw=0.9, alpha=0.7, transform=pc, zorder=4)
    drop = ax.scatter([], [], s=16, marker="x", color=DROP, lw=0.9, transform=pc, zorder=5)
    tails = [ax.plot([], [], color=TAIL, lw=0.9, alpha=0.55, transform=pc, zorder=3)[0] for _ in tracks]
    heads = ax.scatter([], [], s=22, color="white", edgecolor=TAIL, lw=0.8, transform=pc, zorder=6)

    fig.text(0.02, 0.94, "위성 16대, 하루 24시간, 촬영 요청 2,783건", color=TEXT, fontsize=19, weight="bold", va="center")
    fig.text(0.02, 0.89, "찍을 수 있는 장수는 2,470장뿐이다. 무엇을, 어느 위성이, 언제 찍을 것인가", color=SUB, fontsize=12, va="center")
    clock = fig.text(0.98, 0.94, "", color=TEXT, fontsize=13, ha="right", va="center")
    count = fig.text(0.98, 0.89, "", color=SHOT, fontsize=12.5, ha="right", va="center")
    ly = 0.03
    fig.text(0.02, ly, "●  찍은 요청 (크기 = 우선순위)", color=SHOT, fontsize=10.5, va="center")
    mid = fig.text(0.27, ly, "●  아직 안 찍은 요청", color=SUB, fontsize=10.5, va="center")
    fig.text(0.98, ly, "○  위성 16대와 지난 한 바퀴 (97분)의 지상 궤적", color=TAIL, fontsize=10.5, ha="right", va="center")

    T = np.linspace(0, 86400, frames + 1)[1:]
    tail_n = int(97 * 60 / 30)  # 한 바퀴
    step = T[1] - T[0] if frames > 1 else 86400
    imgs = []
    for fi, t in enumerate(list(T) + [86400.0] * hold):
        k = int(round(t / 30.0))
        done = t_shot <= t
        new = done & (t_shot > t - step)
        shot.set_offsets(np.c_[lon[done], lat[done]])
        shot.set_sizes(size[done])
        glow.set_offsets(np.c_[lon[new], lat[new]])
        glow.set_sizes(size[new] * 7)
        left = ~done
        dim.set_offsets(np.c_[lon[left], lat[left]])
        dim.set_sizes(size[left] * 0.55)
        hx, hy = [], []
        for ln, (la, lo) in zip(tails, tracks):
            a = max(0, k - tail_n)
            x, y = _cut(lo[a:k + 1], la[a:k + 1])
            ln.set_data(x, y)
            hx.append(lo[k])
            hy.append(la[k])
        heads.set_offsets(np.c_[hx, hy])
        final = fi >= frames - 1
        if final:
            drop.set_offsets(np.c_[lon[left], lat[left]])
            dim.set_offsets(np.zeros((0, 2)))
            glow.set_offsets(np.zeros((0, 2)))
            mid.set_text(f"×  못 찍은 요청 {int(left.sum()):,}건 (장수가 모자라 버린 것, 대부분 우선순위 1·2)")
            mid.set_color(DROP)
        now = START + timedelta(seconds=float(t))
        clock.set_text(now.astimezone(KST).strftime("%m월 %d일 %H:%M") + " (한국 시각)")
        pr = int(pri[done].sum())
        count.set_text(f"찍은 요청 {int(done.sum()):,} / {n_req:,}건   우선순위 합 {pr:,}")
        if gif:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, facecolor=BG)
            buf.seek(0)
            imgs.append(Image.open(buf).convert("RGB"))
        if final and fi == frames - 1:
            fig.savefig(OUT / "fig0_hook.png", dpi=200, facecolor=BG)
            if not gif:
                break
    plt.close(fig)
    if gif and imgs:
        pal = imgs[-1].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
        q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
        dur = [110] * frames + [140] * hold
        q[0].save(OUT / "fig0_hook.gif", save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True)
    return n_shot_total


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()
    D = data()
    print("찍은 요청", draw(D, frames=a.frames, gif=not a.no_gif))
