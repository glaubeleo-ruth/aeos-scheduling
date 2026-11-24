"""figures/의 그림에서 바깥쪽 흰 여백을 잘라 낸다 (보고서에서 그림 사이 간격을 고르게 하려고).

PNG는 흰색이 아닌 부분을 감싸는 상자에 여백 PAD 픽셀을 남기고 자른다. GIF는 모든 장면을 합친 상자로 같은 크기로 자르고,
장면마다의 표시 시간과 반복 설정을 그대로 둔다. 이미 잘린 그림은 바뀌지 않는다 (여러 번 돌려도 같다).

사용: python scripts/trim_figures.py [figures 폴더]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

PAD = 14
WHITE = 246  # 이보다 밝으면 흰 여백으로 본다


def bbox(img: Image.Image):
    a = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(a < WHITE)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def padded(box, size):
    x0, y0, x1, y1 = box
    return max(0, x0 - PAD), max(0, y0 - PAD), min(size[0], x1 + PAD), min(size[1], y1 + PAD)


def trim_png(path: Path) -> bool:
    im = Image.open(path)
    box = bbox(im)
    if box is None:
        return False
    box = padded(box, im.size)
    if box == (0, 0, im.size[0], im.size[1]):
        return False
    im.crop(box).save(path)
    return True


def trim_gif(path: Path) -> bool:
    im = Image.open(path)
    frames, durs = [], []
    union = None
    for fr in ImageSequence.Iterator(im):
        rgb = fr.convert("RGB")
        frames.append(rgb)
        durs.append(fr.info.get("duration", 100))
        b = bbox(rgb)
        if b:
            union = b if union is None else (min(union[0], b[0]), min(union[1], b[1]), max(union[2], b[2]), max(union[3], b[3]))
    if union is None:
        return False
    box = padded(union, im.size)
    if box == (0, 0, im.size[0], im.size[1]):
        return False
    loop = im.info.get("loop", 0)
    pal = [f.crop(box).quantize(colors=96, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durs, loop=loop, optimize=True)
    return True


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "figures"
    for p in sorted(folder.glob("fig*.png")) + sorted(folder.glob("fig*.gif")):
        changed = trim_gif(p) if p.suffix == ".gif" else trim_png(p)
        if changed:
            print("trimmed", p.name, Image.open(p).size)


if __name__ == "__main__":
    main()
