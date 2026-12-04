"""부하 패턴 3종의 시간에 따른 셀 작업량 w(t) 스냅샷 (보고서용).

    python -m analysis.plot_patterns          # -> results/figures/patterns.png

같은 seed 에서 패턴별로 t = 0, 40, 80, 120 의 8×8 셀 작업량을 같은 색 척도(순차, 한 가지 색조)로 그린다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from analysis import style
from analysis.style import INK, INK2, SURFACE
from envs import make_env

# 순차 색: 거의 흰색 -> 진한 남색 (한 가지 색조, 밝기 단조)
SEQ = LinearSegmentedColormap.from_list("load", ["#f3f6fb", "#9ec5f4", "#3987e5", "#184f95", "#0d2b55"])
PATTERN_KO = {"static": "정적 핫스팟", "moving": "이동 핫스팟", "burst": "랜덤 버스트"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=10003)
    ap.add_argument("--times", type=int, nargs="+", default=[0, 40, 80, 120])
    ap.add_argument("--out", default="results/figures/patterns.png")
    args = ap.parse_args()
    style.setup()

    snaps = {}
    for pat in ("static", "moving", "burst"):
        env = make_env(pat)
        env.reset(seed=args.seed)
        frames, t = {}, 0
        frames[0] = env.w.reshape(env.mesh.cell_H, env.mesh.cell_W).copy()
        while t < max(args.times):
            env.step(0)
            t += 1
            if t in args.times:
                frames[t] = env.w.reshape(env.mesh.cell_H, env.mesh.cell_W).copy()
        snaps[pat] = frames
    vmax = max(f.max() for fr in snaps.values() for f in fr.values())

    fig, axes = plt.subplots(3, len(args.times), figsize=(2.2 * len(args.times) + 1.2, 6.9), dpi=170)
    fig.patch.set_facecolor(SURFACE)
    for r, pat in enumerate(snaps):
        for c, t in enumerate(args.times):
            ax = axes[r, c]
            im = ax.imshow(snaps[pat][t], cmap=SEQ, vmin=1.0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f"t = {t}", fontsize=10, color=INK2)
            if c == 0:
                ax.set_ylabel(PATTERN_KO[pat], fontsize=11, color=INK, rotation=0, ha="right", va="center",
                              labelpad=10)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("셀 작업량 w (기본 1)", color=INK2, fontsize=9)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    fig.suptitle(f"부하 패턴 3종: 8×8 셀 작업량의 시간 변화 (seed {args.seed}, 재분배 전)", x=0.02, ha="left",
                 fontsize=12, color=INK)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE, bbox_inches="tight")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
