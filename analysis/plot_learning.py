"""학습 곡선: VALID_SEEDS greedy 평가 효율 (run seed 평균 ± 95% CI) + 튜닝된 휴리스틱 기준선.

    python -m analysis.plot_learning --runs results/runs/dqn_v1/dqn_moving --pattern moving
    python -m analysis.plot_learning --runs results/runs/A/dqn_moving results/runs/B/dqn_moving \
        --labels "DQN" "Double DQN" --pattern moving --out results/figures/cmp.png

휴리스틱 기준선은 results/baselines/<tag>/best.json 의 선택 파라미터를 학습 곡선과 **같은 VALID 에피소드**에서
다시 평가한 값이다 (EVAL 결과와 섞지 않기 위해).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.stats import t_crit_95
from baselines.heuristics import evaluate
from baselines.tune import make_policy
from envs import make_env
from experiments.seeds import VALID_SEEDS

# 색: dataviz 기본 팔레트 (validate_palette.js 통과, aqua 는 대비 WARN -> 직접 라벨 + 선 모양 병행)
# 색은 개체에 고정: 휴리스틱 기준선은 모든 그래프에서 같은 색 (analysis/behavior.py 와 동일),
# 학습 곡선은 나머지 슬롯을 --runs 순서대로 (주 실험 그래프에서 DQN=파랑, PPO=주황)
BASELINE_COLORS = {"threshold": "#eda100", "periodic": "#e87ba4"}
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#008300"]
SERIES = RUN_COLORS  # 이전 이름 호환
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#fcfcfb"
def _korean_font() -> str:
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if name in have:
            return name
    return "DejaVu Sans"


plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False})


def load_curves(run_dir: Path):
    """seed 별 valid_log.csv -> (steps, (n_seeds, n_steps) 효율 배열)."""
    curves = {}
    for f in sorted(run_dir.glob("seed*/valid_log.csv")):
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        curves[f.parent.name] = {int(r["step"]): float(r["efficiency"]) for r in rows}
    if not curves:
        raise FileNotFoundError(f"{run_dir} 에 seed*/valid_log.csv 없음")
    steps = sorted(set.intersection(*(set(c) for c in curves.values())))
    return np.array(steps), np.array([[c[s] for s in steps] for c in curves.values()])


def baseline_on_valid(best_json: Path, pattern: str):
    meta = json.loads(best_json.read_text(encoding="utf-8"))
    env = make_env(pattern, **meta.get("env_overrides", {}))
    out = {}
    for fam in ("threshold", "periodic"):
        prm = meta["best"][pattern][fam]["params"]
        out[fam] = (evaluate(env, make_policy(fam, prm), VALID_SEEDS)["efficiency"], prm)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--baseline", default="results/baselines/default/best.json")
    ap.add_argument("--out")
    args = ap.parse_args()
    labels = args.labels or [Path(r).parent.name + "/" + Path(r).name for r in args.runs]
    out = Path(args.out or f"results/figures/learning_{args.pattern}.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ends = []   # (y, 라벨, 색) 직접 라벨용

    for i, (run, lab) in enumerate(zip(args.runs, labels)):
        steps, effs = load_curves(Path(run))
        n = effs.shape[0]
        m = effs.mean(0)
        c = RUN_COLORS[i % len(RUN_COLORS)]
        if n > 1:
            h = t_crit_95(n - 1) * effs.std(0, ddof=1) / np.sqrt(n)
            ax.fill_between(steps, m - h, m + h, color=c, alpha=0.18, linewidth=0)
        ax.plot(steps, m, color=c, lw=2, label=f"{lab} (run {n}개, 95% CI)")
        ends.append((m[-1], lab, c))

    bpath = Path(args.baseline)
    if bpath.exists():
        styles = {"threshold": ("--", "임계값"), "periodic": (":", "주기")}
        for j, (fam, (eff, prm)) in enumerate(baseline_on_valid(bpath, args.pattern).items()):
            c = BASELINE_COLORS[fam]
            ls, name = styles[fam]
            p = ", ".join(f"{k}={v}" for k, v in prm.items())
            ax.axhline(eff, color=c, lw=2, ls=ls, label=f"튜닝된 {name} 휴리스틱 ({p})")
            ends.append((eff, f"{name} {eff:.3f}", c))

    # 직접 라벨: 오른쪽 끝, 겹치면 세로로 밀어냄
    ends.sort(key=lambda e: e[0])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.045
    # 라벨 배치: 각 묶음을 원래 값들의 평균 중심으로 간격 gap 만큼 펼치고,
    # 이웃 묶음과 겹치면 합쳐서 다시 펼치기를 겹침이 없을 때까지 반복
    clusters = [[e] for e in ends]

    def span(cl):
        center = np.mean([e[0] for e in cl])
        return center - (len(cl) - 1) / 2 * gap, center + (len(cl) - 1) / 2 * gap

    merged = True
    while merged:
        merged = False
        for i in range(len(clusters) - 1):
            if span(clusters[i + 1])[0] - span(clusters[i])[1] < gap:
                clusters[i] = clusters[i] + clusters.pop(i + 1)
                merged = True
                break
    for cl in clusters:
        lo_y = span(cl)[0]
        for i, (_, lab, _) in enumerate(cl):
            ax.annotate(lab, xy=(1.0, lo_y + i * gap), xycoords=("axes fraction", "data"),
                        xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK2)

    ax.set_title(f"학습 곡선 — {args.pattern} 패턴 (VALID 에피소드 {len(VALID_SEEDS)}개, greedy)",
                 loc="left", fontsize=12, color=INK)
    ax.set_xlabel("환경 스텝", color=INK2)
    ax.set_ylabel("효율 = 이상적 시간 / 실제 시간 (↑)", color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
