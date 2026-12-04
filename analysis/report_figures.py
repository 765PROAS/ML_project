"""보고서용 그래프 4장.

    python -m analysis.report_figures          # -> results/figures/report_*.png

1. report_main_bars.png          본 실험: 3 패턴 × {안 함, 주기, 임계값, DQN, PPO} 효율 ± 95% CI
2. report_gamma.png              할인율(γ) 비교: DQN moving / DQN static / PPO moving (+ 보상 방식)
3. report_cmig.png               마이그레이션 비용 스케일(×1, 4, 8, 16)에 따른 효율: 휴리스틱 vs RL
4. report_heuristic_sensitivity.png  휴리스틱 파라미터(θ, T, 세기 a)에 따른 효율 (튜닝 seed 기준)

색은 analysis/style.py 의 개체별 고정 색. 신뢰구간: 휴리스틱 = 에피소드 30개, RL = run seed 5개 (각 95%).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis import style
from analysis.ablation_table import BASE, RL_DIRS, heur_cell, load_heuristics, rl_cell
from analysis.main_table import RL_RUNS
from analysis.style import COLORS, INK, INK2, MUTED, SURFACE

PATTERNS = ("static", "moving", "burst")
PATTERN_KO = {"static": "정적", "moving": "이동", "burst": "버스트"}
FAM_KO = {"none": "안 함", "periodic": "주기", "threshold": "임계값"}


def save(fig, out: Path):
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {out}")


# ---------------------------------------------------------------------- 1. 본 실험 막대
def fig_main_bars(out: Path):
    data = {}   # (정책, 패턴) -> (평균, CI)
    for pat in PATTERNS:
        h = load_heuristics(BASE[1], pat)
        for fam in ("none", "periodic", "threshold"):
            em, eh, *_ = heur_cell(h, fam)
            data[(FAM_KO[fam], pat)] = (em, eh)
        for algo in ("DQN", "PPO"):
            em, eh, *_ = rl_cell(RL_RUNS[(algo, pat)], None)
            data[(algo, pat)] = (em, eh)

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    style.style_axes(ax)
    pols = style.POLICY_ORDER
    width = 0.16
    x = np.arange(len(PATTERNS))
    for i, pol in enumerate(pols):
        xs = x + (i - (len(pols) - 1) / 2) * width
        m = [data[(pol, p)][0] for p in PATTERNS]
        h = [data[(pol, p)][1] for p in PATTERNS]
        ax.bar(xs, m, width=width * 0.88, color=COLORS[pol], label=pol, edgecolor=SURFACE, linewidth=1)
        ax.errorbar(xs, m, yerr=h, fmt="none", ecolor=INK2, elinewidth=1, capsize=2.5)
        if pol in ("임계값", "DQN", "PPO"):          # 핵심 비교 값만 직접 표기
            for xi, mi, hi in zip(xs, m, h):
                ax.text(xi, mi + hi + 0.012, f"{mi:.3f}", ha="center", va="bottom", fontsize=7.5,
                        color=INK2, rotation=90)
    ax.set_xticks(x, [f"{PATTERN_KO[p]} ({p})" for p in PATTERNS], color=INK2)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("효율 = 이상적 시간 / 실제 시간 (↑)", color=INK2)
    ax.set_title("본 실험: 패턴별 효율 (평가 에피소드 30개, 평균 ± 95% CI)", loc="left", fontsize=12, color=INK)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=9,
              labelcolor=INK2)
    fig.text(0.01, -0.06, "RL 신뢰구간 단위 = run seed 5개, 휴리스틱 = 에피소드 30개. DQN γ 0.9, PPO γ 0.99, 초과 시간 보상.",
             fontsize=8, color=MUTED)
    save(fig, out)


# ---------------------------------------------------------------------- 2. 할인율 비교
def fig_gamma(out: Path):
    panels = [
        ("DQN · 이동 패턴", "moving", "DQN", [
            ("초과 시간 보상", [(0.9, "results/runs/stab_excess_g090/dqn_moving"),
                           (0.95, "results/runs/stab_excess_g095/dqn_moving"),
                           (0.99, "results/runs/stab_excess_g099/dqn_moving")]),
            ("시간 보상", [(0.95, "results/runs/stab_time_g095/dqn_moving"),
                        (0.99, "results/runs/dqn_v1/dqn_moving")]),
        ]),
        ("DQN · 정적 패턴", "static", "DQN", [
            ("초과 시간 보상", [(0.9, "results/runs/main/dqn_static"),
                           (0.99, "results/runs/abl_static_g099/dqn_static")]),
        ]),
        ("PPO · 이동 패턴", "moving", "PPO", [
            ("초과 시간 보상", [(0.9, "results/runs/ppo_excess_g090/ppo_moving"),
                           (0.99, "results/runs/ppo_excess_g099/ppo_moving")]),
        ]),
    ]
    gammas = (0.9, 0.95, 0.99)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), dpi=150)
    for ax, (title, pat, algo, series) in zip(axes, panels):
        style.style_axes(ax)
        h = load_heuristics(BASE[1], pat)
        th_m, th_h, *_ = heur_cell(h, "threshold")
        ax.axhspan(th_m - th_h, th_m + th_h, color=COLORS["임계값"], alpha=0.12, linewidth=0)
        ax.axhline(th_m, color=COLORS["임계값"], lw=1.6, ls="--", label="임계값 휴리스틱 (± CI)")
        for k, (name, pts) in enumerate(series):
            xs, ms, hs = [], [], []
            for g, d in pts:
                em, eh, *_ = rl_cell(d, None)
                xs.append(gammas.index(g))
                ms.append(em)
                hs.append(eh)
            ax.errorbar(xs, ms, yerr=hs, color=COLORS[algo], lw=2, ls=style.DASHES[k],
                        marker="o" if k == 0 else "s", ms=6, capsize=3, label=f"{algo}, {name}")
            for xi, mi in zip(xs, ms):
                ax.annotate(f"{mi:.3f}", (xi, mi), xytext=(-8, -4) if k else (8, 4), textcoords="offset points",
                            ha="right" if k else "left", fontsize=8, color=INK2)
        ax.set_xticks(range(len(gammas)), [f"γ = {g}" for g in gammas], color=INK2)
        ax.set_xlim(-0.4, len(gammas) - 0.6)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.legend(fontsize=7.5, frameon=False, labelcolor=INK2, loc="lower right")
    axes[0].set_ylabel("효율 (↑)", color=INK2)
    fig.suptitle("할인율 γ에 따른 효율 (run seed 5개, 평균 ± 95% CI) — 패널마다 y축 범위가 다름",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    save(fig, out)


# ---------------------------------------------------------------------- 3. 마이그레이션 비용
def fig_cmig(out: Path):
    scales = (1, 4, 8, 16)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150, sharey=True)
    for ax, pat in zip(axes, ("moving", "burst")):
        style.style_axes(ax)
        ends = []
        for fam, ls, mk in (("none", ":", "v"), ("periodic", ":", "D"), ("threshold", "--", "o")):
            xs, ms, hs = [], [], []
            for i, c in enumerate(scales):
                h = load_heuristics(BASE[c], pat)
                em, eh, *_ = heur_cell(h, fam)
                xs.append(i)
                ms.append(em)
                hs.append(eh)
            name = FAM_KO[fam]
            ax.errorbar(xs, ms, yerr=hs, color=COLORS[name], lw=1.8, ls=ls, marker=mk, ms=5, capsize=2.5,
                        label="안 함 (재분배 없음)" if fam == "none" else f"{name} 휴리스틱 (설정마다 재튜닝)")
            ends.append((ms[-1], name, COLORS[name]))
        for algo, mk in (("DQN", "s"), ("PPO", "^")):
            xs, ms, hs = [], [], []
            for i, c in enumerate(scales):
                if (c, algo, pat) not in RL_DIRS:
                    continue
                th = load_heuristics(BASE[c], pat)["threshold"]
                cell = rl_cell(RL_DIRS[(c, algo, pat)], {s: v[1] for s, v in th.items()})
                if cell is None:
                    continue
                xs.append(i)
                ms.append(cell[0])
                hs.append(cell[1])
            ax.errorbar(xs, ms, yerr=hs, color=COLORS[algo], lw=2.4, ls="-", marker=mk, ms=7, capsize=3,
                        label=f"{algo}")
        ax.set_xticks(range(len(scales)), [f"×{c}" for c in scales], color=INK2)
        ax.set_xlabel("마이그레이션 비용 c_mig (기본값 대비 배수)", color=INK2)
        ax.set_title(f"{PATTERN_KO[pat]} 패턴 ({pat})", loc="left", fontsize=10.5, color=INK)
        ax.annotate("RL은 ×16 학습 안 함\n(최적이 '거의 안 함')", xy=(3, 0.36), xytext=(2.35, 0.55),
                    fontsize=8, color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    axes[0].set_ylabel("효율 (↑)", color=INK2)
    axes[1].legend(fontsize=8, frameon=False, labelcolor=INK2, loc="upper right")
    fig.suptitle("마이그레이션 비용이 커질수록: 휴리스틱은 덜 재분배하도록 재튜닝되고, RL은 일부 '재분배 안 함'으로 수렴",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.text(0.01, -0.02, "효율 평균 ± 95% CI. 휴리스틱 = 에피소드 30개, RL = run seed 5개. "
             "RL 설정은 기본 비용에서 정한 값 그대로 (DQN γ 0.9, PPO γ 0.99).", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, out)


# ---------------------------------------------------------------------- 4. 휴리스틱 민감도
def fig_heuristic_sensitivity(out: Path, tag: str = "default"):
    rows = list(csv.DictReader(open(Path(BASE[1]) / "grid.csv", encoding="utf-8")))
    import json
    best = json.loads((Path(BASE[1]) / "best.json").read_text(encoding="utf-8"))["best"]
    action_ls = {1: ":", 2: "--", 3: "-"}
    action_name = {1: "a=1 약 (α 0.1, k 2)", 2: "a=2 중 (α 0.2, k 4)", 3: "a=3 강 (α 0.2, k 16)"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), dpi=150, sharey="col")
    for col, pat in enumerate(PATTERNS):
        for row, (fam, key, xlab) in enumerate((("threshold", "threshold", "임계값 θ"),
                                                 ("periodic", "period", "주기 T (스텝)"))):
            ax = axes[row, col]
            style.style_axes(ax, grid_axis="both")
            name = FAM_KO[fam]
            for a in (1, 2, 3):
                pts = sorted((float(r[key]), float(r["efficiency"])) for r in rows
                             if r["pattern"] == pat and r["family"] == fam and int(r["action"]) == a)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[name], lw=1.8,
                        ls=action_ls[a], label=action_name[a])
            prm = best[pat][fam]["params"]
            sel = next(float(r["efficiency"]) for r in rows if r["pattern"] == pat and r["family"] == fam
                       and float(r[key]) == float(prm[key]) and int(r["action"]) == prm["action"])
            ax.plot([prm[key]], [sel], marker="o", ms=9, mfc="none", mec=INK, mew=1.5)
            sym = "θ" if key == "threshold" else "T"
            ax.annotate(f"선택: {sym}={prm[key]}, a={prm['action']}\n효율 {sel:.3f}", (prm[key], sel),
                        xytext=(0, 12), textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                        color=INK2, bbox={"boxstyle": "round,pad=0.2", "fc": SURFACE, "ec": "none", "alpha": 0.9})
            ax.margins(y=0.22)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel(xlab, color=INK2, fontsize=9)
            if row == 0:
                ax.set_title(f"{PATTERN_KO[pat]} 패턴 ({pat})", loc="left", fontsize=10.5, color=INK)
            if col == 0:
                ax.set_ylabel(f"{name} 휴리스틱 효율 (↑)", color=INK2, fontsize=9)
    axes[0, 2].legend(fontsize=7.5, frameon=False, labelcolor=INK2, loc="lower left")
    fig.suptitle("휴리스틱 파라미터 민감도 (튜닝 seed 20개 평균) — 원: 그리드 서치로 선택한 설정",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    save(fig, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    style.setup()
    d = Path(args.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    fig_main_bars(d / "report_main_bars.png")
    fig_gamma(d / "report_gamma.png")
    fig_cmig(d / "report_cmig.png")
    fig_heuristic_sensitivity(d / "report_heuristic_sensitivity.png")


if __name__ == "__main__":
    main()
