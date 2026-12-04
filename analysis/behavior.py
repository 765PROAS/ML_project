"""행동 분석: 학습된 RL 정책이 "언제, 얼마나 세게" 재분배하는지 휴리스틱과 비교.

    python -m analysis.behavior --pattern moving \
        --runs results/runs/stab_excess_g090/dqn_moving results/runs/ppo_excess_g099/ppo_moving \
        --labels DQN PPO
    python -m analysis.behavior --pattern burst --runs results/runs/main/dqn_burst results/runs/main/ppo_burst \
        --labels DQN PPO

하는 일
1. 정책(튜닝된 임계값·주기 휴리스틱 + 각 RL run 의 최종 모델)을 EVAL 에피소드에서 다시 실행하며
   **스텝별 기록**(행동 전 관측 특징, 행동, 비용, 버스트 구성)을 traces.csv 로 저장
2. 임계값 규칙 적합: RL 의 "재분배 여부"를 가장 잘 설명하는 규칙 `imbalance > θ` 를 찾고 일치율 계산
   -> 일치율이 매우 높으면 RL 정책은 사실상 임계값 규칙
3. 불균형 구간별 재분배 확률 그래프 (정책 = 그 구간에서 재분배할 확률의 곡선)
4. 에피소드 타임라인 (정책별 작은 다중 그래프: 불균형 + 재분배 시점)
5. (burst) 불균형이 임계값을 넘은 스텝에서, 추가 부하가 짧은 버스트 위주일 때 vs 긴 버스트 위주일 때 재분배 확률
   -> 짧은 버스트를 무시하는 판단을 학습했는지

결과: results/behavior/<pattern>/ (traces.csv, summary.md, rebalance_vs_imbalance.png, timeline.png)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.style import GRID, INK, INK2, MUTED, SURFACE  # noqa: F401
from analysis.style import korean_font as _korean_font
from analysis.stats import mean_ci
from baselines.tune import make_policy, write_csv
from envs import make_env
from experiments.seeds import EVAL_SEEDS

# 색은 정책(개체)에 고정 — analysis/style.py 공유 (DQN 파랑, PPO 주황, 임계값 청록, 주기 노랑).
# 같은 색이 두 번 나오면(예: DQN γ0.9 / γ0.99) 선 모양으로 구분.
from analysis.style import COLORS, assign_styles  # noqa: E402


# ---------------------------------------------------------------------- 정책 불러오기
def load_rl_policies(run_dir: Path):
    """run 디렉터리(…/<algo>_<pattern>)의 seed 별 최종 모델 -> [(run_seed, policy, env_overrides)]."""
    out = []
    for d in sorted(run_dir.glob("seed*")):
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        if cfg["algo"] == "dqn":
            from agents.dqn import DQNAgent, GreedyPolicy
            pol = GreedyPolicy(DQNAgent.load(d / "model.pt"))
        elif cfg["algo"] == "ppo":
            from agents.ppo import GreedyPolicy, PPOAgent
            pol = GreedyPolicy(PPOAgent.load(d / "model.pt"))
        else:
            raise ValueError(cfg["algo"])
        out.append((cfg["run_seed"], pol, cfg["env_overrides"], cfg["pattern"]))
    if not out:
        raise FileNotFoundError(f"{run_dir} 에 seed*/model.pt 없음")
    return out


# ---------------------------------------------------------------------- 스텝별 기록
def burst_composition(env) -> tuple[float, float]:
    """현재 활성 버스트의 (짧은 수명 진폭 합, 긴 수명 진폭 합). burst 패턴이 아니면 (0, 0)."""
    pat = env.pattern
    if pat.name != "burst":
        return 0.0, 0.0
    short_decay = np.exp(-1.0 / pat.short_life)
    short = sum(b["amp"] for b in pat.bursts if np.isclose(b["decay"], short_decay))
    long_ = sum(b["amp"] for b in pat.bursts if not np.isclose(b["decay"], short_decay))
    return float(short), float(long_)


def trace_episode(env, policy, seed: int) -> list[dict]:
    """에피소드 1회를 실행하며 스텝마다 (행동 전 상태, 행동, 결과) 기록."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    names = [f for f in env.cfg.features if f != "last_action"]
    rows, done, t = [], False, 0
    while not done:
        feats = dict(zip(names, obs[:len(names)].tolist())) if env.cfg.features[:len(names)] == tuple(names) \
            else {}
        imb = env.current_imbalance()
        short, long_ = burst_composition(env)
        a = policy.act(obs, env)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        rows.append({"t": t, "imbalance": imb, "d_imbalance": feats.get("d_imbalance", np.nan),
                     "change_rate": feats.get("change_rate", np.nan),
                     "since_last": feats.get("since_last", np.nan),
                     "short_amp": short, "long_amp": long_, "action": a, "k": info["k"],
                     "rebalance": int(info["k"] > 0), "step_time": info["step_time"],
                     "compute_time": info["compute_time"], "ideal_time": info["ideal_time"]})
        t += 1
    return rows


# ---------------------------------------------------------------------- 분석
def fit_threshold_rule(imbalance: np.ndarray, rebalance: np.ndarray) -> tuple[float, float]:
    """`imbalance > θ` 로 재분배 여부를 예측할 때 일치율이 최대인 (θ, 일치율).

    후보 θ: 관측된 불균형 값들의 중간점 + 양 끝 (모두 재분배 / 전혀 안 함).
    """
    x = np.sort(np.unique(imbalance))
    cands = np.concatenate([[x[0] - 1e-9], (x[:-1] + x[1:]) / 2, [x[-1] + 1e-9]]) if len(x) > 1 \
        else np.array([x[0] - 1e-9, x[0] + 1e-9])
    # 정렬 후 누적합으로 모든 θ 의 일치율을 한 번에 계산
    order = np.argsort(imbalance)
    xs, ys = imbalance[order], rebalance[order].astype(float)
    n = len(xs)
    pos_left = np.concatenate([[0], np.cumsum(ys)])              # 왼쪽(≤θ, 예측 0)의 실제 1 개수
    idx = np.searchsorted(xs, cands, side="right")               # θ 이하 개수
    correct = (idx - pos_left[idx]) + (ys.sum() - pos_left[idx])  # 왼쪽 0 맞춤 + 오른쪽 1 맞춤
    best = int(np.argmax(correct))
    return float(cands[best]), float(correct[best] / n)


def rebalance_curve(rows, edges):
    imb = np.array([r["imbalance"] for r in rows])
    reb = np.array([r["rebalance"] for r in rows])
    b = np.clip(np.digitize(imb, edges) - 1, 0, len(edges) - 2)
    p = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        if (b == i).sum() >= 5:                                  # 표본 5개 미만 구간은 표시 안 함
            p[i] = reb[b == i].mean()
    return p


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="RL run 디렉터리 (…/<algo>_<pattern>)")
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--baseline", default="results/baselines/default/best.json")
    ap.add_argument("--episodes", type=int, default=10, help="EVAL_SEEDS 앞에서부터 사용할 에피소드 수")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(args.out or f"results/behavior/{args.pattern}")
    out.mkdir(parents=True, exist_ok=True)
    seeds = EVAL_SEEDS[:args.episodes]

    # ---------------------------------------------------------------- 1. 기록
    best = json.loads(Path(args.baseline).read_text(encoding="utf-8"))["best"][args.pattern]
    traces = {}          # label -> run_seed(휴리스틱은 None) -> rows
    heur = {"임계값": "threshold", "주기": "periodic"}
    for lab, fam in heur.items():
        env = make_env(args.pattern)
        pol = make_policy(fam, best[fam]["params"])
        traces[lab] = {None: [dict(r, episode=s) for s in seeds for r in trace_episode(env, pol, s)]}
    for run_dir, lab in zip(args.runs, args.labels):
        traces[lab] = {}
        for run_seed, pol, env_over, pat in load_rl_policies(Path(run_dir)):
            if pat != args.pattern:
                raise ValueError(f"{run_dir} 는 {pat} 패턴 모델")
            env = make_env(args.pattern, **env_over)
            traces[lab][run_seed] = [dict(r, episode=s) for s in seeds for r in trace_episode(env, pol, s)]

    flat = [dict(r, policy=lab, run_seed="" if rs is None else rs)
            for lab, by_run in traces.items() for rs, rows in by_run.items() for r in rows]
    write_csv(out / "traces.csv", flat)

    # ---------------------------------------------------------------- 2. 임계값 규칙 적합
    th_tuned = best["threshold"]["params"]["threshold"]
    lines = [f"# 행동 분석 — {args.pattern} 패턴",
             "",
             f"EVAL 에피소드 {len(seeds)}개 × 200 스텝. 튜닝된 임계값 휴리스틱: imbalance > {th_tuned} 이면 "
             f"a={best['threshold']['params']['action']}.",
             "",
             "## 1. 재분배 여부는 임계값 규칙으로 얼마나 설명되나",
             "",
             "`적합 θ`: 이 정책의 재분배 여부를 가장 잘 맞히는 `imbalance > θ` 규칙. "
             "`일치율`: 그 규칙과 결정이 같은 스텝 비율. "
             f"`튜닝 θ 일치율`: 휴리스틱의 θ={th_tuned} 규칙과의 일치율.",
             "",
             "| 정책 | run | 적합 θ | 일치율 | 튜닝 θ 일치율 | 재분배 비율 | 재분배 시 행동 분포 (a=1/2/3) |",
             "|---|---|---|---|---|---|---|"]
    fit_rows = []
    for lab, by_run in traces.items():
        for rs, rows in by_run.items():
            imb = np.array([r["imbalance"] for r in rows])
            reb = np.array([r["rebalance"] for r in rows])
            th, acc = fit_threshold_rule(imb, reb)
            acc_tuned = float(((imb > th_tuned).astype(int) == reb).mean())
            acts = np.array([r["action"] for r in rows if r["rebalance"]])
            mix = "/".join(f"{(acts == a).mean():.2f}" for a in (1, 2, 3)) if len(acts) else "–"
            fit_rows.append((lab, rs, th, acc, acc_tuned, reb.mean()))
            lines.append(f"| {lab} | {'–' if rs is None else rs} | {th:.3f} | {acc:.3f} | {acc_tuned:.3f} "
                         f"| {reb.mean():.3f} | {mix} |")
    for lab in args.labels:
        rs_rows = [f for f in fit_rows if f[0] == lab]
        if len(rs_rows) > 1:
            th_m, th_h = mean_ci([f[2] for f in rs_rows])
            acc_m, acc_h = mean_ci([f[3] for f in rs_rows])
            lines.append(f"| **{lab} 평균** | {len(rs_rows)}개 | {th_m:.3f} ± {th_h:.3f} | "
                         f"{acc_m:.3f} ± {acc_h:.3f} | | | |")

    # ---------------------------------------------------------------- 3. 재분배 확률 곡선
    all_imb = np.array([r["imbalance"] for r in flat])
    edges = np.linspace(0, np.quantile(all_imb, 0.99), 16)
    centers = (edges[:-1] + edges[1:]) / 2
    plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    # 휴리스틱: 고정 색 + 점선 계열, RL: 라벨 앞부분(DQN/PPO)의 색 + 같은 색 반복 시 다른 선 모양
    rl_labels = [lab for lab in traces if lab not in ("임계값", "주기")]
    line_style = {"임계값": (COLORS["임계값"], "--"), "주기": (COLORS["주기"], ":")}
    line_style.update(dict(zip(rl_labels, assign_styles(rl_labels))))
    for i, (lab, by_run) in enumerate(traces.items()):
        c, ls = line_style[lab]
        curves = np.array([rebalance_curve(rows, edges) for rows in by_run.values()])
        with warnings.catch_warnings():          # 표본 부족 구간(전부 NaN)은 그리지 않음
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(curves, axis=0)
            lo, hi = np.nanmin(curves, axis=0), np.nanmax(curves, axis=0)
        if len(curves) > 1:
            ax.fill_between(centers, lo, hi, color=c, alpha=0.15, linewidth=0)
        name = f"{lab} (run {len(curves)}개, 범위)" if len(curves) > 1 else f"튜닝된 {lab} 휴리스틱"
        ax.plot(centers, m, color=c, lw=2, ls=ls, marker="o", ms=4, label=name)
    ax.axvline(th_tuned, color=MUTED, lw=1, ls="-")
    ax.set_ylim(-0.03, 1.03)
    near_left = (th_tuned - ax.get_xlim()[0]) < 0.15 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    ax.annotate(f" 튜닝 θ = {th_tuned} " if near_left else f"튜닝 θ = {th_tuned} ", xy=(th_tuned, 0.5),
                xycoords=("data", "axes fraction"), ha="left" if near_left else "right", va="center",
                fontsize=8.5, color=INK2)
    ax.set_title(f"불균형별 재분배 확률 — {args.pattern} 패턴 (EVAL 에피소드 {len(seeds)}개)",
                 loc="left", fontsize=12, color=INK)
    ax.set_xlabel("행동 전 불균형 (max/mean - 1)", color=INK2)
    ax.set_ylabel("재분배할 확률", color=INK2)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.9, facecolor=SURFACE, edgecolor="none", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out / "rebalance_vs_imbalance.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- 4. 타임라인 (첫 에피소드, run 0)
    show = [(lab, by_run[min(by_run, key=lambda k: -1 if k is None else k)]) for lab, by_run in traces.items()]
    fig, axes = plt.subplots(len(show), 1, figsize=(9, 1.6 * len(show) + 0.8), dpi=150, sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    ep0 = seeds[0]
    for i, (ax, (lab, rows)) in enumerate(zip(axes, show)):
        style_axes(ax)
        rr = [r for r in rows if r["episode"] == ep0]
        t = [r["t"] for r in rr]
        c, ls = line_style[lab]
        ax.plot(t, [r["imbalance"] for r in rr], color=c, lw=1.6, ls=ls)
        reb_t = [r["t"] for r in rr if r["rebalance"]]
        ax.vlines(reb_t, 0, 0.08, transform=ax.get_xaxis_transform(), color=INK2, lw=1)
        tot = sum(r["step_time"] for r in rr)
        ax.set_ylabel(lab, color=INK2, rotation=0, ha="right", va="center", fontsize=9)
        ax.text(1.0, 0.92, f"재분배 {len(reb_t)}회 · 총 시간 {tot:.0f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, color=INK2)
    axes[0].set_title(f"에피소드 타임라인 — {args.pattern}, EVAL seed {ep0} "
                      f"(선: 행동 전 불균형, 아래 눈금: 재분배 시점)", loc="left", fontsize=11, color=INK)
    axes[-1].set_xlabel("스텝", color=INK2)
    fig.tight_layout()
    fig.savefig(out / "timeline.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- 5. 버스트 구성별
    if args.pattern == "burst":
        lines += ["", "## 2. 짧은 버스트를 무시하는가 (burst)", "",
                  f"불균형이 튜닝 θ={th_tuned} 를 넘은 스텝만 대상. 추가 부하(활성 버스트 진폭 합) 중 짧은 수명 "
                  "버스트 비중이 2/3 이상이면 '짧은 위주', 1/3 이하면 '긴 위주'.",
                  "",
                  "### 2-1. 원시 비교 (⚠️ 혼동 주의)",
                  "",
                  "짧은 버스트는 막 생겨 진폭이 큰 경우가 많아 **두 집단의 불균형 수준 자체가 다르다**. "
                  "결정이 불균형에 크게 좌우되므로 이 표만으로 결론 내리면 안 된다 → 2-2 참고.",
                  "",
                  "| 정책 | 짧은 위주: 재분배 확률 (스텝 수) | 긴 위주: 재분배 확률 (스텝 수) | 차이 (긴 − 짧은) "
                  "| 평균 불균형 (짧은 / 긴) |",
                  "|---|---|---|---|---|"]
        strat = {}
        for lab, by_run in traces.items():
            rows = [r for rs in by_run.values() for r in rs if r["imbalance"] > th_tuned]
            imb = np.array([r["imbalance"] for r in rows])
            frac = np.array([r["short_amp"] / (r["short_amp"] + r["long_amp"])
                             if r["short_amp"] + r["long_amp"] > 0 else np.nan for r in rows])
            reb = np.array([r["rebalance"] for r in rows])
            s_m, l_m = frac >= 2 / 3, frac <= 1 / 3
            ps = reb[s_m].mean() if s_m.any() else np.nan
            pl = reb[l_m].mean() if l_m.any() else np.nan
            lines.append(f"| {lab} | {ps:.3f} ({s_m.sum()}) | {pl:.3f} ({l_m.sum()}) | {pl - ps:+.3f} "
                         f"| {imb[s_m].mean():.2f} / {imb[l_m].mean():.2f} |")
            strat[lab] = (imb, reb, s_m, l_m)

        edges = [th_tuned, 0.4, 0.6, 0.9, 1.5, np.inf]
        bins = list(zip(edges[:-1], edges[1:]))
        lines += ["", "### 2-2. 불균형 구간별 비교 (층화)", "",
                  "같은 불균형 구간 안에서 짧은 위주 vs 긴 위주의 재분배 확률. 칸 = 긴 / 짧은 (스텝 수 긴, 짧은). "
                  "양쪽 모두 10스텝 이상인 구간만. `가중 평균 차이` = 구간별 (긴 − 짧은)을 min(n_긴, n_짧은)으로 "
                  "가중 평균. **양수면 같은 불균형에서도 짧은 버스트일 때 재분배를 덜 한다**(짧은 버스트를 무시).",
                  "",
                  "| 정책 | " + " | ".join(f"({a:g}, {b:g}]" for a, b in bins) + " | 가중 평균 차이 |",
                  "|---|" + "---|" * (len(bins) + 1)]
        for lab, (imb, reb, s_m, l_m) in strat.items():
            cells, diffs, ws = [], [], []
            for a, b in bins:
                m = (imb > a) & (imb <= b)
                S, Lm = m & s_m, m & l_m
                if S.sum() >= 10 and Lm.sum() >= 10:
                    ps, pl = reb[S].mean(), reb[Lm].mean()
                    cells.append(f"{pl:.2f} / {ps:.2f} ({Lm.sum()}, {S.sum()})")
                    diffs.append(pl - ps)
                    ws.append(min(S.sum(), Lm.sum()))
                else:
                    cells.append("–")
            wd = f"{np.average(diffs, weights=ws):+.3f}" if diffs else "–"
            lines.append(f"| {lab} | " + " | ".join(cells) + f" | {wd} |")

    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
