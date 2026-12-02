"""Ablation 결과표 3종.

    python -m analysis.ablation_table            # -> results/tables/ablation.md

1. 마이그레이션 비용 스케일 (c_mig × 1, 4, 8, 16): 설정마다 **그 설정으로 다시 튜닝한** 휴리스틱과 비교
   (×16 은 휴리스틱만: 재분배 자체가 손해인 경계 확인용)
2. 관측 특징 제거 (burst, PPO): 전체 특징 / 시간 변화 특징 제거 / 불균형만
3. 할인율 (static, DQN): γ 0.9 vs 0.99 (+ PPO 참고)
4. 비용 구조 (c_fixed 0 + c_iter 0.2): 세기 선택이 의미 있는 설정. 휴리스틱은 세기 하나만, RL 은 섞어 쓸 수 있음

효율: RL 은 run 5개 평균 ± 95% CI (run 단위), 휴리스틱은 EVAL 30 에피소드 평균 ± 95% CI.
vs 임계값: 같은 설정·같은 EVAL 에피소드의 튜닝된 임계값 대비 총 시간 차이 (%), 음수면 임계값보다 빠름.
아직 없는 실험은 "–".
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from analysis.stats import mean_ci
from analysis.summarize_runs import load_group

BASE = {1: "results/baselines/default", 4: "results/baselines/cmig4",
        8: "results/baselines/cmig8", 16: "results/baselines/cmig16"}
RL_DIRS = {  # (c_mig 배수, 알고리즘, 패턴) -> 실험 디렉터리
    (1, "DQN", "moving"): "results/runs/stab_excess_g090/dqn_moving",
    (1, "PPO", "moving"): "results/runs/ppo_excess_g099/ppo_moving",
    (1, "DQN", "burst"): "results/runs/main/dqn_burst",
    (1, "PPO", "burst"): "results/runs/main/ppo_burst",
    **{(c, a, p): f"results/runs/cmig{c}/{a.lower()}_{p}"
       for c in (4, 8) for a in ("DQN", "PPO") for p in ("moving", "burst")},
}
FEATURE_DIRS = (("전체 특징 (12차원)", "results/runs/main/ppo_burst"),
                ("시간 변화 특징 제거 (d_imbalance, change_rate)", "results/runs/abl_feat_nodyn/ppo_burst"),
                ("불균형만 (1차원)", "results/runs/abl_feat_imbonly/ppo_burst"))
COST_BASE = "results/baselines/cost_cfix0_citer02"
COST_DIRS = {(a, p): f"results/runs/cost_cfix0_citer02/{a.lower()}_{p}"
             for a in ("DQN", "PPO") for p in ("moving", "burst")}
GAMMA_DIRS = (("DQN, γ = 0.9", "results/runs/main/dqn_static"),
              ("DQN, γ = 0.99", "results/runs/abl_static_g099/dqn_static"),
              ("PPO, γ = 0.99 (참고)", "results/runs/main/ppo_static"))


def load_heuristics(base_dir: str, pattern: str):
    """{정책: {seed: (효율, 총 시간)}}, 파일이 없으면 None."""
    path = Path(base_dir) / "eval_episodes.csv"
    if not path.exists():
        return None
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["pattern"] == pattern:
                out.setdefault(r["policy"], {})[int(r["seed"])] = (float(r["efficiency"]), float(r["total_time"]))
    return out or None


def rl_cell(run_dir: str, threshold_tt: dict | None):
    """(효율 평균, CI, 임계값 대비 % 평균, CI, run 수) 또는 None."""
    d = Path(run_dir)
    if not d.exists():
        return None
    runs = load_group(d)
    if not runs:
        return None
    em, eh = mean_ci([r["final"]["efficiency"] for r in runs])
    if threshold_tt:
        tmean = np.mean(list(threshold_tt.values()))
        dm, dh = mean_ci([np.mean([t - threshold_tt[s] for s, t in r["eval"].items()]) / tmean * 100
                          for r in runs])
    else:
        dm = dh = np.nan
    return em, eh, dm, dh, len(runs)


def heur_cell(h: dict, fam: str):
    eps = h[fam]
    th = h["threshold"]
    tmean = np.mean([v[1] for v in th.values()])
    em, eh = mean_ci([v[0] for v in eps.values()])
    dm, dh = mean_ci([(v[1] - th[s][1]) / tmean * 100 for s, v in eps.items()])
    return em, eh, dm, dh, len(eps)


def fmt(cell, ref=False):
    if cell is None:
        return "–", "–"
    em, eh, dm, dh, n = cell
    e = f"{em:.3f} ± {eh:.3f}"
    if ref:
        return e, "0 (기준)"
    d = "–" if np.isnan(dm) else (f"{dm:+.1f}% ± {dh:.1f}%" if n > 1 else f"{dm:+.1f}%")
    return e, d


def best_params(base_dir: str, pattern: str):
    import json
    p = Path(base_dir) / "best.json"
    if not p.exists():
        return {}
    b = json.loads(p.read_text(encoding="utf-8"))["best"].get(pattern, {})
    return {fam: " ".join(f"{k}={v}" for k, v in b[fam]["params"].items()) for fam in b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables/ablation.md")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    L = ["# Ablation 결과", "",
         "효율 = Σ 이상적 시간 / Σ 실제 시간 (↑). vs 임계값 = **같은 설정으로 튜닝한** 임계값 휴리스틱 대비 "
         "같은 EVAL 에피소드 총 시간 차이 (음수면 더 빠름). RL CI 단위 = run seed 5개, 휴리스틱 = 에피소드 30개.", ""]

    # ------------------------------------------------------------ 1. c_mig
    L += ["## 1. 마이그레이션 비용 스케일 (c_mig)", ""]
    for pat in ("moving", "burst"):
        L += [f"### {pat}", "",
              "| c_mig | 안 함 | 주기 | 임계값 | DQN | PPO | DQN vs 임계값 | PPO vs 임계값 | 선택된 휴리스틱 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in (1, 4, 8, 16):
            h = load_heuristics(BASE[c], pat)
            if h is None:
                continue
            th_tt = {s: v[1] for s, v in h["threshold"].items()}
            none_e, _ = fmt(heur_cell(h, "none"))
            per_e, _ = fmt(heur_cell(h, "periodic"))
            thr_e, _ = fmt(heur_cell(h, "threshold"), ref=True)
            dqn = rl_cell(RL_DIRS[(c, "DQN", pat)], th_tt) if (c, "DQN", pat) in RL_DIRS else None
            ppo = rl_cell(RL_DIRS[(c, "PPO", pat)], th_tt) if (c, "PPO", pat) in RL_DIRS else None
            (de, dd), (pe, pd) = fmt(dqn), fmt(ppo)
            bp = best_params(BASE[c], pat)
            L.append(f"| ×{c} (= {c:.1f}) | {none_e} | {per_e} | {thr_e} | {de} | {pe} | {dd} | {pd} "
                     f"| 주기 `{bp.get('periodic', '')}`, 임계값 `{bp.get('threshold', '')}` |")
        L.append("")
    L += ["×16 은 휴리스틱만 평가 (최적 휴리스틱이 거의 재분배하지 않음 → RL 비교 생략).", ""]

    # ------------------------------------------------------------ 2. 특징 제거
    h = load_heuristics(BASE[1], "burst")
    th_tt = {s: v[1] for s, v in h["threshold"].items()}
    thr_e, _ = fmt(heur_cell(h, "threshold"), ref=True)
    L += ["## 2. 관측 특징 제거 (burst, PPO γ 0.99, 초과 보상)", "",
          "시간 변화 특징이 짧은/긴 버스트 구분의 단서. 제거해도 성능이 같으면 RL 은 그 정보를 쓰지 않았던 것.", "",
          "| 관측 | 효율 | vs 임계값 |", "|---|---|---|",
          f"| (튜닝된 임계값 휴리스틱) | {thr_e} | 0 (기준) |"]
    for name, d in FEATURE_DIRS:
        e, dd = fmt(rl_cell(d, th_tt))
        L.append(f"| {name} | {e} | {dd} |")
    L.append("")

    # ------------------------------------------------------------ 3. γ
    h = load_heuristics(BASE[1], "static")
    th_tt = {s: v[1] for s, v in h["threshold"].items()}
    thr_e, _ = fmt(heur_cell(h, "threshold"), ref=True)
    L += ["## 3. 할인율 (static)", "",
          "가설: static 은 불균형을 한 번 고치면 남은 모든 스텝에서 이득이 남으므로, γ = 0.9(유효 지평 약 10스텝)는 "
          "작은 불균형을 고치는 가치를 과소평가한다.", "",
          "| 설정 | 효율 | vs 임계값 |", "|---|---|---|",
          f"| (튜닝된 임계값 휴리스틱) | {thr_e} | 0 (기준) |"]
    for name, d in GAMMA_DIRS:
        e, dd = fmt(rl_cell(d, th_tt))
        L.append(f"| {name} | {e} | {dd} |")
    L.append("")

    # ------------------------------------------------------------ 4. 비용 구조 (세기 선택)
    L += ["## 4. 세기 선택이 의미 있는 비용 구조 (c_fixed 0, c_iter 0.2)", "",
          "기본 비용(c_fixed 0.5)에서는 착수 고정 비용 때문에 '한 번에 세게'가 항상 유리해 a=1, 2 가 쓰이지 않음. "
          "고정 비용을 없애고 iteration 비용을 키우면 중간 세기가 최적이 될 수 있음. "
          "휴리스틱은 세기 하나만, RL 은 상태에 따라 섞어 쓸 수 있음.", "",
          "| 패턴 | 안 함 | 주기 | 임계값 | DQN | PPO | DQN vs 임계값 | PPO vs 임계값 | 선택된 휴리스틱 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for pat in ("moving", "burst"):
        h = load_heuristics(COST_BASE, pat)
        if h is None:
            L.append(f"| {pat} | – | – | – | – | – | – | – | (튜닝 전) |")
            continue
        th_tt = {sd: v[1] for sd, v in h["threshold"].items()}
        none_e, _ = fmt(heur_cell(h, "none"))
        per_e, _ = fmt(heur_cell(h, "periodic"))
        thr_e, _ = fmt(heur_cell(h, "threshold"), ref=True)
        (de, dd) = fmt(rl_cell(COST_DIRS[("DQN", pat)], th_tt))
        (pe, pd) = fmt(rl_cell(COST_DIRS[("PPO", pat)], th_tt))
        bp = best_params(COST_BASE, pat)
        L.append(f"| {pat} | {none_e} | {per_e} | {thr_e} | {de} | {pe} | {dd} | {pd} "
                 f"| 주기 `{bp.get('periodic', '')}`, 임계값 `{bp.get('threshold', '')}` |")
    md = "\n".join(L) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
