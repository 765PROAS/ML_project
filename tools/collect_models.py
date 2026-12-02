"""보고에 쓰는 학습 모델을 results/models/ 로 모으고 목록(manifest.csv)을 만든다.

    python tools/collect_models.py

- results/runs/ 의 모델은 .gitignore 로 제외되어 있고, 업로드 대상만 이 폴더로 복사해 커밋한다.
- main/      : 본 실험 (3 패턴 × DQN·PPO × seed 5) = 30개
- ablation/  : 보고서에 나오는 ablation 15 실험 × seed 5 = 75개
- 안정화 과정의 채택되지 않은 후보(dqn_v1, stab_time_g095, stab_excess_g095, stab_excess_g099, ppo_excess_g090)는
  올리지 않는다 (결과 숫자와 학습 곡선은 results/runs/ 의 CSV 로그로 커밋되어 있음).
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "models"

# (분류, 업로드 경로, 원본 실험 디렉터리, 설명)
MAIN = [
    ("main", "main/dqn_static", "main/dqn_static", "본 실험: static, DQN (초과 보상, γ 0.9)"),
    ("main", "main/dqn_moving", "stab_excess_g090/dqn_moving", "본 실험: moving, DQN (초과 보상, γ 0.9)"),
    ("main", "main/dqn_burst", "main/dqn_burst", "본 실험: burst, DQN (초과 보상, γ 0.9)"),
    ("main", "main/ppo_static", "main/ppo_static", "본 실험: static, PPO (초과 보상, γ 0.99)"),
    ("main", "main/ppo_moving", "ppo_excess_g099/ppo_moving", "본 실험: moving, PPO (초과 보상, γ 0.99)"),
    ("main", "main/ppo_burst", "main/ppo_burst", "본 실험: burst, PPO (초과 보상, γ 0.99)"),
]
ABLATION = [
    ("ablation", "ablation/gamma/dqn_static_g099", "abl_static_g099/dqn_static", "할인율: static DQN γ 0.99"),
    ("ablation", "ablation/features/ppo_burst_nodyn", "abl_feat_nodyn/ppo_burst",
     "특징 제거: burst PPO, d_imbalance·change_rate 제거"),
    ("ablation", "ablation/features/ppo_burst_imbonly", "abl_feat_imbonly/ppo_burst", "특징 제거: burst PPO, 불균형만"),
] + [
    ("ablation", f"ablation/cmig{c}/{a}_{p}", f"cmig{c}/{a}_{p}",
     f"마이그레이션 비용 ×{c}: {p}, {a.upper()}")
    for c in (4, 8) for a in ("dqn", "ppo") for p in ("moving", "burst")
] + [
    ("ablation", f"ablation/cost_cfix0_citer02/{a}_{p}", f"cost_cfix0_citer02/{a}_{p}",
     f"비용 구조 (c_fixed 0, c_iter 0.2): {p}, {a.upper()}")
    for a in ("dqn", "ppo") for p in ("moving", "burst")
]


def main():
    rows = []
    for group, dst, src, desc in MAIN + ABLATION:
        seeds = sorted((RUNS / src).glob("seed*"))
        if len(seeds) != 5:
            raise SystemExit(f"{src}: seed 디렉터리 {len(seeds)}개 (5개여야 함)")
        for sd in seeds:
            model = sd / "model.pt"
            if not model.exists():
                raise SystemExit(f"없음: {model}")
            cfg = json.loads((sd / "config.json").read_text(encoding="utf-8"))
            final = json.loads((sd / "final.json").read_text(encoding="utf-8"))
            target = OUT / dst / f"{sd.name}.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model, target)
            rows.append({"group": group, "path": target.relative_to(ROOT).as_posix(),
                         "source": (sd / "model.pt").relative_to(ROOT).as_posix(),
                         "description": desc, "algo": cfg["algo"].upper(), "pattern": cfg["pattern"],
                         "run_seed": cfg["run_seed"], "gamma": cfg["algo_config"]["gamma"],
                         "env_overrides": json.dumps(cfg["env_overrides"], ensure_ascii=False),
                         "eval_efficiency": round(final["efficiency"], 4),
                         "git_commit_at_training": cfg["git_commit"]})
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_main = sum(r["group"] == "main" for r in rows)
    size = sum((ROOT / r["path"]).stat().st_size for r in rows) / 1e6
    print(f"모델 {len(rows)}개 복사 (본 실험 {n_main}, ablation {len(rows) - n_main}), {size:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
