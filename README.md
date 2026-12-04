# RL 기반 메타 로드밸런서 (2D 메시 / 확산 로드밸런싱)

2D 메시 PE 구조(Cerebras WSE 유추) 위에서 시간에 따라 변하는 부하를 **확산(diffusion) 로드밸런싱**으로 재분배할 때,
**"언제, 얼마나 세게 재분배할 것인가"**를 강화학습 에이전트가 결정하도록 학습하는 프로젝트입니다.

> 진행 상황과 설계 결정 기록은 [progress.md](progress.md)를 참고하세요.

**보고서 (PPT):** [report/RL_meta_loadbalancer_report.pptx](report/RL_meta_loadbalancer_report.pptx) · 브라우저에서 보기: [PDF](report/RL_meta_loadbalancer_report.pdf)
(20211539 배재영, 21장. 생성 스크립트: [report/deck/build_deck.js](report/deck/build_deck.js))

## 문제 정의 요약

- **환경**: 8×8 PE 메시(설정 변경 가능), 4-이웃 연결. 셀별 작업량 `w(t)`는 부하 패턴(정적 핫스팟 / 이동 핫스팟 / 랜덤 버스트)이 결정합니다.
- **소유 행렬** `M[c, p]`: 셀 c의 작업 중 PE p가 맡은 비율. PE 부하는 `L = w @ M`.
  부하 패턴(작업이 *어디서 생기는가*)과 로드밸런서(*누가 계산하는가*)를 분리해서, 핫스팟이 움직여도 부하 보존이 깨지지 않습니다.
- **행동** (이산 4개): `{안 함, (α=0.1, k=2), (α=0.2, k=4), (α=0.2, k=16)}`. 확산을 α 세기로 k회 반복합니다.
- **보상**: 실험에서는 **초과 시간 보상** `-(스텝 시간 − 이상적 시간)/ref_load` (`reward_mode="excess"`)을 썼습니다. 기본값은 `-(스텝 시간)/ref_load` (`"time"`)입니다.
  - 스텝 시간 = `max PE 부하` + `c_mig × Σ_iter(PE 최대 송신량)` + `c_iter × k` + `c_fixed × [k>0]` (기본 c_mig 1.0, c_iter 0.05, c_fixed 0.5)
  - 이상적 시간(= 평균 부하)은 부하 패턴만으로 정해지고 행동과 무관해서, 두 보상의 최적 정책은 같습니다. 초과 시간 보상은 행동과 무관한 큰 성분을 빼서 학습을 안정시킵니다.
- **관측**: 불균형(max/mean−1), 변동계수, 불균형 변화량, 분포 변화율, 이웃 최대 부하차, 전체 부하 수준, 마지막 재분배 후 경과, 시간 진행률, 직전 행동 one-hot. ablation을 위해 특징을 골라 쓸 수 있습니다.

## 디렉터리 구조

```
project/
├── envs/          # 메시·확산(mesh.py), 부하 패턴(patterns.py), Gymnasium 환경(lb_env.py)
├── baselines/     # 휴리스틱 3종(안 함 / 주기 / 임계값) + 평가 루프 + 그리드 서치(tune.py)
├── agents/        # DQN(dqn.py), PPO(ppo.py) 직접 구현 (PyTorch)
├── experiments/   # seed 규약(seeds.py), RL 학습 실행기(train.py), 모델 평가(evaluate_model.py), 점검(sanity_check.py)
├── analysis/      # 신뢰구간(stats.py), 결과표(main_table.py, ablation_table.py, summarize_runs.py),
│                  # 그래프(plot_learning.py, report_figures.py), 행동 분석(behavior.py), 튜닝 일반화 점검
├── tests/         # 보존·수렴·비용·재현성·알고리즘·그래프 색 규칙 단위 테스트 (70개)
├── tools/         # progress.md 코드 해설 생성(build_code_doc.py), 업로드 모델 수집(collect_models.py)
└── results/       # 휴리스틱 튜닝(baselines/), 학습 로그(runs/), 업로드 모델(models/), 표(tables/), 그래프(figures/), 행동 분석(behavior/)
```

## 설치 및 실행

테스트한 환경: Windows 11, Python 3.14.3, torch 2.15.0 (CPU), gymnasium 1.4.0, numpy 2.5.4, matplotlib 3.11.2, CPU 22코어. GPU는 쓰지 않습니다.

```bash
pip install -r requirements.txt

# 단위 테스트 (확산 보존/비음수/수렴, 이동 비용, 패턴, 환경 API, seed 재현성)
python -m pytest

# 기본 설정에서 단순 정책 성능 점검
python -m experiments.sanity_check --seeds 5

# 휴리스틱 베이스라인 그리드 서치 튜닝 (약 1–2분, 멀티프로세스)
python -m baselines.tune                    # -> results/baselines/default/
python -m baselines.tune --quick            # 거친 그리드로 동작 확인
python -m baselines.tune --env-json "{\"c_mig\": 4.0}" --tag cmig4   # 다른 환경 설정으로 재튜닝
```

튜닝 결과 파일:
- `grid.csv`: 튜닝 seed에서 전 조합의 성능
- `best.json`: 선택된 파라미터와 메타데이터(커밋, seed, 경고)
- `eval_episodes.csv`: 평가 seed 에피소드별 결과
- `summary.md`: 평균 ± 95% CI

튜닝 일반화 점검: 튜닝 seed로 고른 설정이 평가 seed에서도 최적인지 확인합니다. 평가 seed에서 그리드 전체를 돌려 사후 최적과 비교하며, 약 2~3분 걸립니다.
```bash
python -m analysis.check_tuning_transfer   # -> results/tables/tuning_transfer.md
```

seed 규약은 [experiments/seeds.py](experiments/seeds.py)에 있습니다. 튜닝(0–19)과 평가(10000–10029)를 분리하고, RL도 같은 평가 seed로 비교합니다.

### 전체 재현 순서

보고서의 모든 숫자와 그림은 아래 순서로 다시 만들 수 있습니다. 시간은 22코어 CPU 기준이고, 학습은 run seed 5개를 병렬로 돌립니다. 전체 약 4~5시간 걸립니다.

```bash
# 1) 휴리스틱 튜닝 (각 1–2분)
python -m baselines.tune                                                          # 기본 설정
for c in 4 8 16; do python -m baselines.tune --patterns moving burst --env-json "{\"c_mig\": $c.0}" --tag cmig$c; done
python -m baselines.tune --patterns moving burst --env-json '{"c_fixed": 0.0, "c_iter": 0.2}' --tag cost_cfix0_citer02

# 2) RL 학습 (묶음당 DQN 약 10–20분, PPO 약 6–10분)
#    본 실험: DQN = 초과 보상 + γ 0.9, PPO = 초과 보상 + γ 0.99
for p in static moving burst; do
  python -m experiments.train --algo dqn --pattern $p --seeds 0 1 2 3 4 --tag main --env-json '{"reward_mode": "excess"}' --algo-json '{"gamma": 0.9}'
  python -m experiments.train --algo ppo --pattern $p --seeds 0 1 2 3 4 --tag main --env-json '{"reward_mode": "excess"}' --algo-json '{"gamma": 0.99}'
done
#    (보고서의 moving 결과는 같은 설정으로 먼저 돌린 stab_excess_g090, ppo_excess_g099 태그를 씁니다)
#    안정화 실험: --tag stab_<보상>_g<γ>, --env-json '{"reward_mode": "time"|"excess"}', --algo-json '{"gamma": ...}'
#    ablation 예: 마이그레이션 비용 ×4 (기본 베이스라인 대신 그 설정으로 튜닝한 베이스라인과 비교)
python -m experiments.train --algo ppo --pattern burst --seeds 0 1 2 3 4 --tag cmig4   --env-json '{"reward_mode": "excess", "c_mig": 4.0}' --algo-json '{"gamma": 0.99}'   --baseline results/baselines/cmig4/eval_episodes.csv
#    실행한 실험 전체의 정확한 설정: 각 results/runs/<태그>/<algo>_<패턴>/seed*/config.json

# 3) 결과표
python -m analysis.main_table              # -> results/tables/main_results.md
python -m analysis.ablation_table          # -> results/tables/ablation.md
python -m analysis.check_tuning_transfer   # -> results/tables/tuning_transfer.md

# 4) 그래프
python -m analysis.report_figures          # -> results/figures/report_*.png
python -m analysis.plot_learning --runs results/runs/main/dqn_burst results/runs/main/ppo_burst   --labels "DQN, γ=0.9" "PPO, γ=0.99" --pattern burst --out results/figures/main_learning_burst.png
python -m analysis.behavior --pattern burst --runs results/runs/main/dqn_burst results/runs/main/ppo_burst --labels DQN PPO
```

### 환경 사용 예

```python
from envs import make_env

env = make_env("moving")                     # "static" | "moving" | "burst"
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(2)
print(info["step_time"], info["compute_time"], info["mig_time"], info["overhead"])
```

설정은 `make_env(pattern, **overrides)`로 덮어씁니다. 예: `make_env("burst", height=16, width=16, c_mig=2.0, features=("imbalance", "since_last"))`.
전체 목록은 [envs/lb_env.py](envs/lb_env.py)의 `EnvConfig`를 보세요.

## 학습된 모델

**다운로드:** [results/models/](https://github.com/765PROAS/ML_project/tree/main/results/models)
`git clone`하면 코드와 함께 받아집니다. 모델 105개, 약 12MB입니다.

| 폴더 | 내용 | 개수 |
|---|---|---|
| [`results/models/main/`](https://github.com/765PROAS/ML_project/tree/main/results/models/main) | 본 실험: 3패턴(static, moving, burst) × DQN·PPO × seed 5 | 30 |
| [`results/models/ablation/`](https://github.com/765PROAS/ML_project/tree/main/results/models/ablation) | Ablation 15실험 × seed 5: 할인율(`gamma/`), 관측 특징 제거(`features/`), 마이그레이션 비용 ×4·×8(`cmig4/`, `cmig8/`), 비용 구조(`cost_cfix0_citer02/`) | 75 |

- [`results/models/manifest.csv`](results/models/manifest.csv): 모델마다 실험 설명, 알고리즘, 패턴, run seed, γ, 환경 설정, 평가 효율, 학습 시점의 커밋을 정리했습니다.
- 파일 경로 규칙: `results/models/<분류>/<실험>/seed<k>.pt` (k = run seed 0–4)
- 설정을 고르는 과정에서 채택되지 않은 후보 모델 25개는 올리지 않았습니다. 그 결과 숫자와 학습 곡선은 `results/runs/`의 CSV 로그로 들어 있습니다.

**평가 (모델 파일 하나로)**
```bash
python -m experiments.evaluate_model results/models/main/ppo_moving/seed0.pt
# 알고리즘 PPO, 패턴 moving, 환경 설정 {'reward_mode': 'excess'}
# 평가 에피소드 30개 (seed 10000–10029)
#   효율     0.6814 ± 0.0038
```
모델 파일에 알고리즘 설정, 패턴, 환경 설정이 함께 저장되어 있어서 다른 인자 없이 평가됩니다. 평가는 결정적이라 `manifest.csv`의 `eval_efficiency`와 같은 값이 나옵니다.

**코드에서 불러오기**
```python
from agents.dqn import DQNAgent, GreedyPolicy as DQNGreedy
from agents.ppo import PPOAgent, GreedyPolicy as PPOGreedy
from baselines.heuristics import run_episode
from envs import make_env

agent = PPOAgent.load("results/models/main/ppo_burst/seed0.pt")    # DQN이면 DQNAgent.load(...)
env = make_env("burst", reward_mode="excess")                      # 모델의 env_overrides와 같게
print(run_episode(env, PPOGreedy(agent), seed=10000)["efficiency"])
```

모델 모으기를 다시 하려면 `python tools/collect_models.py`를 실행합니다. `results/runs/`의 학습 결과에서 업로드 대상을 복사하고 `manifest.csv`를 다시 만듭니다.

## 평가 지표

- **총 실행 시간**: 에피소드(200 스텝) 동안 스텝 시간의 합. 작을수록 좋습니다.
- **효율** = `Σ ideal_time / Σ step_time` (1이 이상적). `ideal_time`은 완벽히 균등하고 비용이 0일 때의 스텝 시간(평균 부하)입니다.

## 결과

### 튜닝된 휴리스틱 베이스라인 (평가 에피소드 30개, 효율 평균 ± 95% CI)

| 패턴 | 안 함 | 주기 (최적 T) | 임계값 (최적 th) | 이상적 하한 |
|---|---|---|---|---|
| static | 0.355 ± 0.023 | 0.884 ± 0.009 (T=10) | **0.948 ± 0.004** (0.01) | 1.0 |
| moving | 0.355 ± 0.009 | 0.669 ± 0.004 (T=3) | **0.681 ± 0.004** (0.25) | 1.0 |
| burst  | 0.347 ± 0.009 | 0.627 ± 0.008 (T=4) | **0.689 ± 0.007** (0.25) | 1.0 |

상세: [results/baselines/default/summary.md](results/baselines/default/summary.md).

### 본 실험 (휴리스틱 vs DQN·PPO, 효율 평균 ± 95% CI)

| 정책 | static | moving | burst |
|---|---|---|---|
| 임계값 휴리스틱 | **0.948 ± 0.004** | **0.681 ± 0.004** | **0.689 ± 0.007** |
| DQN (초과 보상, γ 0.9) | 0.851 ± 0.009 | 0.671 ± 0.004 | 0.668 ± 0.011 |
| PPO (초과 보상, γ 0.99) | 0.931 ± 0.003 | 0.681 ± 0.001 | 0.683 ± 0.003 |

세 패턴 모두 RL이 튜닝된 임계값 휴리스틱을 넘지 못했습니다(PPO는 0~1.8% 차이로 근접).
- 상세 결과: [results/tables/main_results.md](results/tables/main_results.md)
- Ablation: [results/tables/ablation.md](results/tables/ablation.md)
- 휴리스틱 튜닝 일반화 점검: [results/tables/tuning_transfer.md](results/tables/tuning_transfer.md)
- 진행 기록과 해석: [progress.md](progress.md)

### 보고서용 그래프 (`python -m analysis.report_figures`)
| 그래프 | 내용 |
|---|---|
| [report_main_bars.png](results/figures/report_main_bars.png) | 본 실험: 3패턴 × 정책 5개 효율 ± 95% CI |
| [report_gamma.png](results/figures/report_gamma.png) | 할인율 γ 비교 (DQN 이동·정적, PPO 이동, 보상 방식) |
| [report_cmig.png](results/figures/report_cmig.png) | 마이그레이션 비용 ×1~×16에서 휴리스틱 vs RL |
| [report_heuristic_sensitivity.png](results/figures/report_heuristic_sensitivity.png) | 휴리스틱 파라미터(θ, T, 세기) 민감도 |
| [main_learning_*.png](results/figures/) | 패턴별 학습 곡선 (DQN·PPO vs 휴리스틱) |
| [results/behavior/](results/behavior/) | 행동 분석: 불균형별 재분배 확률, 에피소드 타임라인 |

그래프 색은 정책마다 고정입니다: DQN 파랑, PPO 주황, 임계값 청록, 주기 노랑, 안 함 분홍([analysis/style.py](analysis/style.py)). 같은 알고리즘의 변형(γ 등)은 선 모양으로 구분합니다.
