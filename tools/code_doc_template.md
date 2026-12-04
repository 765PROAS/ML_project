# 부록: 명세 · 코드 구조 · 코드 해설

> 이 장은 `python tools/build_code_doc.py`로 생성됩니다. 설명은 [tools/code_doc_template.md](tools/code_doc_template.md)에서 고치고, 함수 원문은 실제 소스에서 자동으로 들어갑니다. **이 장을 progress.md에서 직접 고치면 다음 생성 때 덮어써집니다.**
> 원문 블록(▶ 원문 …)을 클릭하면 펼쳐집니다.

---

## A. 문제 요구사항 및 명세

### A1. 과제 요구사항 (핸드아웃)

| 구분 | 요구사항 | 이 프로젝트의 대응 |
|---|---|---|
| 주제 | (가장 권장) 새 데이터/환경으로 RL 프레임워크 설계 | 2D 메시 확산 로드밸런싱 시뮬레이터를 직접 설계 |
| 구현 | Python으로 RL 알고리즘 구현, 인터넷 코드 복사 금지 | DQN·PPO 직접 구현 (강의 예제 구조 기반) |
| AI 코딩 | 허용, 단 코드를 직접 검증 | 단위 테스트, 이 문서의 코드 해설 |
| 제출 | 코드를 GitHub에 올리고 README에 실행 방법 작성 | 저장소 `765PROAS/ML_project`, README |
| 모델 | 학습된 모델을 다운로드할 수 있게 하고 README에 링크 | `results/models/` (본 실험 30 + ablation 75, `manifest.csv`), README "학습된 모델" 절 |
| 보고서 | PPT, GitHub와 사이버캠퍼스에 제출, **첫 슬라이드에 학번/이름 + GitHub 링크** | 12/6–8 작성 예정 |
| 보고서 내용 | 주제·목표 / 환경·데이터 / state·action·reward / 알고리즘·하이퍼파라미터 / 실험 셋업·지표 / 결과(그래프·표, **알고리즘 비교, 하이퍼파라미터 비교, seed 변경 + 신뢰구간**) / 토의·결론 | 아래 명세, 본 실험 |
| 평가 | 문제 정의·환경 25 / 알고리즘·실험 설계 30 / 결과 분석 30 / 보고서·코드·README 15 | |

### A2. 문제 정의

2D 메시 PE 위에서 부하가 시간에 따라 변합니다. 재분배 자체는 기존 **확산 알고리즘**이 하고, 에이전트는 매 스텝 **재분배 여부와 세기(α, k)**를 고릅니다.
- 트레이드오프: 재분배를 자주 하면 오버헤드가 커지고, 드물게 하면 불균형이 쌓입니다.
- 목표: 에피소드 총 실행 시간 `Σ_t step_time_t`를 최소화하는 것입니다.

### A3. 환경 명세

**구성 요소**

| 기호 | 의미 | 크기 / 기본값 |
|---|---|---|
| H × W | PE 메시, 4-이웃 연결 | 8 × 8 (P = 64) |
| s | PE 하나가 처음에 담당하는 셀 블록 한 변 | 1 (셀 격자 = PE 격자, C = 64) |
| `w[c]` | 셀 c의 작업량. **부하 패턴이 결정** | (C,), 항상 base(=1) 이상 (잡음이 없을 때) |
| `M[c,p]` | 셀 c의 작업 중 PE p가 맡은 비율. **로드밸런서가 바꿈** | (C, P), 행 합 1, 비음수 |
| `L = w @ M` | PE별 부하 | (P,) |

**확산 1회** (Jacobi, 동시 갱신):
- 흐름: `flow[p→q] = α · max(L_p − L_q, 0)`
- 이동 방식: p가 가진 작업을 비율 `flow / L_p`만큼, 셀 구성 그대로 q로 옮깁니다.
- 행렬로 쓰면 `M ← M K`이고, K는 행 확률 행렬입니다. α ≤ 0.25이면 K ≥ 0이라 셀 단위 보존과 비음수가 보장됩니다.

**부하 패턴** (셀 좌표에서 정의)

| 패턴 | 생성 | 기본 파라미터 |
|---|---|---|
| static | 가우시안 핫스팟 2개, 위치 고정 | A = 4, σ = 1.2 |
| moving | 가우시안 2개가 일정 속도로 이동, 벽에서 반사 | A = 4, σ = 1.2, 속도 0.15셀/스텝 |
| burst | 매 스텝 확률 0.15로 버스트 생성, 지수 감쇠 | A = 6 × U(0.5, 1.5), σ = 1.0. 수명은 60% 확률로 3, 40% 확률로 40. 동시 최대 16개, 진폭 ≤ 0.05면 소멸 |

**한 스텝의 순서**: 관측(w_t, M) → 행동 → 확산 k회 → 스텝 시간 계산 → 패턴 진행(w_{t+1}) → 다음 관측

**비용 모델 (스텝 시간)**
```
step_time = max_p L_p                          계산: 가장 느린 PE (확산 후 부하)
          + c_mig  · Σ_iter max_p outflow_p    마이그레이션: 링크 병렬 전송 → 가장 바쁜 PE가 결정
          + c_iter · k                         iteration마다 이웃 부하 교환 지연
          + c_fixed · [k > 0]                  재분배 착수 고정 오버헤드
          + c_locality · 평균 hop 변위            (선택, 기본 0)
기본값: c_mig = 1.0, c_iter = 0.05, c_fixed = 0.5, c_locality = 0
```

**보상**
- `reward_mode="time"`(기본): `r = −step_time / ref_load`
- `reward_mode="excess"`: `r = −(step_time − ideal_time) / ref_load`
  - `ideal_time = mean_p L_p = Σw / P`로, 행동과 무관합니다. 그래서 두 보상의 최적 정책은 같습니다.
- `ref_load = base · C / P = 1`(상수)입니다. 보상 합을 최대화하는 것이 총 실행 시간을 최소화하는 것과 같습니다.

**행동** (`Discrete(4)`)

| a | (α, k) | 의미 |
|---|---|---|
| 0 | (0, 0) | 재분배 안 함 |
| 1 | (0.1, 2) | 약 |
| 2 | (0.2, 4) | 중 |
| 3 | (0.2, 16) | 강 |

**관측** (`Box`, 기본 12차원). 모두 행동 전 시점의 `L = w_t @ M`으로 계산합니다.

| 특징 | 식 | 의미 |
|---|---|---|
| imbalance | max L / mean L − 1 | 현재 불균형 |
| cv | std L / mean L | 변동계수 |
| d_imbalance | imbalance − (직전 스텝 **재분배 후** 불균형) | 패턴에 의한 불균형 변화 |
| change_rate | ‖L − L_직전 재분배 후‖₁ / ΣL | 부하 분포가 얼마나 움직였나 |
| max_grad | max_(p→q) (L_p − L_q) / mean L | 이웃 간 최대 차 (확산 속도의 단서) |
| load_level | mean L / ref_load | 전체 작업량 수준 |
| since_last | min(마지막 재분배 후 스텝, 50) / 50 | |
| time_frac | t / 200 | 시간 제한형 태스크라 시간을 상태에 포함 |
| last_action | 직전 행동 one-hot (4차원) | |

**에피소드**: 200 스텝 고정입니다. `terminated`는 항상 False이고, 200번째 스텝에서 `truncated=True`가 됩니다.

### A4. 평가 명세

- **효율** = `Σ ideal_time / Σ step_time` (1이 이상적, 높을수록 좋음)
- **총 시간** = `Σ step_time` (낮을수록 좋음)

**seed 분리**

| seed | 범위 | 용도 |
|---|---|---|
| TUNE | 0–19 | 휴리스틱 그리드 서치 |
| EVAL | 10000–10029 | 최종 보고. 휴리스틱과 RL이 같은 에피소드 |
| VALID | 20000–20009 | RL 학습 곡선 |
| 학습 | 100000 + run·10⁶ + 에피소드 번호 | RL 학습 중 환경 |
| RUN | 0–4 | RL 신경망 초기화·탐색. 신뢰구간 단위 |

**비교 규칙**
- RL 보고 모델은 **학습의 마지막 모델**입니다(체크포인트 선택 없음).
- 휴리스틱과는 같은 EVAL 에피소드에서 짝지은 차이로 비교합니다.
- 신뢰구간은 t-분포 95%입니다. RL은 run seed를 단위로, 휴리스틱은 에피소드를 단위로 계산합니다.

### A5. 알고리즘 명세 (기본 하이퍼파라미터)

| DQN | 값 | PPO | 값 |
|---|---|---|---|
| 네트워크 | MLP 128-128 (ReLU) | 네트워크 | 정책·가치 분리 MLP 128-128 (tanh), 직교 초기화 |
| lr | 5e-4 (Adam) | lr | 3e-4 (Adam), 선형 감소 |
| γ | 0.99 | γ / λ | 0.99 / 0.95 |
| batch / buffer | 64 / 100k | n_steps / minibatch / epochs | 2048 / 256 / 10 |
| learning_starts | 5k | clip ε | 0.2 |
| target update | 1000 스텝 hard copy | entropy / value 계수 | 0.01 / 0.5 |
| ε | 1.0 → 0.05 (총 스텝의 30%) | grad clip | 0.5 |
| loss / grad clip | Huber / 10 | 보상 스케일 | 0.1 |
| Double / Dueling | True / False | 평가 | argmax 행동 |
| 보상 스케일 | 0.1 | | |

---

## B. 코드 구조와 뼈대

### B1. 디렉터리와 파일 역할

```
project/
├── envs/                     ── 환경 (문제 정의)
│   ├── mesh.py               Mesh2D(위상·초기 소유), diffusion_step / diffuse (확산)
│   ├── patterns.py           LoadPattern + Static/Moving/RandomBurst, make_pattern
│   └── lb_env.py             EnvConfig, MeshLBEnv (Gymnasium), make_env
├── baselines/                ── 비교 대상
│   ├── heuristics.py         NoRebalance / Periodic / Threshold / FixedAction, run_episode, evaluate
│   └── tune.py               그리드 서치 → best.json, summary.md
├── agents/                   ── RL 알고리즘 (직접 구현)
│   ├── dqn.py                DQNConfig, QNet/DuelingQNet, ReplayBuffer, DQNAgent, train
│   └── ppo.py                PPOConfig, ActorCritic, compute_gae, PPOAgent, train
├── experiments/              ── 실행
│   ├── seeds.py              seed 규약
│   ├── train.py              RL 학습 실행기 (병렬 run seed, VALID/EVAL 평가)
│   ├── evaluate_model.py     업로드한 모델 파일(.pt) 하나를 EVAL seed에서 평가
│   └── sanity_check.py       단순 정책 점검
├── analysis/                 ── 결과 분석
│   ├── stats.py              t-분포 95% 신뢰구간
│   ├── summarize_runs.py     실험 집계 표
│   ├── plot_learning.py      학습 곡선 그래프
│   ├── behavior.py           행동 분석 (언제 재분배하나, 임계값 규칙 적합)
│   ├── main_table.py         본 실험 종합 결과표 (3패턴 × 휴리스틱 3종 + RL 2종)
│   ├── ablation_table.py     ablation 결과표 4종
│   ├── report_figures.py     보고서용 그래프 4장 (본 실험 막대, γ 비교, 마이그레이션 비용, 휴리스틱 민감도)
│   ├── style.py              그래프 공통 색·글꼴 (정책별 고정 색)
│   └── check_tuning_transfer.py  튜닝 일반화 점검 (튜닝 seed 선택 vs 평가 seed 사후 최적)
├── tests/                    ── 단위 테스트 (pytest)
├── tools/                    ── 이 문서 생성기(build_code_doc.py), 업로드 모델 수집(collect_models.py)
├── report/                   ── 보고서 초안 (abstract.md)
└── results/                  ── baselines/, runs/, figures/
```

### B2. 모듈 의존 관계

```
envs.mesh, envs.patterns  (서로 독립, 외부 의존은 numpy만)
        ▲
envs.lb_env ──▶ envs.mesh, envs.patterns, gymnasium
        ▲
baselines.heuristics ──(env 객체 사용)
baselines.tune ──▶ heuristics, analysis.stats, experiments.seeds
agents.dqn / agents.ppo ──(env 인터페이스만 사용: reset/step/observation_space/action_space)
experiments.train ──▶ agents.*, baselines.heuristics.run_episode, baselines.tune(git_commit, write_csv),
                      analysis.stats, experiments.seeds
analysis.summarize_runs ──▶ experiments.train(load_baseline, METRIC_NEUTRAL_KEYS), analysis.stats
analysis.plot_learning ──▶ baselines.tune.make_policy, baselines.heuristics.evaluate, analysis.stats
```
에이전트는 Gymnasium API에만 의존합니다. 그래서 환경 내부(M, 패턴)를 몰라도 되고, 반대로 환경도 에이전트를 모릅니다.

### B3. 실행 흐름

**(1) 환경 1 스텝** — `MeshLBEnv.step(a)`
```
actions[a] → (α, k)
k > 0 ? diffuse(w, M, mesh, α, k) ─▶ diffusion_step × k ─▶ M 갱신, 이동량 기록
L = w @ M → compute_time = max L, ideal_time = mean L
mig_time, overhead, locality → step_time → reward
pattern.step() → w_{t+1} → _obs() → (obs, reward, False, truncated, info)
```

**(2) 휴리스틱 튜닝** — `python -m baselines.tune`
```
build_grid → (패턴 × 설정 × TUNE seeds) 작업 목록 → Pool.map(_job) ─▶ run_episode
→ grid.csv → 패턴·정책군별 최소 총 시간 선택 (+경계 경고)
→ 선택 설정을 EVAL seeds에서 재평가 → eval_episodes.csv, summary.csv/md, best.json
```

**(3) RL 학습** — `python -m experiments.train --algo dqn|ppo`
```
main → run seed별 작업 → Pool.map(run_one)
run_one: make_env → agents.<algo>.train(env, cfg, run_seed, train_env_seed, on_episode, on_eval)
           ├ 매 에피소드: train_log 행 추가
           └ eval_interval마다: GreedyPolicy로 VALID 평가 → valid_log 행 추가
         → 마지막 모델을 EVAL에서 평가 → model.pt, *_log.csv, eval_episodes.csv, final.json
main → run 요약 + 휴리스틱과 짝지은 비교 출력
```

---

## C. 코드 해설 (실행 흐름 순)

### C1. 메시와 확산 — `envs/mesh.py`

#### `Mesh2D`
PE 메시의 위상과 셀 격자를 담는 클래스입니다.

| 속성 | 의미 |
|---|---|
| `H, W, P` | PE 메시 크기, PE 수 = H·W |
| `s` | `cells_per_pe`. PE 하나의 초기 셀 블록 한 변 |
| `cell_H, cell_W, C` | 셀 격자 크기 = (H·s, W·s), 셀 수 |
| `edges` | (E, 2) 방향 간선 (p, q). 양방향 모두 포함하고, 8×8이면 E = 224 |
| `degree` | PE별 이웃 수 (모서리 2, 변 3, 내부 4) |

@@SRC envs/mesh.py::Mesh2D.__init__@@

- `_build_edges`: 각 PE (i, j)에서 상·하·좌·우 이웃이 메시 안에 있으면 간선 (p, q)를 추가합니다. 같은 쌍이 (p, q)와 (q, p) 두 번 나옵니다.

@@SRC envs/mesh.py::Mesh2D._build_edges@@

- `initial_ownership`: 셀 번호 c를 셀 좌표 (ci, cj)로 바꾸고, 그 셀이 속한 블록의 PE `owner = (ci // s)·W + (cj // s)`에 비율 1을 줍니다. 결과는 s = 1이면 단위행렬, s > 1이면 PE마다 s² 개의 셀을 가진 블록 행렬입니다.

@@SRC envs/mesh.py::Mesh2D.initial_ownership@@

- `hop_distance`: PE 번호를 좌표로 바꿔 맨해튼 거리(메시 hop 수)를 계산합니다. 배열을 넣으면 브로드캐스팅됩니다. 환경에서 "셀의 원래 PE ↔ 모든 PE" 거리 행렬을 만들 때 씁니다.

@@SRC envs/mesh.py::Mesh2D.hop_distance@@

#### `diffusion_step(w, M, mesh, alpha)` — 확산 1회
입력은 셀 작업량 `w` (C,), 소유 행렬 `M` (C, P), 확산 계수 `alpha`입니다. 출력은 `(M_new, {"outflow", "volume"})`입니다.

| 변수 | 모양 | 의미 |
|---|---|---|
| `Lg` | (H, W) | PE 부하 `w @ M`을 메시 모양으로 바꾼 것 |
| `dh`, `dv` | (H, W−1), (H−1, W) | 가로/세로 이웃 부하 차. `dh[i,j] = L(i,j) − L(i,j+1)` |
| `f_right`, `f_left`, `f_down`, `f_up` | 같은 모양 | 방향별 흐름량 `α·max(차, 0)`. 높은 쪽 → 낮은 쪽 한 방향만 0이 아님 |
| `outflow` | (H, W) | PE별 송신 총량 (4방향 합) |
| `ratio(f, Ls)` | | 흐름 / 보내는 PE 부하. 부하가 0이면 0 |
| `r_right` 등 | | 보내는 PE가 해당 방향으로 내보내는 비율 |
| `out_ratio` | (H, W) | PE별 총 송신 비율. α ≤ 0.25이면 ≤ 1 |
| `Mg`, `Mn` | (C, H, W) | M을 (셀, PE행, PE열)로 본 것, 갱신 결과 |

동작 순서:
1. α 범위 [0, 0.25]를 검사합니다. 벗어나면 K에 음수가 생길 수 있어서 거부합니다.
2. 4방향 흐름을 동시에(Jacobi) 계산합니다. 모든 흐름은 갱신 **전**의 L 기준입니다.
3. `Mn = Mg·(1 − out_ratio)`: 각 PE는 보내고 남은 비율만큼 자기 셀 구성을 유지합니다.
4. 4방향 슬라이스 덧셈: 이웃이 보낸 몫 `Mg[이웃]·r`을 받습니다. 이것이 `M @ K`를 K를 만들지 않고 계산하는 방식이고, 밀집 행렬 곱보다 빠릅니다.
5. 부동소수 오차로 생긴 −1e-17 같은 값을 0으로 자릅니다.
6. `volume = Σ outflow`를 반환합니다. 모든 이동이 1 hop이므로 "이동량 × hop"과 같습니다.

순 흐름은 `L − α·Lap·L`(그래프 라플라시안 명시적 스킴)과 같습니다. 그래서 α = 0.25에서는 체커보드 모드가 감쇠하지 않습니다(테스트 `test_net_flow_is_linear_diffusion`).

@@SRC envs/mesh.py::diffusion_step@@

#### `diffuse(w, M, mesh, alpha, iters)` — 확산 k회
`diffusion_step`을 `iters`번 반복하면서 iteration별 총 이동량(`volume_per_iter`)과 PE 최대 송신량(`max_outflow_per_iter`)을 기록합니다.
- w는 한 스텝 안에서 고정이라 iteration마다 L만 바뀝니다.
- 다른 hop 수로 이동한 작업은 iteration마다 한 번씩 계상됩니다. 그래서 2 hop 이동은 두 번 셉니다.

@@SRC envs/mesh.py::diffuse@@

---

### C2. 부하 패턴 — `envs/patterns.py`

#### `_gaussian(cell_H, cell_W, ci, cj, sigma)`
(ci, cj)를 중심으로 하는 2D 가우시안 `exp(−d²/2σ²)`를 셀 격자 위에 만듭니다(최댓값 1).

@@SRC envs/patterns.py::_gaussian@@

#### `LoadPattern` — 공통 뼈대 (템플릿 메서드 패턴)

| 속성 | 의미 |
|---|---|
| `base` | 모든 셀의 기본 작업량 (1.0) |
| `noise` | 셀별 곱셈 잡음 표준편차. 기본 0(결정적)이고, 잡음 배율은 [0.5, 1.5]로 자름 |
| `rng` | 환경이 넘겨주는 `np.random.Generator`. **패턴의 모든 난수는 이것만 씀** → seed 재현성 |
| `t` | 패턴 내부 시간 |

- `reset(rng)`: rng 저장 → `t = 0` → 하위 클래스 `_reset()` → `_current()` 반환
- `step()`: `t += 1` → `_advance()` → `_current()`
- `_current()`: `w = base + _field()`(+ 잡음) → 1차원 (C,)로 펼침
- 하위 클래스는 `_reset`(초기 상태), `_advance`(1스텝 진행), `_field`(추가 부하 필드)만 구현합니다.

@@SRC envs/patterns.py::LoadPattern@@

#### `StaticHotspot`
`_reset`에서 중심 `n_spots`개를 균등 분포로 뽑고, 가우시안 합 × `amplitude`를 `_cache`에 저장합니다. `_advance`는 아무것도 하지 않아서 에피소드 내내 같은 w가 나옵니다.

@@SRC envs/patterns.py::StaticHotspot@@

#### `MovingHotspot`
- `pos`: (n_spots, 2) 중심 위치, `vel`: 방향 각 θ ~ U(0, 2π), 크기 `speed`의 속도
- `_advance`: `pos += vel`. 축별로 [0, 격자 끝]을 넘으면 거울 반사(`−pos` 또는 `2·hi − pos`)하고 그 축의 속도 부호를 뒤집습니다.
- 가우시안이 경계에서 잘리므로 총 작업량은 약간 변합니다.

@@SRC envs/patterns.py::MovingHotspot@@

#### `RandomBurst`
- `bursts`: 버스트 dict 리스트 `{center, amp, decay}`
- `_maybe_spawn`: 동시 개수가 `max_bursts` 미만이고 확률 `p_burst`에 걸리면 생성합니다.
  - 수명 `life`: 확률 `p_short`로 `short_life`(3), 아니면 `long_life`(40)
  - `decay = exp(−1/life)`, 초기 진폭 = `amplitude × U(0.5, 1.5)`
- `_advance`: 모든 진폭에 decay를 곱하고, 0.05 이하는 제거한 뒤 생성을 시도합니다.
- 설계 의도: 짧은 버스트(곧 사라짐)와 긴 버스트를 섞어서, "지금 재분배할 가치가 있는가"라는 판단이 의미 있게 만듭니다.

@@SRC envs/patterns.py::RandomBurst@@

@@SRC envs/patterns.py::make_pattern@@

---

### C3. 환경 — `envs/lb_env.py`

#### 상수와 설정
- `DEFAULT_ACTIONS`: 행동 index → (α, k)
- `ALL_FEATURES`: 관측 특징 이름 목록. `EnvConfig.features`로 일부만 골라 ablation합니다.
- `EnvConfig`: 모든 환경 파라미터를 담는 dataclass입니다. 의미는 A3 표 참고.

@@SRC envs/lb_env.py::DEFAULT_ACTIONS@@

@@SRC envs/lb_env.py::EnvConfig@@

#### `MeshLBEnv.__init__`
1. `overrides`(키워드 인자)로 설정을 덮어씁니다. 모르는 키, 특징, 보상·집계 모드가 들어오면 바로 `ValueError`를 냅니다.
2. `Mesh2D`와 패턴 객체를 만듭니다.
3. `ref_load = base·C/P`: 균등 상태의 PE당 기본 부하로, 보상 스케일입니다.
4. `_home_dist` (C, P): 각 셀의 원래 PE와 모든 PE 사이의 hop 거리입니다. 지역성 지표에 씁니다.
5. 행동 공간 `Discrete(len(actions))`, 관측 공간 `Box(obs_dim)`을 만듭니다. `last_action`은 행동 수만큼의 차원을 차지합니다.

@@SRC envs/lb_env.py::MeshLBEnv.__init__@@

#### `MeshLBEnv.reset(seed)`
- `super().reset(seed=seed)`: Gymnasium이 `self.np_random`을 seed로 초기화합니다. 이것을 패턴에 넘기므로 **같은 seed → 같은 w 시퀀스**가 됩니다.
- `M`을 초기 소유로 되돌립니다(`warm_start`면 미리 200회 확산).
- 관측용 기억 변수를 초기화합니다.
  - `_L_after`: 직전 재분배 후 부하. `change_rate` 계산용
  - `_prev_imbalance`: 직전 재분배 후 불균형. `d_imbalance` 계산용
  - `_since_last`: 마지막 재분배 후 경과 스텝. 처음에는 cap 값이라 "오래전"으로 취급
  - `_last_action`: 직전 행동. 처음에는 0

@@SRC envs/lb_env.py::MeshLBEnv.reset@@

#### `MeshLBEnv.step(action)` — 핵심
| 변수 | 의미 |
|---|---|
| `alpha, k` | 선택한 행동의 확산 세기와 반복 횟수 |
| `per_iter` | iteration별 마이그레이션 시간 기준. `"max"`면 PE 최대 송신량, `"mean"`이면 총 이동량 / P |
| `mig_time` | `c_mig · Σ per_iter` |
| `L` | **확산 후** PE 부하 (w_t 기준) |
| `compute_time` | `max L`. 이번 스텝은 가장 느린 PE가 끝나야 끝남 |
| `overhead` | `c_iter·k + c_fixed·[k>0]` |
| `displacement` | 작업 한 단위가 원래 PE에서 평균 몇 hop 떨어져 계산되는가 `Σ w·M·dist / Σw` |
| `ideal_time` | `mean L = Σw / P`. 완벽 균등 + 비용 0일 때의 스텝 시간(하한) |
| `excess` | `reward_mode`에 따라 `step_time` 또는 `step_time − ideal_time` |

동작 순서:
1. 행동 검증
2. (k > 0이면) 확산하고 비용·이동량을 기록, `_since_last = 0`
3. 확산 후 부하로 스텝 시간과 보상 계산
4. `info`에 비용 분해 기록(분석용)
5. 다음 관측용 기억 변수 갱신 → `t += 1` → 패턴 진행 → `_obs()`

`_prev_imbalance`에는 **재분배 후** 불균형을 저장합니다. 그래서 다음 관측의 `d_imbalance`는 패턴이 만든 변화만 나타냅니다.

@@SRC envs/lb_env.py::MeshLBEnv.step@@

#### 관측 계산 `_stats`, `_obs`, `current_imbalance`
- `_stats(L)`: imbalance, cv, max_grad(방향 간선 중 가장 큰 `L_p − L_q`를 평균으로 나눔), mean
- `_obs()`: 현재 `L = w @ M`(행동 전)으로 특징 사전을 만들고, `cfg.features` 순서대로 이어 붙여 float32 벡터를 만듭니다.
- `current_imbalance()`: 휴리스틱이 쓰는 값입니다. 관측의 `imbalance`와 같습니다.

@@SRC envs/lb_env.py::MeshLBEnv._stats@@

@@SRC envs/lb_env.py::MeshLBEnv._obs@@

@@SRC envs/lb_env.py::make_env@@

---

### C4. 휴리스틱과 평가 루프 — `baselines/heuristics.py`

모든 정책은 `reset()`과 `act(obs, env) → 행동 index` 인터페이스를 가집니다. RL 평가용 `GreedyPolicy`도 같은 인터페이스라 평가 루프 하나로 모두 평가합니다.

| 정책 | 규칙 | 파라미터 |
|---|---|---|
| `NoRebalance` | 항상 0 | – |
| `Periodic` | 내부 카운터 `t`가 `period`의 배수일 때 `action`(t = 0에서도 발동) | period, action |
| `Threshold` | `env.current_imbalance() > threshold`면 `action` | threshold, action |
| `FixedAction` | 항상 `action` (점검용) | action |

@@SRC baselines/heuristics.py::Periodic@@

@@SRC baselines/heuristics.py::Threshold@@

#### `run_episode(env, policy, seed)`
에피소드 하나를 끝까지 실행합니다.
- `tot`: info의 비용 항목별 누적합
- `ret`: 보상 합
- `n_rebal`: k > 0이었던 스텝 수
- `actions`: 행동 기록

반환하는 지표는 총 시간, 이상적 시간, 효율(`ideal / total`), 비용 분해, 재분배 비율, 행동 히스토그램입니다.

@@SRC baselines/heuristics.py::run_episode@@

@@SRC baselines/heuristics.py::evaluate@@

---

### C5. 휴리스틱 튜닝 — `baselines/tune.py`

- `PERIODS`(18개), `THRESHOLDS`(20개): 탐색 그리드입니다. `QUICK_*`는 동작 확인용 거친 그리드입니다.
- `build_grid(n_actions, quick)`: `[("none", {}), ("periodic", {period, action}) …, ("threshold", {threshold, action}) …]` 목록을 만듭니다. 행동은 1..n−1(재분배하는 행동만)입니다.
- `_job(args)`: 워커 함수입니다. Windows의 multiprocessing(spawn)에서 pickle되도록 모듈 최상위에 둡니다. 한 설정을 여러 seed에서 실행해 에피소드별 지표 목록을 반환합니다.
- `summarize(eps)`: 지표별로 (평균, 95% CI 반폭)을 계산합니다.

@@SRC baselines/tune.py::build_grid@@

@@SRC baselines/tune.py::_job@@

#### `main()` — 3단계
1. **그리드 서치**: (패턴 × 설정) 작업을 `Pool.map`으로 TUNE seed에서 실행 → `grid.csv`
2. **선택**: 패턴·정책군별로 평균 총 시간이 최소인 설정을 고릅니다. 고른 값이 그리드 양 끝이거나 가장 강한 행동이면 `warnings`에 추가합니다.
3. **재평가**: 고른 설정을 EVAL seed에서 다시 실행합니다 → `eval_episodes.csv`(에피소드별, RL과 짝지은 비교용), `summary.csv/md`, `best.json`(커밋 해시·seed·그리드·경고 등 메타데이터 포함)

`--env-json`으로 환경을 바꾸면 그 설정 전용 베이스라인을 `--tag` 폴더에 만듭니다(ablation용).

@@SRC baselines/tune.py::main@@

@@SRC baselines/tune.py::write_csv@@

---

### C6. seed 규약과 통계 — `experiments/seeds.py`, `analysis/stats.py`

@@SRC experiments/seeds.py::train_env_seed@@

- `t_crit_95(df)`: 95% 양측 t 임계값입니다. df 1–30은 표, 40/60/120은 보간, 그보다 크면 1.96을 씁니다. scipy를 쓰지 않으려고 표로 둡니다.
- `mean_ci(x)`: `(평균, t·s/√n)`을 반환합니다. 표본이 1개면 반폭은 nan입니다.

@@SRC analysis/stats.py::mean_ci@@

---

### C7. DQN — `agents/dqn.py`

#### 네트워크
- `QNet`: obs → 128 → 128 → |A| (ReLU)
- `DuelingQNet`: 공통층 다음 가치 V(s)와 어드밴티지 A(s,a) 두 갈래로 나누고, `Q = V + A − mean_a A`로 합칩니다. 평균을 빼는 이유는 V와 A를 하나로 정하기(식별성) 위해서입니다.

@@SRC agents/dqn.py::DuelingQNet.forward@@

#### `ReplayBuffer`
numpy 고정 배열 5개(`s, a, r, s2, done`)와 원형 포인터 `ptr`로 구성됩니다. 가득 차면 오래된 것부터 덮어씁니다. `done`은 **terminated만** 저장하고, 시간 제한으로 끝난 경우는 0이라 bootstrap합니다. `sample(n)`은 중복을 허용하는 균등 추출입니다.

@@SRC agents/dqn.py::ReplayBuffer.put@@

@@SRC agents/dqn.py::ReplayBuffer.sample@@

#### `dqn_targets(q_target_next, r, done, gamma, q_online_next=None)`
TD 타깃 `y = r + γ(1 − done)·Q_target(s', a*)`를 계산합니다.
- 표준 DQN: `a* = argmax Q_target(s')`
- Double DQN: `a* = argmax Q_online(s')`. 행동을 고르는 네트워크와 평가하는 네트워크를 나눠 과대평가를 줄입니다.

@@SRC agents/dqn.py::dqn_targets@@

#### `DQNAgent`
| 속성 / 메서드 | 의미 |
|---|---|
| `q`, `q_target` | 온라인 / 타깃 네트워크 |
| `epsilon(step)` | `eps_frac·total_steps` 스텝 동안 `eps_start → eps_end` 선형 감소, 이후 고정 |
| `greedy(obs)` / `act(obs, eps)` | argmax / ε-greedy (탐색 난수는 에이전트 rng) |
| `update()` | 미니배치 1회: `Q(s,a)` vs 타깃의 Huber loss → 역전파 → grad clip → Adam |
| `sync_target()` | 타깃 hard copy |
| `save` / `load` | state_dict + 설정 + 차원 저장, 불러올 때 같은 구조로 재생성 |

@@SRC agents/dqn.py::DQNAgent.update@@

#### `train(env, cfg, run_seed, env_seed_fn, on_episode, on_eval, eval_interval)`
스텝 단위 루프입니다.
1. ε-greedy로 행동 → `env.step` → 버퍼에 `(s, a, r·reward_scale, s', terminated)` 저장
2. `step ≥ learning_starts`이고 `train_freq`마다 `update()`를 `gradient_steps`회
3. `target_update`마다 타깃 동기화
4. 에피소드가 끝나면 학습 로그 콜백 호출 → 다음 에피소드 seed로 reset
5. `eval_interval`마다 평가 콜백(VALID 학습 곡선)

학습 환경 seed는 `env_seed_fn(episode)`로 받습니다. 평가 seed와 겹치지 않게 하기 위해서입니다.

@@SRC agents/dqn.py::train@@

---

### C8. PPO — `agents/ppo.py`

#### `mlp`, `ActorCritic`
- `mlp`: Linear-tanh-Linear-tanh-Linear 구조이고, 직교 초기화를 씁니다. 은닉층 gain은 √2, 출력층 gain은 인자로 받습니다.
- `ActorCritic`: 정책 `pi_net`(출력 gain 0.01이라 초기 정책이 거의 균등)과 가치 `v_net`(gain 1)을 **분리**합니다. `dist(x)`는 logits로 만든 `Categorical`을 반환합니다.

@@SRC agents/ppo.py::mlp@@

#### `compute_gae(rewards, values, next_values, dones, gamma, lam)`
뒤에서부터 계산합니다.
- `δ_t = r_t + γ·V(s_{t+1})·(1 − done_t) − V(s_t)`
- `Â_t = δ_t + γλ(1 − done_t)·Â_{t+1}`
- 반환 `returns = Â + V`(λ-return)는 가치 함수의 타깃입니다.

`done_t = 1`이면 에피소드 경계라 다음 에피소드 값이 섞이지 않습니다. 시간 제한으로 잘린 경우의 bootstrap은 호출 전에 보상에 `γV(s_last)`로 미리 더해 둡니다.

@@SRC agents/ppo.py::compute_gae@@

#### `PPOAgent`
- `step(obs)`: 정책에서 행동을 샘플링하고 `(a, log π(a|s), V(s))`를 반환합니다. 이 log π가 ratio의 분모(π_old)가 됩니다.
- `update(batch)`: `n_epochs` × 미니배치마다 다음을 계산합니다.
  - `ratio = exp(log π − log π_old)`
  - 미니배치 단위로 정규화한 어드밴티지 `Â`
  - `L_pi = −mean(min(ratio·Â, clip(ratio, 1±ε)·Â))`
  - `L_v = MSE(V, returns)`
  - `loss = L_pi + vf_coef·L_v − ent_coef·H`
  - 진단 통계: `approx_kl = mean((ratio − 1) − log ratio)`, `clip_frac`

@@SRC agents/ppo.py::PPOAgent.update@@

#### `train(...)` — 롤아웃 → GAE → 업데이트
| 버퍼 키 | 의미 |
|---|---|
| `obs, actions, logp, values` | 롤아웃 중 기록 (π_old 기준) |
| `rewards` | `r·reward_scale`. 잘린 스텝에는 `+γV(s_last)` |
| `dones` | 에피소드 마지막 스텝 = 1 |
| `next_values` | 이어지는 스텝이면 다음 칸의 `values`, 롤아웃 마지막이면 현재 obs의 V. 끝난 스텝이면 0 |

반복 단위:
1. (lr 감소)
2. `n_steps` 스텝 수집. 에피소드가 끝나면 로그 콜백과 reset
3. `next_values` 채우기
4. `compute_gae`
5. `update`

`total_steps // n_steps`번 반복하므로, 실제 학습 스텝은 n_steps의 배수입니다(20만 → 198,656).

@@SRC agents/ppo.py::train@@

---

### C9. 학습 실행기 — `experiments/train.py`

- `METRIC_NEUTRAL_KEYS = {"reward_mode"}`: 바꿔도 평가 지표에 영향이 없는 환경 설정입니다. 이 설정만 바꾼 실험은 기본 베이스라인과 그대로 비교합니다.
- `evaluate_policy(env, policy, seeds)`: `run_episode`를 seed마다 호출하고, 행동 히스토그램을 문자열로 바꿔 CSV에 저장할 수 있게 합니다.
- `run_one(job)`: run seed 하나를 끝까지 처리하는 워커입니다(B3-(3) 참고). `torch.set_num_threads(1)`로 병렬 run 사이의 CPU 경합을 막습니다.
- `load_baseline(path, pattern)`: 휴리스틱 `eval_episodes.csv`를 `{정책: {seed: 총 시간}}` 형태로 읽습니다.
- `main()`: 병렬 실행 → run별 요약 → (지표가 같은 설정이면) 같은 EVAL 에피소드에서 짝지은 총 시간 차이(RL − 휴리스틱)를 run별로, 그리고 run 평균 ± CI로 출력합니다.

@@SRC experiments/train.py::run_one@@

---

### C10. 분석 스크립트 — `analysis/`

- `summarize_runs.py`: `results/runs/<tag>/<algo>_<pattern>/seed*`를 훑어서 실험마다 한 행(run 수, 효율 평균 ± CI, 최고/최저 run, 임계값 대비 짝지은 차이 %, 기본값과 다른 설정)을 만듭니다.
- `plot_learning.py`: seed별 `valid_log.csv`의 공통 step만 맞춰서 평균 ± 95% CI 띠를 그립니다. 휴리스틱 기준선은 `best.json`의 파라미터를 **같은 VALID 에피소드에서 다시 평가**해서 그립니다(EVAL과 섞지 않음). 색은 `style.py`의 정책별 고정 색이고, 같은 알고리즘의 변형(예: PPO γ 0.9 / 0.99)은 같은 색에 선 모양을 달리합니다. 오른쪽에 직접 라벨을 겹치지 않게 펼쳐 붙입니다.

- `behavior.py`: 학습된 모델을 불러와 EVAL 에피소드를 다시 실행하며 스텝별로 기록합니다.
  - 기록 항목: 행동 전 불균형·특징, 행동, 비용, 버스트 구성
  - `fit_threshold_rule(imbalance, rebalance)`: 재분배 여부를 가장 잘 맞히는 `imbalance > θ`를 찾습니다. 정렬 + 누적합으로 모든 후보 θ의 일치율을 O(n log n)에 계산합니다.
    - 일치율이 1에 가까우면 그 정책은 단일 임계값 규칙입니다.
  - `burst_composition(env)`: 활성 버스트를 decay 값으로 짧은/긴 수명으로 나눠 진폭 합을 구합니다.
  - burst에서는 두 가지 비교를 합니다.
    - 원시 비교(혼동 주의 표시)
    - **불균형 구간별 층화 비교**: 짧은 버스트 위주 상태는 불균형 자체가 커서, 원시 비교는 혼동 변수의 영향을 받습니다. 구간을 나눠 같은 불균형끼리 비교하고, 버스트 종류를 보지 않는 주기 휴리스틱을 대조군으로 함께 표시합니다.
  - 그래프 2장(불균형별 재분배 확률, 타임라인)과 summary.md를 만듭니다. 색은 `style.py`의 정책별 고정 색입니다(DQN 파랑, PPO 주황, 임계값 청록, 주기 노랑).

- `check_tuning_transfer.py`: 평가 seed에서 그리드 전체를 돌려 사후 최적 설정을 구하고, `baselines.tune`이 튜닝 seed로 고른 설정의 평가 seed 순위와 효율 차이를 표로 만듭니다. 휴리스틱 기준점이 약하게 평가되지 않았는지 확인하는 용도입니다. 사후 최적은 평가 seed를 보고 고른 값이라 실제 비교에는 쓰지 않습니다.
- `ablation_table.py`: 마이그레이션 비용 스케일, 특징 제거, 할인율, 세기 선택 비용 구조 ablation을 각 설정에 맞게 다시 튜닝한 휴리스틱과 비교하는 표를 만듭니다.
- `main_table.py`: 패턴별로 보고에 쓸 RL 실험 디렉터리를 `RL_RUNS`에 고정하고, 휴리스틱(에피소드 단위 CI)과 RL(run 단위 CI)의 효율과 임계값 대비 짝지은 차이를 한 표로 만듭니다.

@@SRC analysis/behavior.py::fit_threshold_rule@@

@@SRC analysis/behavior.py::trace_episode@@

@@SRC analysis/summarize_runs.py::load_group@@

@@SRC analysis/plot_learning.py::load_curves@@

---

### C11. 테스트 — `tests/` (`python -m pytest`)

| 파일 | 검증 내용 |
|---|---|
| `test_mesh.py` | 간선 수·대칭, 초기 소유 블록, **총부하·셀 단위 보존·비음수**(α 4종 × s 2종), 느린 참조 구현과 일치, 순 흐름 = 선형 확산, **균등 수렴**, 평형이면 흐름 0, **이동량 손계산**(1×2), 다중 hop 계상 |
| `test_patterns.py` | 모양·하한, **seed 재현성**(같은 seed 동일 / 다른 seed 상이), 정적 불변, 이동 경계·피크 이동, 버스트 지수 감쇠, 수명 차이 |
| `test_env.py` | Gymnasium `check_env`, **같은 seed → 같은 에피소드**, truncation 시점, 환경을 통한 보존, 스텝 시간 분해, 안 함 = 비용 0, 마이그레이션 시간 = 최대 송신량, 재분배 효과, 특징 마스킹, excess 보상 = time 보상 + ideal |
| `test_tune.py` | seed 집합 서로 겹치지 않음, t 임계값, 신뢰구간, 그리드 구성, 주기 정책 발동 시점, 병렬 job = 직접 실행 |
| `test_dqn.py` | 표준/Double 타깃 손계산, terminated 마스크, 버퍼 순환·전이 쌍, ε 스케줄, Dueling 평균, 저장/불러오기, 학습 재현성, 평가 루프 호환 |
| `test_behavior.py` | 임계값 규칙 적합 (완전 규칙, 완전 탐색과 일치, 전부/전무), 버스트 구성 분리, 스텝 기록 = `run_episode` 결과 |
| `test_style.py` | 정책별 고정 색, 색끼리 겹치지 않음, 같은 색 변형은 다른 선 모양, 색 직접 지정 |
| `test_ppo.py` | GAE 손계산, λ = 1이면 할인 누적합, 에피소드 경계 차단, old log-prob 일치, 초기 정책 ≈ 균등, 저장/불러오기, 학습 재현성·에피소드 수, 평가 루프 호환 |
