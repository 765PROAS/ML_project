# 진행 상황 (progress.md)

> 구현 상태, 설계 결정과 그 이유, 보정 결과, 남은 과제를 기록합니다. 작업할 때마다 갱신합니다.
> 마감: 2026-12-09(수) · 본 실험 마감: 12/5 · 중간 점검: 11/29
> 문제 명세, 코드 구조, 함수별 해설(원문 포함)은 맨 아래 **[부록: 명세 · 코드 구조 · 코드 해설](#부록-명세--코드-구조--코드-해설)**에 있습니다. 코드를 바꾼 뒤 `python tools/build_code_doc.py`를 실행하면 다시 생성됩니다.

## 단계별 상태

| 단계 | 기간 | 상태 |
|---|---|---|
| 1. 환경 + 베이스라인 | 11/17 – 11/22 | ✅ 완료 (11/17): 환경·테스트·휴리스틱·그리드 서치 튜닝. 남은 것: DQN 조기 신호 확인 |
| 2. DQN / PPO 구현 | 11/23 – 11/29 | ✅ 완료 (12/1): DQN 안정화, PPO moving 학습 확인 (임계값과 동률) |
| 중간 점검 | 11/29 | ⬜ |
| 3. 본 실험 + ablation | 11/30 – 12/5 | ✅ 완료 (12/2). 결과 동결 |
| 4. 보고서 (PPT, README, 모델 업로드) | 12/6 – 12/8 | 🟡 모델 업로드·README 결과 갱신 완료 (12/2). PPT 남음 |

## 구현 체크리스트

### 환경 (`envs/`)
- [x] `mesh.py`: 2D 메시 위상, 초기 소유 행렬, 소유 행렬 기반 확산 (`diffusion_step`, `diffuse`)
- [x] `patterns.py`: 정적 핫스팟 / 이동 핫스팟(벽 반사) / 랜덤 버스트(짧은·긴 수명 혼합)
- [x] `lb_env.py`: Gymnasium 환경 `MeshLBEnv`, 비용 모델, 관측 특징 선택(ablation용)
- [x] 성능: 슬라이싱 기반 확산 (iteration당 약 0.075ms @8×8, 약 0.74ms @16×16. 8×8 에피소드 1회 약 10–300ms)
- [ ] (선택) `gym.register`로 ID 등록

### 테스트 (`tests/`, 66개 전부 통과)
- [x] 총부하 보존, **셀 단위 보존**(M 행 합 = 1), 비음수 (α = 0.05 ~ 0.25, cells_per_pe = 1, 2)
- [x] 느린 참조 구현(간선별 루프)과 결과 일치
- [x] 순 흐름 = 선형 확산 `L − α·Lap·L`
- [x] 정적 부하에서 균등 분포로 수렴 (8×8, 800회, rtol 1e-5)
- [x] 이동 비용: 손으로 계산한 1×2 케이스, 다중 hop 계상(변위 ≤ 총 이동량)
- [x] 패턴: 기본 부하 이상, 정적은 불변, 이동은 경계 안, 버스트 지수 감쇠
- [x] 같은 seed → 같은 에피소드 / 다른 seed → 다른 에피소드 (패턴·환경 모두)
- [x] Gymnasium `check_env` 통과, 스텝 시간 분해 검증, truncation 시점
- [x] DQN: 표준/Double TD 타깃 손계산, terminated 마스크, 버퍼 순환·전이 쌍, epsilon 스케줄, Dueling 평균 0, 저장/불러오기, 같은 seed 학습 재현성 (`test_dqn.py`)
- [x] PPO: GAE 손계산, λ=1이면 할인 누적합, 에피소드 경계에서 끊김, old log-prob 일치, 초기 정책 ≈ 균등, 저장/불러오기, 재현성 (`test_ppo.py`)
- [x] `reward_mode="excess"`: 같은 행동열이면 상태·지표 동일, 보상만 ideal_time만큼 다름
- [x] seed 집합 분리, t 임계값/신뢰구간, 주기 정책 발동 시점, 병렬 job = 직접 실행 (`test_tune.py`)

### 베이스라인 (`baselines/`)
- [x] `NoRebalance`, `Periodic(period, action)`, `Threshold(threshold, action)`, `FixedAction`
- [x] `run_episode` / `evaluate`: 총 시간, 효율, 비용 분해, 재분배 비율
- [x] **그리드 서치 튜닝 스크립트** (`baselines/tune.py`): TUNE_SEEDS(20개)로 선택 → EVAL_SEEDS(30개)로 재평가, 멀티프로세스 병렬
  - 그리드: 주기 T 18개 × 행동 3개, 임계값 20개 × 행동 3개, 안 함 1개 → 패턴당 115개 설정 (grid.csv로 확인)
  - 선택 값이 그리드 경계거나 가장 강한 행동이면 경고
  - `--env-json`, `--tag`로 ablation 설정 튜닝 가능 (예: c_mig 스케일별 베이스라인 재튜닝)
- [x] 튜닝된 베이스라인 수치표 → `results/baselines/default/summary.md` (아래 표)
- [x] seed 규약 `experiments/seeds.py` (TUNE / EVAL / RL 학습 / RL run seed 분리), 95% CI `analysis/stats.py` (scipy 없이 t 표)
- [ ] 파라미터 민감도 그래프 (grid.csv → 효율 vs T / 임계값) — 보고서 "하이퍼파라미터 비교"용

### 알고리즘 (`agents/`)
- [x] DQN (`agents/dqn.py`, 강의 예제 `slide6/ex016` 구조 기반)
  - 예제 대비 변경: 스텝 단위 업데이트, 1000 스텝마다 타깃 hard copy, truncation bootstrap, Huber loss, grad clip 10, 보상 ×0.1, numpy 버퍼
  - 옵션: `double`(기본 True), `dueling` → DQN / Double / Dueling 비교 실험 가능
  - 기본 하이퍼파라미터: lr 5e-4, γ 0.99, batch 64, buffer 100k, learning_starts 5k, ε 1.0→0.05 (총 스텝의 30%), MLP 128-128
- [x] 학습 실행기 `experiments/train.py`: run seed 병렬, VALID 평가(학습 곡선), 최종 모델을 EVAL에서 평가, 휴리스틱과 짝지은 비교 출력
- [x] 행동 분석 `analysis/behavior.py`: 스텝별 기록, 임계값 규칙 적합(일치율), 불균형별 재분배 확률, 에피소드 타임라인, (burst) 짧은/긴 버스트별 재분배 확률. 테스트 5개 (`test_behavior.py`)
- [x] 학습 곡선 그래프 `analysis/plot_learning.py` (run 평균 ± 95% CI, 휴리스틱 기준선은 같은 VALID 에피소드에서 재평가)
- [x] PPO (`agents/ppo.py`, 강의 예제 `slide9/ex022` 구조 기반)
  - 예제 대비 보완: n_steps 2048 롤아웃, 미니배치(256) × 10 epoch, 어드밴티지 정규화, 엔트로피 보너스 0.01, grad clip 0.5, truncation bootstrap(r += γV(s_last)), 정책·가치 네트워크 분리, 직교 초기화, lr 선형 감소
  - 평가는 argmax 행동(결정적). DQN greedy와 같은 조건
  - 스모크(2만 스텝): greedy 효율 0.49 → 0.63으로 학습은 되지만, 엔트로피 1.375(균등 1.386), KL 약 0.001, clip 비율 약 0 → **정책이 매우 천천히 움직임**. 본 학습에서 부족하면 lr↑ / ent_coef↓
- [x] **조기 신호 확인** (11/17, `dqn_v1`): 아래 "DQN 조기 신호" 참고. 휴리스틱 수준까지는 학습되나 불안정
- [x] DQN 안정화 (12/1, `stab_*`): 초과 시간 보상 + γ=0.9 채택. run 간 CI ±0.048 → ±0.004 (아래 표)

### 실험 / 분석
- [x] 결과 집계 `analysis/summarize_runs.py` (run 평균 ± CI, 임계값 대비 짝지은 차이, 최고/최저 run)
- [ ] 병렬 실행 스크립트 (패턴 × 알고리즘 × seed)
- [ ] 학습 곡선·신뢰구간 그래프 스크립트
- [ ] Ablation: c_mig 스케일, 관측 특징 제거

## 설계 결정 기록

| 날짜 | 결정 | 이유 |
|---|---|---|
| 11/17 | **소유 행렬 M (셀 × PE)** 로 부하 표현 | 이동 핫스팟에서 "이미 옮긴 작업"의 변화가 올바른 PE에 반영되도록. 단순 `L += Δ` 모델은 음수 부하가 생김 |
| 11/17 | 확산 = Jacobi 동시 갱신, 흐름 `α·max(L_p − L_q, 0)`, 보내는 PE의 셀 구성 비율 그대로 이동 | `M_new = M·K`(K는 행 확률 행렬) → 셀 단위 보존·비음수가 구조적으로 보장 |
| 11/17 | α ∈ [0, 0.25] 강제, 실사용 α ≤ 0.2 | α ≤ 0.25 이면 K ≥ 0. α = 0.25 에서는 체커보드 모드(라플라시안 고유값 8)가 감쇠하지 않음 |
| 11/17 | 스텝 순서: 관측(w_t) → 행동 → 확산 → 스텝 시간 계산 → 패턴 진행 | 재분배 효과가 같은 스텝의 계산 시간에 바로 반영 (실제 시스템에서 계산 전에 밸런싱하는 것과 같음) |
| 11/17 | 마이그레이션 시간 = `c_mig × Σ_iter max_p(송신량)` (기본 `mig_aggregate="max"`) | 링크가 병렬로 전송하므로 wall time은 총 이동량이 아니라 가장 바쁜 PE가 결정. `"mean"` 옵션은 ablation용 |
| 11/17 | 보상 = `−step_time / ref_load` (ref_load = 상수) | 상수 스케일이라 보상 합의 최대화 = 총 실행 시간 최소화. 스텝별 평균 부하로 나누면 목적 함수가 달라지므로 쓰지 않음 |
| 11/17 | 에피소드는 200 스텝 고정, `truncated=True`로 종료 (`terminated`는 항상 False) | 시간 제한형 태스크. PPO/DQN에서 마지막 스텝은 bootstrap 해야 함 (주의) |
| 11/17 | `d_imbalance` = (현재 행동 전 불균형) − (직전 스텝 재분배 후 불균형) | 직전 행동의 효과를 빼고 **패턴에 의한 변화**만 보이게 |
| 11/17 | **기본 메시 8×8** (16×16은 설정으로 가능) | 아래 보정 결과 참고: 16×16은 약 7배 느리고, 이동 핫스팟에서 확산이 따라가지 못해 "거의 매 스텝 재분배"가 최적이 되어 트레이드오프가 약함 |
| 11/17 | 행동 = `{안 함, (0.1, k=2), (0.2, k=4), (0.2, k=16)}` | α만 바꾸면(0.05~0.2) 세기 범위가 4배뿐이라, k를 바꿔 약/중/강 범위를 넓힘 |
| 11/17 | 비용 상수 c_mig = 1.0, c_iter = 0.05, c_fixed = 0.5 | 아래 보정에서 "안 함"과 "항상 함" 둘 다 최적이 아니고 패턴별 최적 전략이 달라짐 |
| 11/17 | seed 분리: TUNE 0–19 / EVAL 10000–10029 / RL 학습 100000+ / RL run 0–4 | 튜닝에 쓴 에피소드로 평가하면 베이스라인이 과대평가됨. RL과 휴리스틱을 같은 EVAL 에피소드로 비교 |
| 12/4 | 그래프 색 = 개체(정책)별 고정, 변형은 선 모양 | 같은 대상이 그래프마다 다른 색이면 혼동. 이전 노랑/주황 조합은 검증 실패(정상 시각 ΔE 13.7) |
| 12/2 | c_mig ablation의 RL 학습은 ×4, ×8 (×16은 휴리스틱만) | ×16에서는 최적 휴리스틱이 거의 재분배하지 않아(효율 ≈ 안 함 0.35) 비교 정보가 적음. ×8 burst는 주기(0.425)가 임계값(0.418)을 앞서는 유일한 설정이라 RL이 이길 여지가 있는 영역 |
| 12/2 | 특징 제거 ablation 2종: 시간 변화 특징(d_imbalance, change_rate) 제거, 불균형만 | 짧은/긴 버스트 구분 질문을 직접 검증 + "불균형만으로 충분한가" |
| 12/1 | 본 실험 DQN = 초과 보상 + γ 0.9 | 안정화 실험에서 평균 최고 + run 간 편차 최소 (위 표) |
| 12/1 | 환경 옵션 `reward_mode`: "time"(기본) / "excess" = −(step_time − ideal_time)/ref | ideal_time은 행동과 무관 → 최적 정책 불변, Q 크기·분산 축소 (DQN 진단 결과). 지표 불변이라 기본 베이스라인과 그대로 비교 (`METRIC_NEUTRAL_KEYS`) |
| 11/17 | RL 보고 모델 = 학습 마지막 모델 (체크포인트 선택 없음), 학습 곡선은 VALID_SEEDS(20000–20009) | EVAL로 체크포인트를 고르면 평가 seed 누출 |
| 11/17 | 휴리스틱 선택 기준 = TUNE_SEEDS 평균 총 시간 최소 | 보상 합 최대화와 같은 목적 |
| 11/17 | 임계값 그리드 하한을 0.002까지 확장 | 첫 실행에서 정적 패턴 최적값이 하한 0.01 경계에 걸림 → 확장 후 0.01이 내부 최적 |
| 11/17 | 패턴 기본값: 정적·이동 A=4, σ=1.2 (이동 속도 0.15셀/스텝), 버스트 A=6, σ=1.0, p=0.15, 짧은 수명 3 (60%) / 긴 수명 40 | 처음 값(A=8, σ=1.5, 속도 0.4)은 불균형이 너무 커서 확산이 따라가지 못함 |

## 튜닝된 베이스라인 (1단계 완료 기준, 11/17)

`python -m baselines.tune` → `results/baselines/default/`. EVAL_SEEDS 30개 에피소드, 평균 ± 95% CI.

| 패턴 | 정책 | 선택된 파라미터 | 총 시간 ↓ | 효율 ↑ | 재분배 비율 |
|---|---|---|---|---|---|
| static | 안 함 | – | 1161.6 ± 93.4 | 0.355 ± 0.023 | 0 |
| static | 주기 | T=10, a=3 | 451.3 ± 8.7 | 0.884 ± 0.009 | 0.100 |
| static | **임계값** | th=0.01, a=3 | **420.8 ± 8.1** | **0.948 ± 0.004** | 0.041 |
| moving | 안 함 | – | 1117.9 ± 36.8 | 0.355 ± 0.009 | 0 |
| moving | 주기 | T=3, a=3 | 589.5 ± 4.4 | 0.669 ± 0.004 | 0.335 |
| moving | **임계값** | th=0.25, a=3 | **579.2 ± 4.0** | **0.681 ± 0.004** | 0.294 |
| burst | 안 함 | – | 1265.2 ± 71.7 | 0.347 ± 0.009 | 0 |
| burst | 주기 | T=4, a=3 | 695.4 ± 33.0 | 0.627 ± 0.008 | 0.250 |
| burst | **임계값** | th=0.25, a=3 | **633.0 ± 29.3** | **0.689 ± 0.007** | 0.202 |

이상적 하한 총 시간: static 398.9, moving 394.6, burst 436.7

관찰
- 세 패턴 모두 임계값 정책이 가장 좋음. 정적 패턴은 이미 하한의 95% 수준이라 RL이 개선할 여지가 거의 없음 → **RL의 주 전장은 moving / burst** (효율 0.68~0.69, 하한까지 격차 큼).
- CI 폭이 패턴마다 다름: burst는 에피소드 간 총 시간 편차가 큼(±29). 정책 비교는 같은 EVAL_SEEDS를 쓰는 **짝지은 차이**로 하는 게 검정력이 높음.
- ⚠️ 모든 조합에서 가장 강한 행동(α=0.2, k=16)이 선택됨. 탐색(scratchpad, quick 그리드)에서 k=32, 64를 추가하면:
  - moving: 0.680 → 0.685
  - burst: 0.692 → 0.697
  - static: 0.950 → 0.959
  - → 강한 쪽은 포화에 가깝다고 보고 **행동 집합은 유지**. 단 휴리스틱은 행동 하나만 고정해 쓰므로, 상황별로 약/강을 섞는 것이 RL이 이길 수 있는 지점 중 하나.

## Ablation (12/2 완료)

`python -m analysis.ablation_table` → `results/tables/ablation.md`. 실행 목록: 15묶음 × 5 seed = 75 run (+ 휴리스틱 재튜닝 4종).
- 특징 제거 2종
- static DQN γ 0.99 ✅
- c_mig ×4·×8 × moving·burst × DQN·PPO
- (추가) 세기 선택이 의미 있는 비용 구조: c_fixed 0 + c_iter 0.2 × moving·burst × DQN·PPO (`cost_cfix0_citer02`) ✅
- 실행 중 사고: `cmig4 ppo moving` 묶음이 시작 단계에서 멈춤 (Windows multiprocessing 교착 추정: 로그 비어 있음, 워커 5개 중 2개만 뜸, CPU 사용 0으로 1시간). 프로세스 종료 후 같은 설정으로 다시 실행해 정상 완료.

### 할인율: static DQN γ 0.9 → 0.99 (`results/runs/abl_static_g099/`, 12/2 완료)
| 설정 | 효율 (평균 ± 95% CI) | vs 임계값 총 시간 | 적합 θ (일치율) |
|---|---|---|---|
| 튜닝된 임계값 휴리스틱 | 0.948 ± 0.004 | 0 | 0.010 (1.000) |
| DQN, γ = 0.9 (본 실험) | 0.851 ± 0.009 | +11.5% ± 1.1% | 0.215 ± 0.015 (0.999) |
| **DQN, γ = 0.99** | **0.941 ± 0.006** | **+0.7% ± 0.7%** | **0.048 ± 0.037** (0.994) |
| PPO, γ = 0.99 (참고) | 0.931 ± 0.003 | +1.8% ± 0.3% | 0.052 ± 0.002 (0.999) |

행동 분석: `python -m analysis.behavior --pattern static --runs results/runs/main/dqn_static results/runs/abl_static_g099/dqn_static --labels "DQN γ0.9" "DQN γ0.99" --out results/behavior/static_gamma`

- **가설 검증됨.**
  - γ를 0.99로 올리자 재분배를 시작하는 불균형 기준(적합 θ)이 0.215 → 0.048로 내려가 최적(0.01)에 가까워짐.
  - 효율은 0.851 → 0.941. 휴리스틱과의 차이 +0.7% ± 0.7%로, CI가 0을 포함해 **통계적으로 구분되지 않음**. PPO보다도 높음.
  - 원인 해석: 정적 패턴은 작은 불균형도 한 번 고치면 남은 모든 스텝에서 이득. 그런데 γ = 0.9는 약 10스텝 뒤까지만 봐서 그 가치를 과소평가함.
- **알고리즘·패턴마다 맞는 γ가 다름** (하이퍼파라미터 비교 항목):
  - DQN, moving: γ 0.9가 0.99보다 좋음 (0.671 ± 0.004 vs 0.661 ± 0.018) → 긴 지평에서는 Q 추정이 불안정
  - DQN, static: γ 0.99가 압도적으로 좋음 (0.941 vs 0.851) → 이득이 오래 남는 문제라 긴 지평이 필요
  - → 본 실험의 DQN γ(0.9)는 moving 안정화 실험에서 정한 값을 모든 패턴에 썼음. 패턴별로 γ를 다시 고르지 않은 것이 본 실험 static DQN 결과(+11.5%)의 주원인. 보고서에 명시할 것.
- 정적 패턴 본 실험의 DQN 값(0.851)은 그대로 두고, 이 결과는 ablation으로 보고 (결과 동결 원칙, 설정 선택 과정의 투명성).

### 마이그레이션 비용 스케일: RL 결과
| 설정 | 임계값 휴리스틱 | DQN | PPO | DQN vs 임계값 | PPO vs 임계값 |
|---|---|---|---|---|---|
| moving ×1 | 0.681 | 0.671 | 0.681 | +1.5% ± 0.6% | +0.0% ± 0.1% |
| moving ×4 | 0.569 | 0.493 ± 0.033 | 0.568 ± 0.000 | +16.0% ± 7.9% | +0.1% ± 0.1% |
| moving ×8 | 0.467 | **0.355 ± 0.000** | 0.466 ± 0.003 | +32.2% | +0.1% ± 0.6% |
| burst ×1 | 0.689 | 0.668 | 0.683 | +3.1% ± 1.7% | +0.9% ± 0.4% |
| burst ×4 | 0.525 | 0.441 ± 0.017 | 0.482 ± 0.019 | +19.5% ± 4.7% | +9.4% ± 4.5% |
| burst ×8 | 0.418 (주기 0.425) | 0.349 ± 0.004 | **0.356 ± 0.015** | +20.0% ± 1.6% | +18.1% ± 5.0% |

재분배 비율 (run별):
- moving ×8 DQN: 0.000 / 0.000 / 0.000 / 0.000 / 0.000 (임계값 0.247)
- burst ×8 PPO: 0.000 / 0.031 / 0.000 / 0.067 / 0.000 (임계값 0.039)

관찰
- **마이그레이션 비용이 커질수록 RL이 크게 무너짐.** 일부(×8 moving DQN은 전부) run이 **재분배를 전혀 하지 않는 정책**으로 수렴 → 효율이 "안 함"(0.355 / 0.347)과 같음.
- 환경 버그는 아님: 같은 설정에서 휴리스틱은 정상적으로 재분배해서 이득을 봄 (×8 moving 임계값 0.467 vs 안 함 0.355).
- 해석(가설): 재분배 비용은 **즉시**, 이득은 이후 여러 스텝에 **분산**되어 들어옴.
  - 학습 초반의 무작위 재분배가 손해로만 경험되면 "안 함"이라는 국소 최적에 갇힘.
  - γ = 0.9인 DQN(근시안)에서 가장 심하고, γ = 0.99인 PPO는 moving에서는 버팀 (×4·×8 모두 동률).
  - burst에서는 PPO도 무너짐 (×4 +9.4%, ×8 +18.1%) → 버스트는 이득 지속 시간이 짧아 비용 대비 이득 신호가 더 약한 것으로 보임.
- 처리: **결과를 고치지 않고 그대로 보고** (설정별 RL 재조정은 불공정한 사후 조정). 보고서 개선사항에 γ↑, 탐색 강화, n-step 반환, reward shaping 기재.

### 관측 특징 제거 (burst, PPO)
| 관측 | 효율 | vs 임계값 |
|---|---|---|
| 전체 특징 (12차원) | 0.683 ± 0.003 | +0.9% ± 0.4% |
| 시간 변화 특징 제거 (d_imbalance, change_rate) | 0.678 ± 0.004 | +1.6% ± 0.7% |
| 불균형만 (1차원) | 0.678 ± 0.005 | +1.6% ± 0.8% |

- 시간 변화 특징을 빼도, **불균형 하나만 남겨도** 성능 차이가 0.005(약 0.7%p)로 작고 CI가 겹침 → 통계적으로 구분하기 어려움.
- → RL은 **짧은/긴 버스트 구분에 시간 변화 정보를 의미 있게 쓰지 않았음**. 행동 분석의 "확정 불가"와 일관: 판별 효과가 있었더라도 1%p 미만.
- 불균형 1차원만으로 휴리스틱의 1.6% 안쪽 → 이 문제에서 RL이 배우는 것은 본질적으로 "불균형 기준 재분배 규칙".

### 세기 선택이 의미 있는 비용 구조 (c_fixed 0, c_iter 0.2)
| 패턴 | 임계값 휴리스틱 (θ, a) | DQN | PPO | DQN vs 임계값 | PPO vs 임계값 |
|---|---|---|---|---|---|
| moving | 0.608 (0.3, **a=2**) | 0.592 ± 0.018 | 0.608 ± 0.003 | +2.8% ± 3.1% | +0.0% ± 0.5% |
| burst | 0.629 (0.4, a=3) | 0.615 ± 0.006 | 0.627 ± 0.006 | +2.2% ± 0.9% | +0.4% ± 0.9% |

평가 행동 분포 (a = 0/1/2/3):

| 정책 | moving | burst |
|---|---|---|
| DQN | 0.65 / 0.02 / 0.31 / 0.02 | 0.76 / 0.05 / 0.18 / 0.01 |
| PPO | 0.44 / 0.00 / 0.55 / 0.00 | 0.78 / 0.00 / 0.19 / 0.02 |

- 이 설정에서는 휴리스틱도 RL도 **중간 세기(a=2)를 주로 씀** → 기본 설정과 달리 "얼마나 세게"가 실제로 선택됨 (설계 보완 확인).
- 그러나 RL은 여전히 휴리스틱을 넘지 못함 (PPO 동률, DQN 약간 열세).
  - RL은 세기를 섞기보다 **"안 함 + 중간 세기 하나"** 위주 → 결국 단일 세기 임계값 규칙과 같은 형태.
  - burst에서는 휴리스틱이 a=3, RL은 주로 a=2를 써서 다른 세기를 골랐지만 성능은 같음 → 이 범위에서는 세기 선택의 이득 차이가 작음.

### 튜닝 일반화 점검 (12/2, `analysis/check_tuning_transfer.py` → `results/tables/tuning_transfer.md`)
- **질문:** 휴리스틱을 튜닝 seed로 골랐는데, 평가 seed에서는 최적이 아니라서 기준점이 약하게 평가된 것은 아닌가?
- **방법:** 평가 seed에서 그리드 전체(주기 54, 임계값 60)를 직접 돌려 사후 최적을 구하고, 튜닝으로 고른 설정의 순위와 효율 차이를 확인.
- **결과:** 18가지(설정 4종 × 패턴 × 주기·임계값) 중 **12가지에서 고른 설정 = 사후 최적**. 나머지는 2~3위, 최대 효율 차이 0.0041 (default burst 주기: T=4 선택, 사후 최적 T=3).
  - 임계값 휴리스틱은 default 세 패턴 모두 사후 최적과 정확히 같음.
- **결론:**
  - 튜닝이 처음 보는 에피소드로 일반화됨 → 휴리스틱 기준점은 충분히 강함.
  - RL이 사후 최적과 겨뤘어도 차이는 최대 0.4%p 더 벌어질 뿐이라, "RL < 휴리스틱" 결론은 튜닝 seed의 운 때문이 아님.
- **한계:** "튜닝된 휴리스틱"은 정해 둔 그리드 안의 최적. 그리드 밖의 값이나 혼합 규칙(주기 + 임계값)은 포함하지 않음.

### 휴리스틱 재튜닝 (`results/baselines/cmig{4,8,16}/`, `cost_cfix0_citer02/`)
| c_mig | moving 주기 / 임계값 효율 | burst 주기 / 임계값 효율 | 선택된 임계값 θ (moving / burst) |
|---|---|---|---|
| ×1 | 0.669 / **0.681** | 0.627 / **0.689** | 0.25 / 0.25 |
| ×4 | 0.556 / **0.569** | 0.509 / **0.525** | 0.3 / 0.3 |
| ×8 | 0.454 / **0.467** | **0.425** / 0.418 | 0.3 / 1.5 |
| ×16 | 0.354 / 0.352 | 0.359 / 0.346 | 3.0 / 3.0 (그리드 상한, 사실상 안 함) |

- 마이그레이션 비용이 커질수록 임계값을 높여 덜 재분배하는 쪽으로 최적이 이동.
- ×8 burst에서 처음으로 **주기가 임계값을 앞섬**.
  - 임계값이 1.5로 올라가 재분배가 4%로 줄면서, 중간 크기 불균형을 방치하는 손실이 커짐.
  - → 단일 임계값 규칙의 한계가 드러나는 설정.
- ×16: 어떤 휴리스틱도 "안 함"보다 거의 낫지 않음 → 재분배가 손해가 되는 경계. 그리드 경계 경고가 뜨지만, 의미상 "재분배 안 함"이 최적이라는 결과라 그리드를 넓힐 필요는 없음.
- 모든 설정에서 선택된 행동은 여전히 a=3 (×16 제외).
- 비용 구조(c_fixed 0, c_iter 0.2): moving 임계값 (θ 0.3, a=2) 0.608, 주기 (T 2, a=2) 0.586 / burst 임계값 (θ 0.4, a=3) 0.629, 주기 (T 2, a=2) 0.586

## 본 실험 종합 결과 (12/2)

`python -m analysis.main_table` → `results/tables/main_results.md`
학습 곡선: `results/figures/main_learning_{static,moving,burst}.png`
행동 분석: `results/behavior/{static,moving,burst}/`

| 정책 | static 효율 | moving 효율 | burst 효율 | static vs 임계값 | moving vs 임계값 | burst vs 임계값 |
|---|---|---|---|---|---|---|
| 안 함 | 0.355 ± 0.023 | 0.355 ± 0.009 | 0.347 ± 0.009 | +176.0% ± 21.1% | +93.0% ± 6.0% | +99.9% ± 7.4% |
| 주기 | 0.884 ± 0.009 | 0.669 ± 0.004 | 0.627 ± 0.008 | +7.2% ± 0.7% | +1.8% ± 0.2% | +9.9% ± 1.0% |
| **임계값** | **0.948 ± 0.004** | **0.681 ± 0.004** | **0.689 ± 0.007** | 0 | 0 | 0 |
| DQN | 0.851 ± 0.009 | 0.671 ± 0.004 | 0.668 ± 0.011 | +11.5% ± 1.1% | +1.5% ± 0.6% | +3.1% ± 1.7% |
| PPO | 0.931 ± 0.003 | 0.681 ± 0.001 | 0.683 ± 0.003 | +1.8% ± 0.3% | +0.0% ± 0.1% | +0.9% ± 0.4% |

**결론: 세 패턴 모두 RL이 튜닝된 임계값 휴리스틱을 이기지 못함.**
- PPO는 0~1.8% 차이로 근접하고, DQN은 1.5~11.5% 뒤처짐.
- PPO > DQN이 모든 패턴에서 성립.

행동 분석으로 본 원인
- **static**: 임계값 휴리스틱은 θ = 0.01로, 조금만 불균형해도 바로 재분배함.
  - 정적 패턴은 한 번 고친 불균형이 계속 이득으로 남아서 "작은 불균형도 바로 고치는" 것이 최적.
  - RL의 적합 θ: PPO 0.052, DQN 0.215 (일치율 0.999 → 둘 다 사실상 순수 임계값 규칙).
  - DQN은 θ가 훨씬 높아 잔여 불균형을 방치 → 11.5% 손실.
  - 가설: γ = 0.9(유효 지평 약 10스텝)가 "지금 고치면 남은 수백 스텝 내내 이득"을 과소평가. PPO는 γ = 0.99.
  - → **검증됨** (아래 "Ablation: 할인율"): DQN γ = 0.99는 효율 0.941, 적합 θ 0.048.
- **burst**: RL의 적합 θ가 휴리스틱(0.25)보다 높음 → 재분배를 덜 함.
  - PPO: θ 0.404 ± 0.031, 일치율 0.966, 재분배 비율 0.14 vs 휴리스틱 0.20
  - DQN: θ 0.645 ± 0.150, 일치율 0.932
- **짧은 버스트를 무시하는가: 확정할 수 없음.**
  - 원시 비교(불균형 > 0.25인 스텝): RL이 오히려 짧은 버스트 위주일 때 재분배를 **더** 많이 함 (PPO 0.43 vs 0.26).
    - 단, 짧은 위주 상태는 평균 불균형이 약 0.95, 긴 위주는 약 0.45로 **혼동 변수가 있음**.
  - 불균형 구간별 층화:
    - 일부 구간에서 RL은 짧은 위주일 때 재분배를 덜 함. PPO는 (0.4, 0.6]에서 긴 0.74 / 짧은 0.40, DQN은 (0.9, 1.5]에서 0.94 / 0.50.
    - 가중 평균 차이는 DQN·PPO 모두 +0.071.
    - 그러나 버스트 종류를 전혀 보지 않는 **주기 휴리스틱(대조군)도 +0.104** → 이 지표에는 정책과 무관한 차이가 섞여 있어 RL의 판별을 주장할 수 없음.
  - → **관측 특징 제거 ablation**(d_imbalance, change_rate 등 시간 변화 특징 제거 후 burst 성능 비교)으로 직접 검증할 것.

## DQN 조기 신호 (11/17, `results/runs/dqn_v1/`, moving, run 5개 × 20만 스텝, 기본 하이퍼파라미터)

| run seed | 0 | 1 | 2 | 3 | 4 | 평균 ± 95% CI |
|---|---|---|---|---|---|---|
| EVAL 효율 | 0.673 | 0.671 | 0.643 | 0.580 | 0.661 | 0.645 ± 0.048 |
| vs 임계값 총 시간 | +1.3% | +1.6% | +6.0% | +17.5% | +3.1% | +5.9% ± 8.4% |

- 학습 시간: run당 약 10분 (5개 병렬, 스레드 1개씩)
- 학습 곡선 `results/figures/learning_moving_dqn_v1.png`: **1만 스텝에서 최고(0.68)**, 그 뒤로는 오르지 않고 0.61~0.66 사이에서 출렁임
  - checkpoint마다 행동 분포가 크게 바뀜. 예: 같은 run에서 재분배 비율이 9% ↔ 95%로 오감
- **진단**: 학습된 Q의 크기 ≈ −25인데, 1등과 2등 행동의 Q 차이(중앙값)는 0.017~0.055
  - Q 크기의 약 0.1%라서 근사 오차만으로도 greedy 행동이 뒤집힘
  - 원인 1: 보상 대부분이 **행동과 무관한 부분**(평균 부하 = ideal_time)
  - 원인 2: γ = 0.99 → 유효 지평 약 100스텝
- **제안 (다음 실험)**
  1. 보상을 `−(step_time − ideal_time)/ref_load` (**초과 시간**)으로 바꿈
     - ideal_time은 패턴만으로 결정되고 행동과 무관 → **최적 정책은 그대로**, Q 크기만 줄어듦
     - 평가 지표(총 시간·효율)는 바뀌지 않음
  2. γ ∈ {0.9, 0.95, 0.99} 스윕: 재분배 효과는 수십 스텝 안에 나타남
  3. 필요하면 lr 낮추기 / 타깃 갱신 주기 늘리기

## DQN 안정화 실험 (12/1, moving, run 5개 × 20만 스텝)

`python -m analysis.summarize_runs --tags dqn_v1 stab_` → `results/tables/dqn_stabilization.md`, 그래프 `results/figures/dqn_stabilization_moving.png`

| 보상 | γ | 효율 (평균 ± 95% CI) | 최고 / 최저 run | vs 임계값 총 시간 |
|---|---|---|---|---|
| 시간 | 0.99 (`dqn_v1`) | 0.645 ± 0.048 | 0.673 / 0.580 | +5.9% ± 8.4% |
| 시간 | 0.95 | 0.663 ± 0.007 | 0.668 / 0.654 | +2.8% ± 1.1% |
| 초과 | 0.99 | 0.661 ± 0.018 | 0.674 / 0.646 | +3.1% ± 2.8% |
| 초과 | 0.95 | 0.667 ± 0.013 | 0.678 / 0.654 | +2.2% ± 2.0% |
| **초과** | **0.9** | **0.671 ± 0.004** | 0.675 / 0.669 | +1.5% ± 0.6% |
| (임계값 휴리스틱) | | 0.681 ± 0.004 | | 0 |

관찰
- 보상 변경과 γ 감소 **둘 다** 안정성을 높이고, 함께 쓸 때 가장 좋음.
  - run 간 CI: ±0.048 → ±0.004
  - 최저 run: 0.580 → 0.669
  - 진단(행동과 무관한 성분 때문에 행동 간 Q 차이가 묻힘)과 맞는 결과.
- γ=0.9 학습 곡선은 약 5만 스텝에서 수렴하고 이후 평탄. 수준은 주기 휴리스틱 정도.
- **여전히 임계값 휴리스틱보다 1.5% 느림** (CI가 0을 포함하지 않음).
- 행동 분석(EVAL):

  | | 행동 분포 | 재분배 비율 | 계산 시간 | 오버헤드 |
  |---|---|---|---|---|
  | DQN | 약 78%가 a=0, 약 20%가 a=3, 약·중 행동은 거의 안 씀 | 0.20~0.24 | 490~502 | 50~57 |
  | 임계값 | 전부 a=3 | 0.29 | 464 | 76 |

  - DQN은 임계값 규칙과 같은 형태의 정책을 배웠지만 재분배를 약간 덜 함 → 오버헤드 절감보다 불균형 손실이 큼.
  - 해석: 기본 설정의 moving은 "불균형 1차원 임계값 + 최강 행동"으로 거의 최적이라, RL이 다른 전략을 찾을 여지가 작음.
  - 근거: 휴리스틱 튜닝에서도 6개 조합 모두 최강 행동이 최적.
  - → **burst 패턴**(수명 차이)과 **c_mig ablation**(행동 세기의 트레이드오프가 바뀜)이 RL이 이길 수 있는지 볼 핵심 실험.
- **본 실험 DQN 설정 결정: `reward_mode="excess"`, γ=0.9** (나머지는 기본값).

## PPO moving 학습 (12/1, 초과 보상, run 5개 × 198,656 스텝)

`results/tables/moving_dqn_ppo.md`, 그래프 `results/figures/dqn_vs_ppo_moving.png`

| 알고리즘 | γ | 효율 (평균 ± 95% CI) | 최고 / 최저 run | vs 임계값 총 시간 | 재분배 비율 |
|---|---|---|---|---|---|
| DQN | 0.9 | 0.671 ± 0.004 | 0.675 / 0.669 | +1.5% ± 0.6% | 0.20–0.24 |
| PPO | 0.9 | 0.675 ± 0.001 | 0.675 / 0.674 | +1.0% ± 0.1% | 약 0.20 |
| **PPO** | **0.99** | **0.681 ± 0.001** | 0.682 / 0.681 | **+0.0% ± 0.1%** | 약 0.27 |
| 임계값 휴리스틱 | | 0.681 ± 0.004 | | 0 | 0.29 |

관찰
- **PPO(γ = 0.99)는 튜닝된 임계값 휴리스틱과 통계적으로 동률**이고, run 간 편차가 매우 작음 (±0.001).
- 학습 곡선: PPO는 약 3만 스텝에 수렴하고 이후 평탄. DQN(γ = 0.9)은 같은 수준 근처에서 계속 출렁임.
- 스모크 때 걱정한 "정책이 안 움직임"은 본 학습에서 해소. 엔트로피 1.38 → 0.31(γ 0.99) / 0.20(γ 0.9), clip 비율 초반 5–9% → 후반 0.
- **알고리즘마다 최적 γ가 다름**: DQN은 0.9 (0.99에서 불안정), PPO는 0.99 (0.9는 재분배를 덜 해서 −0.6%p). PPO는 GAE(λ = 0.95)와 어드밴티지 정규화로 긴 지평에서도 분산이 억제되는 것으로 보임 → 보고서 하이퍼파라미터 비교 항목.
- 두 알고리즘 모두 "약 70–80% 안 함 + 나머지 최강 행동"인 **임계값형 정책으로 수렴**. moving 기본 설정에서는 휴리스틱이 이미 최적에 가깝다는 앞의 해석을 뒷받침.
  - → 행동 분석(아래)으로 다듬음: 순수 임계값이 아니라 **부드러운 임계값**.
- **본 실험 설정 결정**: DQN = 초과 보상 + γ 0.9, PPO = 초과 보상 + γ 0.99.

## 행동 분석 — moving (12/2, `analysis/behavior.py`)

`python -m analysis.behavior --pattern moving --runs results/runs/stab_excess_g090/dqn_moving results/runs/ppo_excess_g099/ppo_moving --labels DQN PPO`
→ `results/behavior/moving/` (summary.md, rebalance_vs_imbalance.png, timeline.png, traces.csv). EVAL 에피소드 10개.

| 정책 | 적합 θ (재분배 여부를 가장 잘 맞히는 `imbalance > θ`) | 일치율 | 재분배 비율 | 재분배 시 행동 |
|---|---|---|---|---|
| 임계값 휴리스틱 | 0.250 | 1.000 | 0.296 | 전부 a=3 |
| PPO (run 5개) | 0.277 ± 0.018 | 0.886 ± 0.027 | 0.27–0.29 | 전부 a=3 |
| DQN (run 5개) | 0.395 ± 0.031 | 0.850 ± 0.023 | 0.20–0.24 | 80–99%가 a=3 |

관찰
- **PPO** = 튜닝 θ 근처(0.27)에서 매끄럽게 올라가는 **부드러운 임계값**.
  - 경계 부근(불균형 0.25–0.32)에서는 불균형 외의 특징으로 결정 → 단일 임계값 규칙으로 약 89%만 설명됨.
  - 그래도 총 시간은 임계값과 동률 → 경계 부근의 결정은 어느 쪽이든 비용 차가 작음.
- **DQN** = 훨씬 높은 곳(0.3–0.55)에서 완만하게 올라감 → 재분배 부족 → 임계값보다 1.5% 느린 원인이 이것.
  - 가치 기반 방법의 행동 간 Q 차가 경계 부근에서 작아 결정이 흐려지는 것과 일치.
- 주기 휴리스틱은 불균형과 거의 무관하게 재분배(곡선이 평평). 분석 코드가 기대대로 동작한다는 확인이기도 함.

## 초기 보정 결과 (참고용 — 튜닝 전 대략적인 그리드, seed 1000–1003)

`python -m experiments.sanity_check --seeds 4` 기준 (튜닝 전 대략적인 그리드)

| 패턴 | 안 함 | 항상 a=1 | 항상 a=2 | 항상 a=3 | 최고 주기 | 최고 임계값 |
|---|---|---|---|---|---|---|
| static | 0.404 | 0.721 | 0.728 | 0.605 | 0.904 (T=20) | **0.913** (th=0.1) |
| moving | 0.358 | 0.481 | 0.598 | 0.554 | 0.658 (T=5) | **0.682** (th=0.3) |
| burst  | 0.329 | 0.511 | 0.584 | 0.539 | 0.616 (T=5) | **0.689** (th=0.3) |

관찰
- 세 패턴 모두 "안 함"과 "항상 함"이 최적이 아니라서, **재분배 시점 결정에 의미가 있음**.
- 정적 패턴은 "초반에 세게 한 번 하고 멈춤"이 최적에 가깝고, 이동·버스트는 중간 빈도가 최적. 패턴마다 전략이 다름.
- 이동·버스트에서 최고 효율이 0.68 수준이라 ideal과의 격차가 큼. RL이 개선할 여지가 있음. 예상 원천:
  - 버스트: 짧은 버스트는 무시하는 판단
  - 이동: `change_rate` 기반으로 미리 대응
- ⚠️ 기본 비용에서는 마이그레이션 시간(c_mig 항)이 고정·iteration 오버헤드보다 훨씬 작음 (예: moving 39 vs 오버헤드 65~260). **c_mig 스케일 ablation**에서 이 비중을 바꿔 볼 것.
- ⚠️ 정적 패턴의 최고 임계값이 탐색 그리드 경계(0.1)에 걸림. 튜닝 때 더 작은 값(0.02~0.1)도 포함할 것.

### 참고: 16×16 (σ, 속도 2배 스케일)
| 패턴 | 안 함 | 최고 주기 | 최고 임계값 | 평가 시간 |
|---|---|---|---|---|
| static | 0.393 | 0.799 (T=8) | 0.882 | 약 7배 |
| moving | 0.344 | 0.494 (T=2) | 0.506 | 약 7배 |

## 알려진 한계 / 미해결

- 비율(연속) 소유 모델 → 실제 시스템은 셀을 통째로 옮김 (정수 할당). 보고서 한계로 기재.
- 지역성 비용(`c_locality × 평균 hop 변위`)은 구현만 되어 있고 기본값은 0.
- 휴리스틱은 `env.current_imbalance()`(관측 특징 `imbalance`와 같은 값)를 사용. RL과 같은 정보 범위인지는 보고서에 명시.
- 16×16에서 iteration당 약 0.7ms (메모리 대역폭 한계). 대형 메시 실험이 필요하면 float32 / 연산자 합성을 검토.

## 다음 할 일 (12/4 기준)

1. ~~문서 정리~~ (12/4): README 재현 순서·보상 설명·테스트 환경, progress 다음 할 일, 부록 요구사항 표
2. ~~보고서용 그래프~~ (12/4): `analysis/report_figures.py` 4장 + 기존 학습 곡선·행동 분석을 새 색 체계로 재생성
3. ~~clone 검증~~ (12/4): GitHub에서 새로 clone → 테스트 70개 통과, 모델 105개 존재, 본 실험 모델 30개 평가 효율이 manifest와 전부 일치, 결과표 재생성 결과가 저장소 버전과 동일, 그래프 생성 정상
4. (사용자) 저장소 공개 여부 확인
5. PPT 보고서: 초안 완성 (12/4) — `report/RL_meta_loadbalancer_report.pptx` + PDF, 21장
   - 생성: `report/deck/build_deck.js` (pptxgenjs). `STUDENT_ID`, `STUDENT_NAME` 환경 변수로 표지 정보 입력
   - 점검: `report/deck/export_png.ps1` — 실제 PowerPoint로 열어 PNG/PDF 내보내기 (열리지 않으면 손상)
   - 학번·이름(20211539 배재영) 입력해 재생성, PPT·PDF 커밋 (12/4). 남은 것: 사이버캠퍼스 제출
- 하지 않기로 한 것: c_mig ×8 DQN γ 0.99 확인 실험 (12/4 결정), 혼합 휴리스틱(주기 + 임계값) → 보고서 개선사항에만 기재

## 변경 이력

- **12/4**: 문서 정리(README 재현 순서·학습 명령·보상 설명·테스트 환경, progress 다음 할 일, 부록 요구사항 표). 보고서용 그래프 4장(`analysis/report_figures.py`).
  - 팔레트 검증에서 **임계값(노랑 #eda100)과 PPO(주황)가 정상 시각에서도 구분이 어렵다**(ΔE 13.7 < 15)는 실패가 나옴.
  - 색 체계를 `analysis/style.py`로 통일: DQN 파랑, PPO 주황, 임계값 청록, 주기 노랑, 안 함 분홍. 같은 알고리즘의 변형은 선 모양으로 구분.
  - 실제 배치 순서로 검증 통과. 기존 그래프 전부 재생성. 테스트 4개 추가(총 70개).
- **12/2 (5)**: 모델 업로드: `tools/collect_models.py`로 본 실험 30 + ablation 75개를 `results/models/`에 모음 (12.2 MB, `manifest.csv`), `.gitignore` 예외. `experiments/evaluate_model.py`(모델 파일 하나로 평가, final.json 값 재현 확인). README에 모델 절·본 실험 결과 추가.
- **12/2 (4)**: 튜닝 일반화 점검 스크립트 `analysis/check_tuning_transfer.py` (18가지 중 12가지 사후 최적 일치, 최대 차이 0.0041). 초록에 휴리스틱을 기준점으로 삼은 이유와 점검 결과 추가.
- **12/2 (3)**: ablation 전부 완료 (75 run + 재튜닝 4종) → 결과 동결. c_mig ×4·×8에서 RL 붕괴(재분배 안 함으로 수렴), 특징 제거 효과 미미, 세기 선택 설정에서도 RL ≤ 휴리스틱. `analysis/ablation_table.py`. cmig4 PPO moving 교착 후 재실행.
- **12/2 (2)**: 본 실험 완료 (static·burst × DQN·PPO × 5) → RL은 세 패턴 모두 임계값을 못 이김 (PPO +0~1.8%, DQN +1.5~11.5%). 종합표 `analysis/main_table.py`. 행동 분석에 층화 비교 추가(원시 비교의 혼동 발견, 대조군으로 확인). 학습 곡선 색을 개체별로 고정.
- **12/2**: 본 실험(static·burst × DQN·PPO × 5) 시작. 행동 분석 스크립트 + 테스트 5개, moving 행동 분석 → PPO는 부드러운 임계값(θ≈0.28), DQN은 늦게 재분배(θ≈0.40).
- **12/1 (3)**: PPO moving 학습 (γ 0.9 / 0.99) → γ 0.99가 임계값과 동률. 그래프 직접 라벨 겹침 수정.
- **12/1 (2)**: DQN 안정화 실험 완료 → 초과 보상 + γ 0.9 채택. 결과 집계 표·안정화 그래프. progress.md 부록(명세·코드 구조·해설, `tools/build_code_doc.py`로 생성). 보고서 초록 초안(`report/abstract.md`).
- **12/1**: (사용자 커밋 `377d806`, origin = GitHub `765PROAS/ML_project`). `reward_mode` 추가, DQN 안정화 실험 시작(run 20개), 결과 집계 스크립트, PPO 구현 + 테스트 8개 + 스모크. CSV 저장이 행마다 다른 열을 처리하도록 수정.
- **11/17 (3)**: DQN 구현(`agents/dqn.py`) + 학습 실행기 + 학습 곡선 그래프, 테스트 8개 추가(총 52개). VALID_SEEDS 추가. moving 패턴 조기 신호: 휴리스틱 수준이지만 불안정 → 원인 진단(행동 간 Q 차이가 Q 크기의 0.1%).
- **11/17 (2)**: git 저장소 생성·첫 커밋. `baselines/tune.py` 그리드 서치 튜닝, seed 규약, 95% CI 유틸, 테스트 6개 추가. 튜닝된 베이스라인 수치표 확보.
- **11/17**: 환경(메시·확산·패턴·Gym 래퍼), 테스트 38개, 휴리스틱 베이스라인, sanity check 스크립트. 슬라이싱 기반 확산으로 바꿔 속도 개선. 8×8 기본값과 비용·패턴 파라미터 보정.

<!-- CODE-DOC:START -->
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

<details><summary>원문 <code>Mesh2D.__init__</code> — [envs/mesh.py:39](envs/mesh.py#L39-L48) (10줄)</summary>

```python
def __init__(self, height: int = 16, width: int = 16, cells_per_pe: int = 1):
    if height < 1 or width < 1 or cells_per_pe < 1:
        raise ValueError("height, width, cells_per_pe 는 1 이상이어야 합니다")
    self.H, self.W = height, width
    self.s = cells_per_pe
    self.P = height * width
    self.cell_H, self.cell_W = height * cells_per_pe, width * cells_per_pe
    self.C = self.cell_H * self.cell_W
    self.edges = self._build_edges()          # (E, 2) 방향 간선, 양방향 모두 포함
    self.degree = np.bincount(self.edges[:, 0], minlength=self.P)
```

</details>

- `_build_edges`: 각 PE (i, j)에서 상·하·좌·우 이웃이 메시 안에 있으면 간선 (p, q)를 추가합니다. 같은 쌍이 (p, q)와 (q, p) 두 번 나옵니다.

<details><summary>원문 <code>Mesh2D._build_edges</code> — [envs/mesh.py:57](envs/mesh.py#L57-L66) (10줄)</summary>

```python
def _build_edges(self) -> np.ndarray:
    edges = []
    for i in range(self.H):
        for j in range(self.W):
            p = self.pe_index(i, j)
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < self.H and 0 <= nj < self.W:
                    edges.append((p, self.pe_index(ni, nj)))
    return np.asarray(edges, dtype=np.int64).reshape(-1, 2)
```

</details>

- `initial_ownership`: 셀 번호 c를 셀 좌표 (ci, cj)로 바꾸고, 그 셀이 속한 블록의 PE `owner = (ci // s)·W + (cj // s)`에 비율 1을 줍니다. 결과는 s = 1이면 단위행렬, s > 1이면 PE마다 s² 개의 셀을 가진 블록 행렬입니다.

<details><summary>원문 <code>Mesh2D.initial_ownership</code> — [envs/mesh.py:68](envs/mesh.py#L68-L74) (7줄)</summary>

```python
def initial_ownership(self) -> np.ndarray:
    """셀 블록 -> PE 의 초기 소유 행렬 (각 셀은 자기 블록의 PE가 100% 소유)."""
    M = np.zeros((self.C, self.P))
    ci, cj = np.divmod(np.arange(self.C), self.cell_W)
    owner = (ci // self.s) * self.W + (cj // self.s)
    M[np.arange(self.C), owner] = 1.0
    return M
```

</details>

- `hop_distance`: PE 번호를 좌표로 바꿔 맨해튼 거리(메시 hop 수)를 계산합니다. 배열을 넣으면 브로드캐스팅됩니다. 환경에서 "셀의 원래 PE ↔ 모든 PE" 거리 행렬을 만들 때 씁니다.

<details><summary>원문 <code>Mesh2D.hop_distance</code> — [envs/mesh.py:76](envs/mesh.py#L76-L80) (5줄)</summary>

```python
def hop_distance(self, p: np.ndarray | int, q: np.ndarray | int) -> np.ndarray:
    """PE 간 맨해튼 거리 (메시 hop 수)."""
    pi, pj = np.divmod(np.asarray(p), self.W)
    qi, qj = np.divmod(np.asarray(q), self.W)
    return np.abs(pi - qi) + np.abs(pj - qj)
```

</details>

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

<details><summary>원문 <code>diffusion_step</code> — [envs/mesh.py:88](envs/mesh.py#L88-L132) (45줄)</summary>

```python
def diffusion_step(w: np.ndarray, M: np.ndarray, mesh: Mesh2D, alpha: float):
    """확산 1회. (M_new, info) 반환.

    info:
        outflow   : (P,) PE별 송신 총량
        volume    : 이번 iteration 총 이동량 (= flow.sum(), 각 이동은 1 hop)
    """
    if not (0.0 <= alpha <= 0.25):
        raise ValueError(f"alpha는 [0, 0.25] 범위여야 합니다 (받은 값: {alpha})")
    H, W = mesh.H, mesh.W
    Lg = (w @ M).reshape(H, W)

    # 4방향 흐름. 각 배열은 "보내는 PE" 위치 기준.
    dh = Lg[:, :-1] - Lg[:, 1:]                  # (H, W-1): (i,j) vs (i,j+1)
    dv = Lg[:-1, :] - Lg[1:, :]                  # (H-1, W): (i,j) vs (i+1,j)
    f_right = alpha * np.maximum(dh, 0.0)        # (i,j)   -> (i,j+1)
    f_left = alpha * np.maximum(-dh, 0.0)        # (i,j+1) -> (i,j)
    f_down = alpha * np.maximum(dv, 0.0)         # (i,j)   -> (i+1,j)
    f_up = alpha * np.maximum(-dv, 0.0)          # (i+1,j) -> (i,j)

    outflow = np.zeros((H, W))
    outflow[:, :-1] += f_right
    outflow[:, 1:] += f_left
    outflow[:-1, :] += f_down
    outflow[1:, :] += f_up

    def ratio(f, Ls):
        return np.divide(f, Ls, out=np.zeros_like(f), where=Ls > 0)

    r_right, r_left = ratio(f_right, Lg[:, :-1]), ratio(f_left, Lg[:, 1:])
    r_down, r_up = ratio(f_down, Lg[:-1, :]), ratio(f_up, Lg[1:, :])
    out_ratio = ratio(outflow, Lg)               # alpha <= 0.25 이면 <= 1

    # M_new = M @ K 를 메시 구조로 직접 계산 (K는 행 확률 행렬, 비음수)
    Mg = M.reshape(-1, H, W)
    Mn = Mg * (1.0 - out_ratio)
    Mn[:, :, 1:] += Mg[:, :, :-1] * r_right
    Mn[:, :, :-1] += Mg[:, :, 1:] * r_left
    Mn[:, 1:, :] += Mg[:, :-1, :] * r_down
    Mn[:, :-1, :] += Mg[:, 1:, :] * r_up
    # 부동소수 오차로 생기는 아주 작은 음수 제거 (이론상 K >= 0 이므로 M_new >= 0)
    np.maximum(Mn, 0.0, out=Mn)

    outflow = outflow.ravel()
    return Mn.reshape(M.shape), {"outflow": outflow, "volume": float(outflow.sum())}
```

</details>

#### `diffuse(w, M, mesh, alpha, iters)` — 확산 k회
`diffusion_step`을 `iters`번 반복하면서 iteration별 총 이동량(`volume_per_iter`)과 PE 최대 송신량(`max_outflow_per_iter`)을 기록합니다.
- w는 한 스텝 안에서 고정이라 iteration마다 L만 바뀝니다.
- 다른 hop 수로 이동한 작업은 iteration마다 한 번씩 계상됩니다. 그래서 2 hop 이동은 두 번 셉니다.

<details><summary>원문 <code>diffuse</code> — [envs/mesh.py:135](envs/mesh.py#L135-L152) (18줄)</summary>

```python
def diffuse(w: np.ndarray, M: np.ndarray, mesh: Mesh2D, alpha: float, iters: int):
    """확산을 iters 회 반복. (M_new, info) 반환.

    info:
        volume_per_iter   : (iters,) iteration별 총 이동량
        max_outflow_per_iter : (iters,) iteration별 PE 최대 송신량
        volume            : 총 이동량 = 이동량 x hop 합 (각 iteration의 이동은 1 hop)
    """
    vols, maxouts = [], []
    for _ in range(iters):
        M, info = diffusion_step(w, M, mesh, alpha)
        vols.append(info["volume"])
        maxouts.append(float(info["outflow"].max()) if info["outflow"].size else 0.0)
    return M, {
        "volume_per_iter": np.asarray(vols),
        "max_outflow_per_iter": np.asarray(maxouts),
        "volume": float(np.sum(vols)),
    }
```

</details>

---

### C2. 부하 패턴 — `envs/patterns.py`

#### `_gaussian(cell_H, cell_W, ci, cj, sigma)`
(ci, cj)를 중심으로 하는 2D 가우시안 `exp(−d²/2σ²)`를 셀 격자 위에 만듭니다(최댓값 1).

<details><summary>원문 <code>_gaussian</code> — [envs/patterns.py:15](envs/patterns.py#L15-L17) (3줄)</summary>

```python
def _gaussian(cell_H: int, cell_W: int, ci: float, cj: float, sigma: float) -> np.ndarray:
    ii, jj = np.mgrid[0:cell_H, 0:cell_W]
    return np.exp(-((ii - ci) ** 2 + (jj - cj) ** 2) / (2.0 * sigma ** 2))
```

</details>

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

<details><summary>원문 <code>LoadPattern</code> — [envs/patterns.py:20](envs/patterns.py#L20-L56) (37줄)</summary>

```python
class LoadPattern:
    name = "base"

    def __init__(self, cell_H: int, cell_W: int, base: float = 1.0, noise: float = 0.0):
        self.cell_H, self.cell_W = cell_H, cell_W
        self.base = base
        self.noise = noise           # 셀별 곱셈 잡음 표준편차 (0이면 결정적)
        self.rng: np.random.Generator | None = None
        self.t = 0

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        self.rng = rng
        self.t = 0
        self._reset()
        return self._current()

    def step(self) -> np.ndarray:
        self.t += 1
        self._advance()
        return self._current()

    # 하위 클래스 구현 ----------------------------------------------------
    def _reset(self):
        raise NotImplementedError

    def _advance(self):
        raise NotImplementedError

    def _field(self) -> np.ndarray:
        """base 위에 더해지는 추가 부하 (cell_H, cell_W), >= 0."""
        raise NotImplementedError

    def _current(self) -> np.ndarray:
        w = self.base + self._field()
        if self.noise > 0:
            w = w * np.clip(1.0 + self.noise * self.rng.standard_normal(w.shape), 0.5, 1.5)
        return w.ravel().astype(np.float64)
```

</details>

#### `StaticHotspot`
`_reset`에서 중심 `n_spots`개를 균등 분포로 뽑고, 가우시안 합 × `amplitude`를 `_cache`에 저장합니다. `_advance`는 아무것도 하지 않아서 에피소드 내내 같은 w가 나옵니다.

<details><summary>원문 <code>StaticHotspot</code> — [envs/patterns.py:59](envs/patterns.py#L59-L77) (19줄)</summary>

```python
class StaticHotspot(LoadPattern):
    """고정 위치 가우시안 핫스팟. 위치는 에피소드마다 seed로 결정."""
    name = "static"

    def __init__(self, cell_H, cell_W, n_spots=2, amplitude=4.0, sigma=1.2, **kw):
        super().__init__(cell_H, cell_W, **kw)
        self.n_spots, self.amplitude, self.sigma = n_spots, amplitude, sigma

    def _reset(self):
        self.centers = self.rng.uniform([0, 0], [self.cell_H - 1, self.cell_W - 1],
                                        size=(self.n_spots, 2))
        self._cache = sum(_gaussian(self.cell_H, self.cell_W, ci, cj, self.sigma)
                          for ci, cj in self.centers) * self.amplitude

    def _advance(self):
        pass

    def _field(self):
        return self._cache
```

</details>

#### `MovingHotspot`
- `pos`: (n_spots, 2) 중심 위치, `vel`: 방향 각 θ ~ U(0, 2π), 크기 `speed`의 속도
- `_advance`: `pos += vel`. 축별로 [0, 격자 끝]을 넘으면 거울 반사(`−pos` 또는 `2·hi − pos`)하고 그 축의 속도 부호를 뒤집습니다.
- 가우시안이 경계에서 잘리므로 총 작업량은 약간 변합니다.

<details><summary>원문 <code>MovingHotspot</code> — [envs/patterns.py:80](envs/patterns.py#L80-L107) (28줄)</summary>

```python
class MovingHotspot(LoadPattern):
    """일정 속도로 떠다니며 벽에서 반사되는 가우시안 핫스팟 (입자 밀집 영역 유추)."""
    name = "moving"

    def __init__(self, cell_H, cell_W, n_spots=2, amplitude=4.0, sigma=1.2,
                 speed=0.15, **kw):
        super().__init__(cell_H, cell_W, **kw)
        self.n_spots, self.amplitude, self.sigma, self.speed = n_spots, amplitude, sigma, speed

    def _reset(self):
        self.pos = self.rng.uniform([0, 0], [self.cell_H - 1, self.cell_W - 1],
                                    size=(self.n_spots, 2))
        theta = self.rng.uniform(0, 2 * np.pi, size=self.n_spots)
        self.vel = self.speed * np.stack([np.cos(theta), np.sin(theta)], axis=1)

    def _advance(self):
        self.pos = self.pos + self.vel
        hi = np.array([self.cell_H - 1, self.cell_W - 1], dtype=float)
        for d in range(2):
            low = self.pos[:, d] < 0
            high = self.pos[:, d] > hi[d]
            self.pos[low, d] = -self.pos[low, d]
            self.pos[high, d] = 2 * hi[d] - self.pos[high, d]
            self.vel[low | high, d] *= -1

    def _field(self):
        return sum(_gaussian(self.cell_H, self.cell_W, ci, cj, self.sigma)
                   for ci, cj in self.pos) * self.amplitude
```

</details>

#### `RandomBurst`
- `bursts`: 버스트 dict 리스트 `{center, amp, decay}`
- `_maybe_spawn`: 동시 개수가 `max_bursts` 미만이고 확률 `p_burst`에 걸리면 생성합니다.
  - 수명 `life`: 확률 `p_short`로 `short_life`(3), 아니면 `long_life`(40)
  - `decay = exp(−1/life)`, 초기 진폭 = `amplitude × U(0.5, 1.5)`
- `_advance`: 모든 진폭에 decay를 곱하고, 0.05 이하는 제거한 뒤 생성을 시도합니다.
- 설계 의도: 짧은 버스트(곧 사라짐)와 긴 버스트를 섞어서, "지금 재분배할 가치가 있는가"라는 판단이 의미 있게 만듭니다.

<details><summary>원문 <code>RandomBurst</code> — [envs/patterns.py:110](envs/patterns.py#L110-L149) (40줄)</summary>

```python
class RandomBurst(LoadPattern):
    """랜덤 위치에 생겼다가 지수적으로 사라지는 버스트.

    매 스텝 확률 p_burst 로 새 버스트 생성. 버스트마다 수명이 다르다:
    확률 p_short 로 짧은 버스트(평균 수명 short_life), 아니면 긴 버스트(long_life).
    -> "곧 사라질 불균형은 굳이 재분배하지 않는" 판단의 여지를 만든다.
    """
    name = "burst"

    def __init__(self, cell_H, cell_W, p_burst=0.15, amplitude=6.0, sigma=1.0,
                 p_short=0.6, short_life=3.0, long_life=40.0, max_bursts=16, **kw):
        super().__init__(cell_H, cell_W, **kw)
        self.p_burst, self.amplitude, self.sigma = p_burst, amplitude, sigma
        self.p_short, self.short_life, self.long_life = p_short, short_life, long_life
        self.max_bursts = max_bursts

    def _reset(self):
        self.bursts: list[dict] = []   # 각 버스트: center, amp, decay
        self._maybe_spawn()

    def _maybe_spawn(self):
        if len(self.bursts) < self.max_bursts and self.rng.random() < self.p_burst:
            life = self.short_life if self.rng.random() < self.p_short else self.long_life
            self.bursts.append({
                "center": self.rng.uniform([0, 0], [self.cell_H - 1, self.cell_W - 1]),
                "amp": self.amplitude * self.rng.uniform(0.5, 1.5),
                "decay": np.exp(-1.0 / life),
            })

    def _advance(self):
        for b in self.bursts:
            b["amp"] *= b["decay"]
        self.bursts = [b for b in self.bursts if b["amp"] > 0.05]
        self._maybe_spawn()

    def _field(self):
        f = np.zeros((self.cell_H, self.cell_W))
        for b in self.bursts:
            f += b["amp"] * _gaussian(self.cell_H, self.cell_W, *b["center"], self.sigma)
        return f
```

</details>

<details><summary>원문 <code>make_pattern</code> — [envs/patterns.py:155](envs/patterns.py#L155-L158) (4줄)</summary>

```python
def make_pattern(name: str, cell_H: int, cell_W: int, **kwargs) -> LoadPattern:
    if name not in PATTERNS:
        raise ValueError(f"알 수 없는 패턴: {name} (가능: {list(PATTERNS)})")
    return PATTERNS[name](cell_H, cell_W, **kwargs)
```

</details>

---

### C3. 환경 — `envs/lb_env.py`

#### 상수와 설정
- `DEFAULT_ACTIONS`: 행동 index → (α, k)
- `ALL_FEATURES`: 관측 특징 이름 목록. `EnvConfig.features`로 일부만 골라 ablation합니다.
- `EnvConfig`: 모든 환경 파라미터를 담는 dataclass입니다. 의미는 A3 표 참고.

<details><summary>원문 <code>DEFAULT_ACTIONS</code> — [envs/lb_env.py:35](envs/lb_env.py#L35-L35) (1줄)</summary>

```python
DEFAULT_ACTIONS = ((0.0, 0), (0.10, 2), (0.20, 4), (0.20, 16))
```

</details>

<details><summary>원문 <code>EnvConfig</code> — [envs/lb_env.py:50](envs/lb_env.py#L50-L67) (18줄)</summary>

```python
@dataclass
class EnvConfig:
    height: int = 8
    width: int = 8
    cells_per_pe: int = 1
    pattern: str = "moving"
    pattern_kwargs: dict = field(default_factory=dict)
    episode_len: int = 200
    actions: tuple = DEFAULT_ACTIONS
    c_mig: float = 1.0
    c_iter: float = 0.05
    c_fixed: float = 0.5
    c_locality: float = 0.0
    reward_mode: str = "time"       # "time": -step_time, "excess": -(step_time - ideal_time)
    mig_aggregate: str = "max"      # "max": 링크 병렬 전송 (PE 최대 송신량), "mean": 평균
    features: tuple = ALL_FEATURES
    since_cap: int = 50
    warm_start: bool = False        # True면 reset 시 초기 부하로 충분히 확산된 M에서 시작
```

</details>

#### `MeshLBEnv.__init__`
1. `overrides`(키워드 인자)로 설정을 덮어씁니다. 모르는 키, 특징, 보상·집계 모드가 들어오면 바로 `ValueError`를 냅니다.
2. `Mesh2D`와 패턴 객체를 만듭니다.
3. `ref_load = base·C/P`: 균등 상태의 PE당 기본 부하로, 보상 스케일입니다.
4. `_home_dist` (C, P): 각 셀의 원래 PE와 모든 PE 사이의 hop 거리입니다. 지역성 지표에 씁니다.
5. 행동 공간 `Discrete(len(actions))`, 관측 공간 `Box(obs_dim)`을 만듭니다. `last_action`은 행동 수만큼의 차원을 차지합니다.

<details><summary>원문 <code>MeshLBEnv.__init__</code> — [envs/lb_env.py:73](envs/lb_env.py#L73-L102) (30줄)</summary>

```python
def __init__(self, config: EnvConfig | None = None, **overrides):
    super().__init__()
    cfg = config or EnvConfig()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"알 수 없는 설정: {k}")
        setattr(cfg, k, v)
    cfg.features = tuple(cfg.features)          # JSON 등에서 리스트로 와도 튜플로 고정
    unknown = set(cfg.features) - set(ALL_FEATURES)
    if unknown:
        raise ValueError(f"알 수 없는 feature: {unknown}")
    if cfg.reward_mode not in ("time", "excess"):
        raise ValueError("reward_mode는 'time' 또는 'excess'")
    if cfg.mig_aggregate not in ("max", "mean"):
        raise ValueError("mig_aggregate는 'max' 또는 'mean'")
    self.cfg = cfg

    self.mesh = Mesh2D(cfg.height, cfg.width, cfg.cells_per_pe)
    self.pattern = make_pattern(cfg.pattern, self.mesh.cell_H, self.mesh.cell_W,
                                **cfg.pattern_kwargs)
    self.actions = tuple((float(a), int(k)) for a, k in cfg.actions)
    self.ref_load = self.pattern.base * self.mesh.C / self.mesh.P

    # 셀 c의 초기 PE와 각 PE 사이 hop 거리 (지역성 지표용), (C, P)
    home = self.mesh.initial_ownership().argmax(axis=1)
    self._home_dist = self.mesh.hop_distance(home[:, None], np.arange(self.mesh.P)[None, :])

    self.action_space = spaces.Discrete(len(self.actions))
    self.obs_dim = sum(len(self.actions) if f == "last_action" else 1 for f in cfg.features)
    self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)
```

</details>

#### `MeshLBEnv.reset(seed)`
- `super().reset(seed=seed)`: Gymnasium이 `self.np_random`을 seed로 초기화합니다. 이것을 패턴에 넘기므로 **같은 seed → 같은 w 시퀀스**가 됩니다.
- `M`을 초기 소유로 되돌립니다(`warm_start`면 미리 200회 확산).
- 관측용 기억 변수를 초기화합니다.
  - `_L_after`: 직전 재분배 후 부하. `change_rate` 계산용
  - `_prev_imbalance`: 직전 재분배 후 불균형. `d_imbalance` 계산용
  - `_since_last`: 마지막 재분배 후 경과 스텝. 처음에는 cap 값이라 "오래전"으로 취급
  - `_last_action`: 직전 행동. 처음에는 0

<details><summary>원문 <code>MeshLBEnv.reset</code> — [envs/lb_env.py:144](envs/lb_env.py#L144-L156) (13줄)</summary>

```python
def reset(self, *, seed: int | None = None, options: dict | None = None):
    super().reset(seed=seed)
    self.t = 0
    self.w = self.pattern.reset(self.np_random)
    self.M = self.mesh.initial_ownership()
    if self.cfg.warm_start:
        self.M, _ = diffuse(self.w, self.M, self.mesh, 0.2, 200)
    self._L_after = self.w @ self.M
    self._prev_imbalance = self._stats(self._L_after)["imbalance"]
    self._since_last = self.cfg.since_cap
    self._last_action = 0
    obs = self._obs()
    return obs, {"loads": self._L_after.copy()}
```

</details>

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

<details><summary>원문 <code>MeshLBEnv.step</code> — [envs/lb_env.py:158](envs/lb_env.py#L158-L210) (53줄)</summary>

```python
def step(self, action):
    a = int(action)
    if not self.action_space.contains(a):
        raise ValueError(f"잘못된 행동: {action}")
    alpha, k = self.actions[a]
    cfg = self.cfg

    mig_time = 0.0
    volume = 0.0
    if k > 0:
        self.M, dinfo = diffuse(self.w, self.M, self.mesh, alpha, k)
        per_iter = dinfo["max_outflow_per_iter"] if cfg.mig_aggregate == "max" \
            else dinfo["volume_per_iter"] / self.mesh.P
        mig_time = cfg.c_mig * float(per_iter.sum())
        volume = dinfo["volume"]
        self._since_last = 0
    else:
        self._since_last += 1

    L = self.w @ self.M
    compute_time = float(L.max())
    overhead = cfg.c_iter * k + (cfg.c_fixed if k > 0 else 0.0)
    # 평균 hop 변위: 작업 한 단위가 원래 PE에서 몇 hop 떨어진 곳에서 계산되는가
    displacement = float((self.w[:, None] * self.M * self._home_dist).sum() / self.w.sum())
    locality_time = cfg.c_locality * displacement
    step_time = compute_time + mig_time + overhead + locality_time
    ideal_time = float(L.mean())
    excess = step_time - ideal_time if cfg.reward_mode == "excess" else step_time
    reward = -excess / self.ref_load

    info = {
        "step_time": step_time,
        "compute_time": compute_time,
        "mig_time": mig_time,
        "overhead": overhead,
        "locality_time": locality_time,
        "ideal_time": ideal_time,           # 완벽 균등 + 비용 0 일 때의 하한
        "volume": volume,                   # 이동량 x hop 총합
        "imbalance_after": compute_time / ideal_time - 1.0,
        "displacement": displacement,
        "alpha": alpha,
        "k": k,
    }

    # 다음 스텝으로 진행
    self._L_after = L
    self._prev_imbalance = info["imbalance_after"]   # d_imbalance = 패턴에 의한 변화
    self._last_action = a
    self.t += 1
    self.w = self.pattern.step()
    obs = self._obs()
    truncated = self.t >= cfg.episode_len
    return obs, reward, False, truncated, info
```

</details>

#### 관측 계산 `_stats`, `_obs`, `current_imbalance`
- `_stats(L)`: imbalance, cv, max_grad(방향 간선 중 가장 큰 `L_p − L_q`를 평균으로 나눔), mean
- `_obs()`: 현재 `L = w @ M`(행동 전)으로 특징 사전을 만들고, `cfg.features` 순서대로 이어 붙여 float32 벡터를 만듭니다.
- `current_imbalance()`: 휴리스틱이 쓰는 값입니다. 관측의 `imbalance`와 같습니다.

<details><summary>원문 <code>MeshLBEnv._stats</code> — [envs/lb_env.py:105](envs/lb_env.py#L105-L113) (9줄)</summary>

```python
def _stats(self, L: np.ndarray) -> dict:
    mean = L.mean()
    src, dst = self.mesh.edges[:, 0], self.mesh.edges[:, 1]
    return {
        "imbalance": L.max() / mean - 1.0,
        "cv": L.std() / mean,
        "max_grad": float(np.max(L[src] - L[dst])) / mean if len(src) else 0.0,
        "mean": mean,
    }
```

</details>

<details><summary>원문 <code>MeshLBEnv._obs</code> — [envs/lb_env.py:120](envs/lb_env.py#L120-L141) (22줄)</summary>

```python
def _obs(self) -> np.ndarray:
    L = self.w @ self.M
    st = self._stats(L)
    vals = {
        "imbalance": st["imbalance"],
        "cv": st["cv"],
        "d_imbalance": st["imbalance"] - self._prev_imbalance,
        "change_rate": np.abs(L - self._L_after).sum() / L.sum(),
        "max_grad": st["max_grad"],
        "load_level": st["mean"] / self.ref_load,
        "since_last": min(self._since_last, self.cfg.since_cap) / self.cfg.since_cap,
        "time_frac": self.t / self.cfg.episode_len,
    }
    parts = []
    for f in self.cfg.features:
        if f == "last_action":
            oh = np.zeros(len(self.actions))
            oh[self._last_action] = 1.0
            parts.extend(oh)
        else:
            parts.append(vals[f])
    return np.asarray(parts, dtype=np.float32)
```

</details>

<details><summary>원문 <code>make_env</code> — [envs/lb_env.py:213](envs/lb_env.py#L213-L214) (2줄)</summary>

```python
def make_env(pattern: str = "moving", **overrides) -> MeshLBEnv:
    return MeshLBEnv(EnvConfig(pattern=pattern), **overrides)
```

</details>

---

### C4. 휴리스틱과 평가 루프 — `baselines/heuristics.py`

모든 정책은 `reset()`과 `act(obs, env) → 행동 index` 인터페이스를 가집니다. RL 평가용 `GreedyPolicy`도 같은 인터페이스라 평가 루프 하나로 모두 평가합니다.

| 정책 | 규칙 | 파라미터 |
|---|---|---|
| `NoRebalance` | 항상 0 | – |
| `Periodic` | 내부 카운터 `t`가 `period`의 배수일 때 `action`(t = 0에서도 발동) | period, action |
| `Threshold` | `env.current_imbalance() > threshold`면 `action` | threshold, action |
| `FixedAction` | 항상 `action` (점검용) | action |

<details><summary>원문 <code>Periodic</code> — [baselines/heuristics.py:23](baselines/heuristics.py#L23-L36) (14줄)</summary>

```python
class Periodic:
    """period 스텝마다 action 으로 재분배."""
    name = "periodic"

    def __init__(self, period: int, action: int):
        self.period, self.action = period, action

    def reset(self):
        self.t = 0

    def act(self, obs, env):
        a = self.action if self.t % self.period == 0 else 0
        self.t += 1
        return a
```

</details>

<details><summary>원문 <code>Threshold</code> — [baselines/heuristics.py:39](baselines/heuristics.py#L39-L50) (12줄)</summary>

```python
class Threshold:
    """불균형(max/mean - 1)이 threshold 를 넘으면 action 으로 재분배."""
    name = "threshold"

    def __init__(self, threshold: float, action: int):
        self.threshold, self.action = threshold, action

    def reset(self):
        pass

    def act(self, obs, env):
        return self.action if env.current_imbalance() > self.threshold else 0
```

</details>

#### `run_episode(env, policy, seed)`
에피소드 하나를 끝까지 실행합니다.
- `tot`: info의 비용 항목별 누적합
- `ret`: 보상 합
- `n_rebal`: k > 0이었던 스텝 수
- `actions`: 행동 기록

반환하는 지표는 총 시간, 이상적 시간, 효율(`ideal / total`), 비용 분해, 재분배 비율, 행동 히스토그램입니다.

<details><summary>원문 <code>run_episode</code> — [baselines/heuristics.py:67](baselines/heuristics.py#L67-L97) (31줄)</summary>

```python
def run_episode(env, policy, seed: int) -> dict:
    """정책으로 에피소드 1회 실행 후 지표 반환."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    tot = {"step_time": 0.0, "compute_time": 0.0, "mig_time": 0.0, "overhead": 0.0,
           "locality_time": 0.0, "ideal_time": 0.0, "volume": 0.0}
    ret, n_rebal = 0.0, 0
    actions = []
    done = False
    while not done:
        a = policy.act(obs, env)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        ret += r
        n_rebal += info["k"] > 0
        actions.append(a)
        for key in tot:
            tot[key] += info[key]
    return {
        "return": ret,
        "total_time": tot["step_time"],
        "ideal_time": tot["ideal_time"],
        "efficiency": tot["ideal_time"] / tot["step_time"],   # 1 이 이상적
        "compute_time": tot["compute_time"],
        "mig_time": tot["mig_time"],
        "overhead": tot["overhead"],
        "locality_time": tot["locality_time"],
        "volume": tot["volume"],
        "rebalance_frac": n_rebal / len(actions),
        "action_hist": np.bincount(actions, minlength=env.action_space.n).tolist(),
    }
```

</details>

<details><summary>원문 <code>evaluate</code> — [baselines/heuristics.py:100](baselines/heuristics.py#L100-L107) (8줄)</summary>

```python
def evaluate(env, policy, seeds) -> dict:
    """여러 seed 평균 / 표준편차."""
    runs = [run_episode(env, policy, s) for s in seeds]
    keys = [k for k in runs[0] if k != "action_hist"]
    out = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    out.update({f"{k}_std": float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0
                for k in ("total_time", "efficiency")})
    return out
```

</details>

---

### C5. 휴리스틱 튜닝 — `baselines/tune.py`

- `PERIODS`(18개), `THRESHOLDS`(20개): 탐색 그리드입니다. `QUICK_*`는 동작 확인용 거친 그리드입니다.
- `build_grid(n_actions, quick)`: `[("none", {}), ("periodic", {period, action}) …, ("threshold", {threshold, action}) …]` 목록을 만듭니다. 행동은 1..n−1(재분배하는 행동만)입니다.
- `_job(args)`: 워커 함수입니다. Windows의 multiprocessing(spawn)에서 pickle되도록 모듈 최상위에 둡니다. 한 설정을 여러 seed에서 실행해 에피소드별 지표 목록을 반환합니다.
- `summarize(eps)`: 지표별로 (평균, 95% CI 반폭)을 계산합니다.

<details><summary>원문 <code>build_grid</code> — [baselines/tune.py:58](baselines/tune.py#L58-L65) (8줄)</summary>

```python
def build_grid(n_actions: int, quick: bool) -> list[tuple[str, dict]]:
    periods = QUICK_PERIODS if quick else PERIODS
    thresholds = QUICK_THRESHOLDS if quick else THRESHOLDS
    actions = range(1, n_actions)
    grid = [("none", {})]
    grid += [("periodic", {"period": T, "action": a}) for T in periods for a in actions]
    grid += [("threshold", {"threshold": th, "action": a}) for th in thresholds for a in actions]
    return grid
```

</details>

<details><summary>원문 <code>_job</code> — [baselines/tune.py:68](baselines/tune.py#L68-L79) (12줄)</summary>

```python
def _job(args):
    """워커: 한 설정을 여러 seed 에서 실행. Windows spawn 을 위해 최상위 함수."""
    pattern, family, params, env_overrides, seeds = args
    env = make_env(pattern, **env_overrides)
    policy = make_policy(family, params)
    eps = []
    for s in seeds:
        m = run_episode(env, policy, s)
        m.pop("action_hist")
        m["seed"] = s
        eps.append(m)
    return pattern, family, params, eps
```

</details>

#### `main()` — 3단계
1. **그리드 서치**: (패턴 × 설정) 작업을 `Pool.map`으로 TUNE seed에서 실행 → `grid.csv`
2. **선택**: 패턴·정책군별로 평균 총 시간이 최소인 설정을 고릅니다. 고른 값이 그리드 양 끝이거나 가장 강한 행동이면 `warnings`에 추가합니다.
3. **재평가**: 고른 설정을 EVAL seed에서 다시 실행합니다 → `eval_episodes.csv`(에피소드별, RL과 짝지은 비교용), `summary.csv/md`, `best.json`(커밋 해시·seed·그리드·경고 등 메타데이터 포함)

`--env-json`으로 환경을 바꾸면 그 설정 전용 베이스라인을 `--tag` 폴더에 만듭니다(ablation용).

<details><summary>원문 <code>main</code> — [baselines/tune.py:110](baselines/tune.py#L110-L214) (105줄)</summary>

```python
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", nargs="+", default=["static", "moving", "burst"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--quick", action="store_true", help="거친 그리드 + 적은 seed (동작 확인용)")
    ap.add_argument("--env-json", default="{}", help="환경 설정 덮어쓰기 (JSON)")
    ap.add_argument("--tag", default="default", help="결과 하위 폴더 이름")
    ap.add_argument("--out", default="results/baselines")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):           # Windows cp949 콘솔에서 한글/기호 출력
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    env_overrides = json.loads(args.env_json)
    tune_seeds = TUNE_SEEDS[:5] if args.quick else TUNE_SEEDS
    eval_seeds = EVAL_SEEDS[:10] if args.quick else EVAL_SEEDS
    tag = args.tag + ("_quick" if args.quick else "")
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)

    probe = make_env(args.patterns[0], **env_overrides)
    grid = build_grid(probe.action_space.n, args.quick)
    print(f"[tune] patterns={args.patterns} configs/pattern={len(grid)} "
          f"tune_seeds={len(tune_seeds)} eval_seeds={len(eval_seeds)} workers={args.workers}")
    print(f"[tune] actions={probe.actions} env_overrides={env_overrides}")

    # ---------------------------------------------------------------- 1. 그리드 서치
    t0 = time.perf_counter()
    jobs = [(p, fam, prm, env_overrides, tune_seeds) for p in args.patterns for fam, prm in grid]
    results = run_jobs(jobs, args.workers)
    print(f"[tune] grid search {time.perf_counter() - t0:.1f}s")

    grid_rows = []
    for pattern, family, params, eps in results:
        row = {"pattern": pattern, "family": family, "params": params_str(params),
               "period": params.get("period", ""), "threshold": params.get("threshold", ""),
               "action": params.get("action", 0)}
        row.update(summarize(eps))
        grid_rows.append(row)
    write_csv(out / "grid.csv", grid_rows)

    # ---------------------------------------------------------------- 2. 최적값 선택
    best, warnings = {}, []
    for pattern in args.patterns:
        best[pattern] = {}
        for family in FAMILIES:
            cands = [(r, prm) for (p, fam, prm, _), r in zip(results, grid_rows)
                     if p == pattern and fam == family]
            row, prm = min(cands, key=lambda c: c[0]["total_time"])
            best[pattern][family] = {"params": prm, "tune_total_time": row["total_time"],
                                     "tune_efficiency": row["efficiency"]}
            key = GRID_KEY.get(family)
            if key:
                values = sorted({c[1][key] for c in cands})
                if prm[key] in (values[0], values[-1]):
                    warnings.append(f"{pattern}/{family}: {key}={prm[key]} 이 그리드 경계 "
                                    f"[{values[0]}, {values[-1]}] 에 있음")
                if prm["action"] == probe.action_space.n - 1:
                    warnings.append(f"{pattern}/{family}: 가장 강한 행동(a={prm['action']}, "
                                    f"{probe.actions[prm['action']]})이 최적 -> 더 강한 행동 후보 검토")

    # ---------------------------------------------------------------- 3. 평가 seed 재평가
    t0 = time.perf_counter()
    jobs = [(p, fam, best[p][fam]["params"], env_overrides, eval_seeds)
            for p in args.patterns for fam in FAMILIES]
    eval_results = run_jobs(jobs, args.workers)
    print(f"[tune] evaluation {time.perf_counter() - t0:.1f}s")

    ep_rows, sum_rows = [], []
    for pattern, family, params, eps in eval_results:
        for e in eps:
            ep_rows.append({"pattern": pattern, "policy": family, "params": params_str(params), **e})
        s = summarize(eps)
        best[pattern][family]["eval"] = s
        sum_rows.append({"pattern": pattern, "policy": family, "params": params_str(params), **s})
    write_csv(out / "eval_episodes.csv", ep_rows)
    write_csv(out / "summary.csv", sum_rows)

    # 이상치(하한): 같은 평가 에피소드의 ideal_time 합. 어떤 정책이든 같은 값이어야 함.
    ideal = {}
    for pattern in args.patterns:
        vals = [e["ideal_time"] for p, fam, _, eps in eval_results if p == pattern and fam == "none"
                for e in eps]
        ideal[pattern] = float(np.mean(vals))

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "env_overrides": env_overrides,
        "actions": probe.actions,
        "tune_seeds": tune_seeds,
        "eval_seeds": eval_seeds,
        "grid": {"periods": QUICK_PERIODS if args.quick else PERIODS,
                 "thresholds": QUICK_THRESHOLDS if args.quick else THRESHOLDS},
        "ideal_time": ideal,
        "boundary_warnings": warnings,
        "best": best,
    }
    (out / "best.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    md = summary_markdown(sum_rows, ideal, len(eval_seeds))
    (out / "summary.md").write_text(md, encoding="utf-8")

    print("\n" + md)
    for w in warnings:
        print("[경고]", w)
    print(f"[tune] 결과 저장: {out}")
```

</details>

<details><summary>원문 <code>write_csv</code> — [baselines/tune.py:232](baselines/tune.py#L232-L239) (8줄)</summary>

```python
def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))   # 모든 행의 열 합집합 (순서 유지)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
```

</details>

---

### C6. seed 규약과 통계 — `experiments/seeds.py`, `analysis/stats.py`

<details><summary>원문 <code>train_env_seed</code> — [experiments/seeds.py:16](experiments/seeds.py#L16-L18) (3줄)</summary>

```python
def train_env_seed(run_seed: int, episode: int) -> int:
    """학습용 환경 seed. run 끼리, 그리고 TUNE/EVAL 과 겹치지 않는다."""
    return TRAIN_SEED_BASE + run_seed * 1_000_000 + episode
```

</details>

- `t_crit_95(df)`: 95% 양측 t 임계값입니다. df 1–30은 표, 40/60/120은 보간, 그보다 크면 1.96을 씁니다. scipy를 쓰지 않으려고 표로 둡니다.
- `mean_ci(x)`: `(평균, t·s/√n)`을 반환합니다. 표본이 1개면 반폭은 nan입니다.

<details><summary>원문 <code>mean_ci</code> — [analysis/stats.py:29](analysis/stats.py#L29-L39) (11줄)</summary>

```python
def mean_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """(평균, 95% 신뢰구간 반폭). 표본이 1개면 반폭은 nan."""
    if conf != 0.95:
        raise NotImplementedError("95% 만 지원")
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, math.nan
    half = t_crit_95(n - 1) * float(x.std(ddof=1)) / math.sqrt(n)
    return m, half
```

</details>

---

### C7. DQN — `agents/dqn.py`

#### 네트워크
- `QNet`: obs → 128 → 128 → |A| (ReLU)
- `DuelingQNet`: 공통층 다음 가치 V(s)와 어드밴티지 A(s,a) 두 갈래로 나누고, `Q = V + A − mean_a A`로 합칩니다. 평균을 빼는 이유는 V와 A를 하나로 정하기(식별성) 위해서입니다.

<details><summary>원문 <code>DuelingQNet.forward</code> — [agents/dqn.py:71](agents/dqn.py#L71-L75) (5줄)</summary>

```python
def forward(self, x):
    x = F.relu(self.fc1(x))
    v = self.value(F.relu(self.fc_value(x)))
    a = self.adv(F.relu(self.fc_adv(x)))
    return v + a - a.mean(dim=1, keepdim=True)
```

</details>

#### `ReplayBuffer`
numpy 고정 배열 5개(`s, a, r, s2, done`)와 원형 포인터 `ptr`로 구성됩니다. 가득 차면 오래된 것부터 덮어씁니다. `done`은 **terminated만** 저장하고, 시간 제한으로 끝난 경우는 0이라 bootstrap합니다. `sample(n)`은 중복을 허용하는 균등 추출입니다.

<details><summary>원문 <code>ReplayBuffer.put</code> — [agents/dqn.py:91](agents/dqn.py#L91-L95) (5줄)</summary>

```python
def put(self, s, a, r, s2, terminated: bool):
    i = self.ptr
    self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, float(terminated)
    self.ptr = (self.ptr + 1) % self.capacity
    self.size = min(self.size + 1, self.capacity)
```

</details>

<details><summary>원문 <code>ReplayBuffer.sample</code> — [agents/dqn.py:97](agents/dqn.py#L97-L101) (5줄)</summary>

```python
def sample(self, n: int):
    idx = self.rng.integers(0, self.size, size=n)
    return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]),
            torch.from_numpy(self.r[idx]), torch.from_numpy(self.s2[idx]),
            torch.from_numpy(self.done[idx]))
```

</details>

#### `dqn_targets(q_target_next, r, done, gamma, q_online_next=None)`
TD 타깃 `y = r + γ(1 − done)·Q_target(s', a*)`를 계산합니다.
- 표준 DQN: `a* = argmax Q_target(s')`
- Double DQN: `a* = argmax Q_online(s')`. 행동을 고르는 네트워크와 평가하는 네트워크를 나눠 과대평가를 줄입니다.

<details><summary>원문 <code>dqn_targets</code> — [agents/dqn.py:108](agents/dqn.py#L108-L120) (13줄)</summary>

```python
def dqn_targets(q_target_next: torch.Tensor, r: torch.Tensor, done: torch.Tensor, gamma: float,
                q_online_next: torch.Tensor | None = None) -> torch.Tensor:
    """TD 타깃 y = r + gamma * (1 - done) * Q_target(s', a*).

    q_online_next 가 주어지면 Double DQN: a* = argmax_a Q_online(s', a),
    아니면 표준 DQN: a* = argmax_a Q_target(s', a).
    """
    if q_online_next is None:
        next_v = q_target_next.max(dim=1).values
    else:
        a_star = q_online_next.argmax(dim=1, keepdim=True)
        next_v = q_target_next.gather(1, a_star).squeeze(1)
    return r + gamma * (1.0 - done) * next_v
```

</details>

#### `DQNAgent`
| 속성 / 메서드 | 의미 |
|---|---|
| `q`, `q_target` | 온라인 / 타깃 네트워크 |
| `epsilon(step)` | `eps_frac·total_steps` 스텝 동안 `eps_start → eps_end` 선형 감소, 이후 고정 |
| `greedy(obs)` / `act(obs, eps)` | argmax / ε-greedy (탐색 난수는 에이전트 rng) |
| `update()` | 미니배치 1회: `Q(s,a)` vs 타깃의 Huber loss → 역전파 → grad clip → Adam |
| `sync_target()` | 타깃 hard copy |
| `save` / `load` | state_dict + 설정 + 차원 저장, 불러올 때 같은 구조로 재생성 |

<details><summary>원문 <code>DQNAgent.update</code> — [agents/dqn.py:152](agents/dqn.py#L152-L166) (15줄)</summary>

```python
def update(self) -> float:
    c = self.cfg
    s, a, r, s2, done = self.buffer.sample(c.batch_size)
    q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        q_t_next = self.q_target(s2)
        q_o_next = self.q(s2) if c.double else None
        y = dqn_targets(q_t_next, r, done, c.gamma, q_o_next)
    loss = F.smooth_l1_loss(q_sa, y)
    self.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(self.q.parameters(), c.grad_clip)
    self.optimizer.step()
    self.n_updates += 1
    return float(loss.item())
```

</details>

#### `train(env, cfg, run_seed, env_seed_fn, on_episode, on_eval, eval_interval)`
스텝 단위 루프입니다.
1. ε-greedy로 행동 → `env.step` → 버퍼에 `(s, a, r·reward_scale, s', terminated)` 저장
2. `step ≥ learning_starts`이고 `train_freq`마다 `update()`를 `gradient_steps`회
3. `target_update`마다 타깃 동기화
4. 에피소드가 끝나면 학습 로그 콜백 호출 → 다음 에피소드 seed로 reset
5. `eval_interval`마다 평가 콜백(VALID 학습 곡선)

학습 환경 seed는 `env_seed_fn(episode)`로 받습니다. 평가 seed와 겹치지 않게 하기 위해서입니다.

<details><summary>원문 <code>train</code> — [agents/dqn.py:200](agents/dqn.py#L200-L240) (41줄)</summary>

```python
def train(env, cfg: DQNConfig, run_seed: int, env_seed_fn, on_episode=None, on_eval=None,
          eval_interval: int = 10_000):
    """DQN 학습 루프.

    env_seed_fn(episode) -> 학습 에피소드의 환경 seed
    on_episode(dict)     : 에피소드 종료마다 호출 (학습 로그)
    on_eval(step, agent) : eval_interval 스텝마다 호출 (학습 곡선용 평가)
    """
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg, seed=run_seed)
    episode = 0
    obs, _ = env.reset(seed=env_seed_fn(episode))
    ep_ret, ep_time, ep_ideal, losses = 0.0, 0.0, 0.0, []
    for step in range(1, cfg.total_steps + 1):
        eps = agent.epsilon(step)
        a = agent.act(obs, eps)
        obs2, r, terminated, truncated, info = env.step(a)
        agent.buffer.put(obs, a, r * cfg.reward_scale, obs2, terminated)
        obs = obs2
        ep_ret += r
        ep_time += info["step_time"]
        ep_ideal += info["ideal_time"]

        if step >= cfg.learning_starts and step % cfg.train_freq == 0:
            for _ in range(cfg.gradient_steps):
                losses.append(agent.update())
        if step % cfg.target_update == 0:
            agent.sync_target()

        if terminated or truncated:
            if on_episode:
                on_episode({"step": step, "episode": episode, "return": ep_ret,
                            "total_time": ep_time, "efficiency": ep_ideal / ep_time,
                            "epsilon": eps,
                            "loss": float(np.mean(losses)) if losses else float("nan")})
            episode += 1
            obs, _ = env.reset(seed=env_seed_fn(episode))
            ep_ret, ep_time, ep_ideal, losses = 0.0, 0.0, 0.0, []

        if on_eval and step % eval_interval == 0:
            on_eval(step, agent)
    return agent
```

</details>

---

### C8. PPO — `agents/ppo.py`

#### `mlp`, `ActorCritic`
- `mlp`: Linear-tanh-Linear-tanh-Linear 구조이고, 직교 초기화를 씁니다. 은닉층 gain은 √2, 출력층 gain은 인자로 받습니다.
- `ActorCritic`: 정책 `pi_net`(출력 gain 0.01이라 초기 정책이 거의 균등)과 가치 `v_net`(gain 1)을 **분리**합니다. `dist(x)`는 logits로 만든 `Categorical`을 반환합니다.

<details><summary>원문 <code>mlp</code> — [agents/ppo.py:44](agents/ppo.py#L44-L50) (7줄)</summary>

```python
def mlp(inp: int, out: int, hidden: int, out_gain: float) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, out))
    for i, layer in enumerate(l for l in net if isinstance(l, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=out_gain if i == 2 else np.sqrt(2))
        nn.init.zeros_(layer.bias)
    return net
```

</details>

#### `compute_gae(rewards, values, next_values, dones, gamma, lam)`
뒤에서부터 계산합니다.
- `δ_t = r_t + γ·V(s_{t+1})·(1 − done_t) − V(s_t)`
- `Â_t = δ_t + γλ(1 − done_t)·Â_{t+1}`
- 반환 `returns = Â + V`(λ-return)는 가치 함수의 타깃입니다.

`done_t = 1`이면 에피소드 경계라 다음 에피소드 값이 섞이지 않습니다. 시간 제한으로 잘린 경우의 bootstrap은 호출 전에 보상에 `γV(s_last)`로 미리 더해 둡니다.

<details><summary>원문 <code>compute_gae</code> — [agents/ppo.py:66](agents/ppo.py#L66-L81) (16줄)</summary>

```python
def compute_gae(rewards, values, next_values, dones, gamma: float, lam: float):
    """GAE(λ).  dones[t]=1 이면 t 가 에피소드의 마지막 스텝 (t+1 로 이어지지 않음).

    next_values[t] = V(s_{t+1}). 에피소드 경계에서는 (1 - done) 으로 끊긴다.
    잘린(truncated) 스텝의 bootstrap 은 호출 전에 rewards 에 gamma * V(s_last) 로 더해 둔다.
    반환: (advantages, returns = advantages + values)
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values
```

</details>

#### `PPOAgent`
- `step(obs)`: 정책에서 행동을 샘플링하고 `(a, log π(a|s), V(s))`를 반환합니다. 이 log π가 ratio의 분모(π_old)가 됩니다.
- `update(batch)`: `n_epochs` × 미니배치마다 다음을 계산합니다.
  - `ratio = exp(log π − log π_old)`
  - 미니배치 단위로 정규화한 어드밴티지 `Â`
  - `L_pi = −mean(min(ratio·Â, clip(ratio, 1±ε)·Â))`
  - `L_v = MSE(V, returns)`
  - `loss = L_pi + vf_coef·L_v − ent_coef·H`
  - 진단 통계: `approx_kl = mean((ratio − 1) − log ratio)`, `clip_frac`

<details><summary>원문 <code>PPOAgent.update</code> — [agents/ppo.py:111](agents/ppo.py#L111-L145) (35줄)</summary>

```python
def update(self, batch: dict) -> dict:
    c = self.cfg
    s = torch.as_tensor(batch["obs"])
    a = torch.as_tensor(batch["actions"])
    old_logp = torch.as_tensor(batch["logp"])
    adv_all = torch.as_tensor(batch["adv"])
    ret = torch.as_tensor(batch["returns"])
    n = len(a)
    stats = {"pi_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
    for _ in range(c.n_epochs):
        perm = self.rng.permutation(n)
        for start in range(0, n, c.minibatch_size):
            idx = torch.as_tensor(perm[start:start + c.minibatch_size])
            d = self.ac.dist(s[idx])
            logp = d.log_prob(a[idx])
            ratio = torch.exp(logp - old_logp[idx])
            adv = adv_all[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pi_loss = -torch.min(ratio * adv,
                                 torch.clamp(ratio, 1 - c.clip_eps, 1 + c.clip_eps) * adv).mean()
            v_loss = F.mse_loss(self.ac.value(s[idx]), ret[idx])
            ent = d.entropy().mean()
            loss = pi_loss + c.vf_coef * v_loss - c.ent_coef * ent
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
            self.optimizer.step()
            with torch.no_grad():
                stats["pi_loss"].append(pi_loss.item())
                stats["v_loss"].append(v_loss.item())
                stats["entropy"].append(ent.item())
                stats["approx_kl"].append(((ratio - 1) - torch.log(ratio)).mean().item())
                stats["clip_frac"].append(((ratio - 1).abs() > c.clip_eps).float().mean().item())
    self.n_updates += 1
    return {k: float(np.mean(v)) for k, v in stats.items()}
```

</details>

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

<details><summary>원문 <code>train</code> — [agents/ppo.py:173](agents/ppo.py#L173-L228) (56줄)</summary>

```python
def train(env, cfg: PPOConfig, run_seed: int, env_seed_fn, on_episode=None, on_eval=None,
          eval_interval: int = 10_000):
    """PPO 학습 루프. 인터페이스는 agents.dqn.train 과 같다."""
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n
    agent = PPOAgent(obs_dim, n_act, cfg, seed=run_seed)
    N = cfg.n_steps
    buf = {"obs": np.zeros((N, obs_dim), np.float32), "actions": np.zeros(N, np.int64),
           "logp": np.zeros(N, np.float32), "values": np.zeros(N, np.float32),
           "next_values": np.zeros(N, np.float32), "rewards": np.zeros(N, np.float32),
           "dones": np.zeros(N, np.float32)}
    n_rollouts = max(1, cfg.total_steps // N)
    episode = 0
    obs, _ = env.reset(seed=env_seed_fn(episode))
    ep_ret, ep_time, ep_ideal = 0.0, 0.0, 0.0
    upd = {}
    step = 0
    for it in range(n_rollouts):
        if cfg.lr_anneal:
            for g in agent.optimizer.param_groups:
                g["lr"] = cfg.lr * (1.0 - it / n_rollouts)
        for t in range(N):
            a, logp, v = agent.step(obs)
            obs2, r, terminated, truncated, info = env.step(a)
            step += 1
            r_s = r * cfg.reward_scale
            buf["obs"][t], buf["actions"][t], buf["logp"][t], buf["values"][t] = obs, a, logp, v
            ep_ret += r
            ep_time += info["step_time"]
            ep_ideal += info["ideal_time"]
            if terminated or truncated:
                if truncated and not terminated:
                    r_s += cfg.gamma * agent.value(obs2)      # 잘린 에피소드 bootstrap
                buf["dones"][t] = 1.0
                buf["next_values"][t] = 0.0
                if on_episode:
                    on_episode({"step": step, "episode": episode, "return": ep_ret,
                                "total_time": ep_time, "efficiency": ep_ideal / ep_time, **upd})
                episode += 1
                obs, _ = env.reset(seed=env_seed_fn(episode))
                ep_ret, ep_time, ep_ideal = 0.0, 0.0, 0.0
            else:
                buf["dones"][t] = 0.0
                obs = obs2
                buf["next_values"][t] = np.nan          # 아래에서 다음 스텝의 V 로 채움
            buf["rewards"][t] = r_s
            if on_eval and step % eval_interval == 0:
                on_eval(step, agent)
        # 이어지는 스텝의 next_value = 다음 칸의 value, 롤아웃 마지막은 현재 obs 의 V
        cont = buf["dones"] == 0
        nv = np.append(buf["values"][1:], agent.value(obs))
        buf["next_values"][cont] = nv[cont]
        adv, ret = compute_gae(buf["rewards"], buf["values"], buf["next_values"], buf["dones"],
                               cfg.gamma, cfg.gae_lambda)
        upd = agent.update({"obs": buf["obs"], "actions": buf["actions"], "logp": buf["logp"],
                            "adv": adv, "returns": ret})
    return agent
```

</details>

---

### C9. 학습 실행기 — `experiments/train.py`

- `METRIC_NEUTRAL_KEYS = {"reward_mode"}`: 바꿔도 평가 지표에 영향이 없는 환경 설정입니다. 이 설정만 바꾼 실험은 기본 베이스라인과 그대로 비교합니다.
- `evaluate_policy(env, policy, seeds)`: `run_episode`를 seed마다 호출하고, 행동 히스토그램을 문자열로 바꿔 CSV에 저장할 수 있게 합니다.
- `run_one(job)`: run seed 하나를 끝까지 처리하는 워커입니다(B3-(3) 참고). `torch.set_num_threads(1)`로 병렬 run 사이의 CPU 경합을 막습니다.
- `load_baseline(path, pattern)`: 휴리스틱 `eval_episodes.csv`를 `{정책: {seed: 총 시간}}` 형태로 읽습니다.
- `main()`: 병렬 실행 → run별 요약 → (지표가 같은 설정이면) 같은 EVAL 에피소드에서 짝지은 총 시간 차이(RL − 휴리스틱)를 run별로, 그리고 run 평균 ± CI로 출력합니다.

<details><summary>원문 <code>run_one</code> — [experiments/train.py:51](experiments/train.py#L51-L108) (58줄)</summary>

```python
def run_one(job):
    algo, pattern, run_seed, steps, env_overrides, algo_overrides, out_root, eval_interval = job
    import torch
    torch.set_num_threads(1)               # 병렬 run 끼리 CPU 경합 방지

    out = Path(out_root) / f"{algo}_{pattern}" / f"seed{run_seed}"
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(pattern, **env_overrides)
    valid_env = make_env(pattern, **env_overrides)

    if algo == "dqn":
        from agents.dqn import DQNConfig, GreedyPolicy, train
        cfg = DQNConfig(total_steps=steps, **algo_overrides)
    elif algo == "ppo":
        from agents.ppo import GreedyPolicy, PPOConfig, train
        cfg = PPOConfig(total_steps=steps, **algo_overrides)
    else:
        raise ValueError(algo)

    (out / "config.json").write_text(json.dumps({
        "algo": algo, "pattern": pattern, "run_seed": run_seed,
        "algo_config": cfg.to_dict(), "env_overrides": env_overrides,
        "actions": env.actions, "features": env.cfg.features,
        "git_commit": git_commit(), "created": datetime.now().isoformat(timespec="seconds"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    train_rows, valid_rows = [], []

    def on_eval(step, agent):
        eps = evaluate_policy(valid_env, GreedyPolicy(agent), VALID_SEEDS)
        eff = [e["efficiency"] for e in eps]
        m, h = mean_ci(eff)
        hist = np.sum([list(map(int, e["action_hist"].split())) for e in eps], axis=0)
        valid_rows.append({"step": step, "efficiency": m, "efficiency_ci": h,
                           "total_time": float(np.mean([e["total_time"] for e in eps])),
                           "rebalance_frac": float(np.mean([e["rebalance_frac"] for e in eps])),
                           "action_dist": " ".join(f"{x / hist.sum():.2f}" for x in hist)})

    t0 = time.perf_counter()
    agent = train(env, cfg, run_seed, lambda ep: train_env_seed(run_seed, ep),
                  on_episode=train_rows.append, on_eval=on_eval, eval_interval=eval_interval)
    train_sec = time.perf_counter() - t0

    eval_eps = evaluate_policy(make_env(pattern, **env_overrides), GreedyPolicy(agent), EVAL_SEEDS)
    for e in eval_eps:
        e.update({"pattern": pattern, "policy": algo, "run_seed": run_seed})
    agent.save(out / "model.pt", extra={"pattern": pattern, "env_overrides": env_overrides})
    write_csv(out / "train_log.csv", train_rows)
    write_csv(out / "valid_log.csv", valid_rows)
    write_csv(out / "eval_episodes.csv", eval_eps)

    eff_m, eff_h = mean_ci([e["efficiency"] for e in eval_eps])
    tt_m, tt_h = mean_ci([e["total_time"] for e in eval_eps])
    final = {"efficiency": eff_m, "efficiency_ci": eff_h, "total_time": tt_m, "total_time_ci": tt_h,
             "rebalance_frac": float(np.mean([e["rebalance_frac"] for e in eval_eps])),
             "train_seconds": train_sec, "steps": steps}
    (out / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return run_seed, final, [e["total_time"] for e in eval_eps]
```

</details>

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

<details><summary>원문 <code>fit_threshold_rule</code> — [analysis/behavior.py:105](analysis/behavior.py#L105-L121) (17줄)</summary>

```python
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
```

</details>

<details><summary>원문 <code>trace_episode</code> — [analysis/behavior.py:80](analysis/behavior.py#L80-L101) (22줄)</summary>

```python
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
```

</details>

<details><summary>원문 <code>load_group</code> — [analysis/summarize_runs.py:28](analysis/summarize_runs.py#L28-L38) (11줄)</summary>

```python
def load_group(group_dir: Path):
    runs = []
    for d in sorted(group_dir.glob("seed*")):
        if not (d / "final.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        with open(d / "eval_episodes.csv", encoding="utf-8") as f:
            eps = {int(r["seed"]): float(r["total_time"]) for r in csv.DictReader(f)}
        runs.append({"cfg": cfg, "final": json.loads((d / "final.json").read_text(encoding="utf-8")),
                     "eval": eps})
    return runs
```

</details>

<details><summary>원문 <code>load_curves</code> — [analysis/plot_learning.py:40](analysis/plot_learning.py#L40-L50) (11줄)</summary>

```python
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
```

</details>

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
<!-- CODE-DOC:END -->
