# 본 실험 종합 결과

효율 = Σ 이상적 시간 / Σ 실제 시간 (↑). vs 임계값 = 같은 EVAL 에피소드의 총 시간 차이 / 임계값 총 시간 (음수면 임계값보다 빠름). 휴리스틱 CI 단위 = 에피소드 30개, RL CI 단위 = run seed 5개. 굵게 = 패턴별 최고 효율.

| 정책 | static 효율 | moving 효율 | burst 효율 | static vs 임계값 | moving vs 임계값 | burst vs 임계값 |
|---|---|---|---|---|---|---|
| 안 함 | 0.355 ± 0.023 | 0.355 ± 0.009 | 0.347 ± 0.009 | +176.0% ± 21.1% | +93.0% ± 6.0% | +99.9% ± 7.4% |
| 주기 | 0.884 ± 0.009 | 0.669 ± 0.004 | 0.627 ± 0.008 | +7.2% ± 0.7% | +1.8% ± 0.2% | +9.9% ± 1.0% |
| 임계값 | **0.948 ± 0.004** | **0.681 ± 0.004** | **0.689 ± 0.007** | 0 (기준) | 0 (기준) | 0 (기준) |
| DQN | 0.851 ± 0.009 | 0.671 ± 0.004 | 0.668 ± 0.011 | +11.5% ± 1.1% | +1.5% ± 0.6% | +3.1% ± 1.7% |
| PPO | 0.931 ± 0.003 | 0.681 ± 0.001 | 0.683 ± 0.003 | +1.8% ± 0.3% | +0.0% ± 0.1% | +0.9% ± 0.4% |

선택된 휴리스틱 파라미터 (TUNE_SEEDS 그리드 서치):

- 주기: static `period=10 action=3`, moving `period=3 action=3`, burst `period=4 action=3`
- 임계값: static `threshold=0.01 action=3`, moving `threshold=0.25 action=3`, burst `threshold=0.25 action=3`

RL 설정: DQN = 초과 보상 + γ 0.9, PPO = 초과 보상 + γ 0.99, 20만 스텝, 마지막 모델.

RL 실험 디렉터리: DQN/static `results/runs/main/dqn_static`, DQN/moving `results/runs/stab_excess_g090/dqn_moving`, DQN/burst `results/runs/main/dqn_burst`, PPO/static `results/runs/main/ppo_static`, PPO/moving `results/runs/ppo_excess_g099/ppo_moving`, PPO/burst `results/runs/main/ppo_burst`
