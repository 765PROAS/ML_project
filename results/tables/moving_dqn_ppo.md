| 태그 | 알고리즘 | 패턴 | run | 효율 (평균 ± 95% CI) | 최고 / 최저 run | vs 임계값 총 시간 | 설정 |
|---|---|---|---|---|---|---|---|
| dqn_v1 | dqn | moving | 5 | 0.645 ± 0.048 | 0.673 / 0.580 | +5.9% ± 8.4% | 기본값 |
| ppo_excess_g090 | ppo | moving | 5 | 0.675 ± 0.001 | 0.675 / 0.674 | +1.0% ± 0.1% | gamma=0.9, reward_mode=excess |
| ppo_excess_g099 | ppo | moving | 5 | 0.681 ± 0.001 | 0.682 / 0.681 | +0.0% ± 0.1% | reward_mode=excess |
| stab_excess_g090 | dqn | moving | 5 | 0.671 ± 0.004 | 0.675 / 0.669 | +1.5% ± 0.6% | gamma=0.9, reward_mode=excess |
| stab_excess_g095 | dqn | moving | 5 | 0.667 ± 0.013 | 0.678 / 0.654 | +2.2% ± 2.0% | gamma=0.95, reward_mode=excess |
| stab_excess_g099 | dqn | moving | 5 | 0.661 ± 0.018 | 0.674 / 0.646 | +3.1% ± 2.8% | reward_mode=excess |
| stab_time_g095 | dqn | moving | 5 | 0.663 ± 0.007 | 0.668 / 0.654 | +2.8% ± 1.1% | gamma=0.95, reward_mode=time |
