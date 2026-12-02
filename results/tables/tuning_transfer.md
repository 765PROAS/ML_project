# 튜닝 일반화 점검

튜닝 seed(0–19)로 고른 휴리스틱 설정을, 평가 seed(10000–10029)에서 그리드 전체를 직접 돌려 구한 **사후 최적**(평가 seed를 보고 고른 값, 실제 비교에는 쓸 수 없음)과 비교. 효율은 평가 에피소드 30개 평균. `python -m analysis.check_tuning_transfer`로 생성.

**요약: 18가지 중 12가지에서 고른 설정 = 사후 최적. 최대 효율 차이 0.0041.**

| 설정 | 패턴 | 휴리스틱 | 튜닝으로 고른 설정 | 효율 | 사후 최적 설정 | 효율 | 차이 | 평가 seed 순위 |
|---|---|---|---|---|---|---|---|---|
| default | static | 주기 | period=10, action=3 | 0.8842 | period=10, action=3 | 0.8842 | 0.0000 | 1 / 54 |
| default | static | 임계값 | threshold=0.01, action=3 | 0.9479 | threshold=0.01, action=3 | 0.9479 | 0.0000 | 1 / 60 |
| default | moving | 주기 | period=3, action=3 | 0.6694 | period=3, action=3 | 0.6694 | 0.0000 | 1 / 54 |
| default | moving | 임계값 | threshold=0.25, action=3 | 0.6814 | threshold=0.25, action=3 | 0.6814 | 0.0000 | 1 / 60 |
| default | burst | 주기 | period=4, action=3 | 0.6274 | period=3, action=3 | 0.6315 | 0.0041 | 2 / 54 |
| default | burst | 임계값 | threshold=0.25, action=3 | 0.6889 | threshold=0.25, action=3 | 0.6889 | 0.0000 | 1 / 60 |
| cmig4 | moving | 주기 | period=3, action=3 | 0.5559 | period=4, action=3 | 0.5559 | 0.0000 | 2 / 54 |
| cmig4 | moving | 임계값 | threshold=0.3, action=3 | 0.5689 | threshold=0.3, action=3 | 0.5689 | 0.0000 | 1 / 60 |
| cmig4 | burst | 주기 | period=4, action=3 | 0.5089 | period=5, action=3 | 0.5108 | 0.0018 | 2 / 54 |
| cmig4 | burst | 임계값 | threshold=0.3, action=3 | 0.5252 | threshold=0.4, action=3 | 0.5265 | 0.0013 | 3 / 60 |
| cmig8 | moving | 주기 | period=4, action=3 | 0.4545 | period=4, action=3 | 0.4545 | 0.0000 | 1 / 54 |
| cmig8 | moving | 임계값 | threshold=0.3, action=3 | 0.4669 | threshold=0.3, action=3 | 0.4669 | 0.0000 | 1 / 60 |
| cmig8 | burst | 주기 | period=8, action=3 | 0.4248 | period=10, action=3 | 0.4259 | 0.0011 | 2 / 54 |
| cmig8 | burst | 임계값 | threshold=1.5, action=3 | 0.4183 | threshold=1.5, action=3 | 0.4183 | 0.0000 | 1 / 60 |
| cost_cfix0_citer02 | moving | 주기 | period=2, action=2 | 0.5865 | period=2, action=2 | 0.5865 | 0.0000 | 1 / 54 |
| cost_cfix0_citer02 | moving | 임계값 | threshold=0.3, action=2 | 0.6082 | threshold=0.3, action=2 | 0.6082 | 0.0000 | 1 / 60 |
| cost_cfix0_citer02 | burst | 주기 | period=2, action=2 | 0.5858 | period=2, action=2 | 0.5858 | 0.0000 | 1 / 54 |
| cost_cfix0_citer02 | burst | 임계값 | threshold=0.4, action=3 | 0.6286 | threshold=0.5, action=3 | 0.6299 | 0.0013 | 2 / 60 |
