"""실험 전체에서 공유하는 seed 규약. 용도별 범위가 겹치지 않게 분리한다.

- TUNE_SEEDS : 휴리스틱 그리드 서치 (파라미터 선택용)
- EVAL_SEEDS : 최종 평가. 휴리스틱과 RL 모두 **같은** 에피소드 seed로 평가 -> 짝지은 비교 가능
- VALID_SEEDS: RL 학습 중 주기적 평가(학습 곡선)용. EVAL 과 분리해 평가 seed 누출 방지
- TRAIN_SEED_BASE : RL 학습 중 환경 seed 시작점 (학습 run seed 마다 오프셋)
- RUN_SEEDS  : RL 학습 run 의 seed (신경망 초기화·탐색 난수). 신뢰구간 계산 단위
"""
TUNE_SEEDS = list(range(0, 20))
EVAL_SEEDS = list(range(10_000, 10_030))
VALID_SEEDS = list(range(20_000, 20_010))
TRAIN_SEED_BASE = 100_000
RUN_SEEDS = [0, 1, 2, 3, 4]


def train_env_seed(run_seed: int, episode: int) -> int:
    """학습용 환경 seed. run 끼리, 그리고 TUNE/EVAL 과 겹치지 않는다."""
    return TRAIN_SEED_BASE + run_seed * 1_000_000 + episode
