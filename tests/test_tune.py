"""튜닝 유틸리티와 통계 함수 검증."""
import math

import numpy as np
import pytest

from analysis.stats import mean_ci, t_crit_95
from baselines.heuristics import NoRebalance, Periodic, Threshold, run_episode
from baselines.tune import _job, build_grid, make_policy
from envs import make_env
from experiments.seeds import EVAL_SEEDS, TUNE_SEEDS, VALID_SEEDS, train_env_seed


def test_seed_sets_disjoint():
    train = {train_env_seed(r, e) for r in range(5) for e in range(5000)}
    groups = [set(TUNE_SEEDS), set(EVAL_SEEDS), set(VALID_SEEDS), train]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            assert not groups[i] & groups[j]


def test_t_crit_known_values():
    assert t_crit_95(1) == pytest.approx(12.706)
    assert t_crit_95(4) == pytest.approx(2.776)     # seed 5개
    assert t_crit_95(29) == pytest.approx(2.045)    # 평가 에피소드 30개
    assert t_crit_95(10_000) == pytest.approx(1.96)


def test_mean_ci():
    m, h = mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0
    assert h == pytest.approx(2.776 * np.std([1, 2, 3, 4, 5], ddof=1) / math.sqrt(5))
    assert math.isnan(mean_ci([1.0])[1])


def test_build_grid_and_policies():
    grid = build_grid(n_actions=4, quick=True)
    fams = [f for f, _ in grid]
    assert fams.count("none") == 1
    assert fams.count("periodic") == fams.count("threshold") == 7 * 3
    assert isinstance(make_policy("none", {}), NoRebalance)
    assert isinstance(make_policy("periodic", {"period": 3, "action": 2}), Periodic)
    assert isinstance(make_policy("threshold", {"threshold": 0.1, "action": 1}), Threshold)


def test_periodic_fires_on_schedule():
    env = make_env("static", episode_len=10)
    m = run_episode(env, Periodic(4, 2), seed=0)
    assert m["action_hist"] == [7, 0, 3, 0]          # t = 0, 4, 8


def test_job_matches_direct_run():
    _, _, _, eps = _job(("moving", "threshold", {"threshold": 0.3, "action": 3}, {}, [5, 6]))
    direct = run_episode(make_env("moving"), Threshold(0.3, 3), seed=5)
    assert eps[0]["total_time"] == pytest.approx(direct["total_time"])
    assert [e["seed"] for e in eps] == [5, 6]
