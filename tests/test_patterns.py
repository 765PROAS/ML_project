"""부하 패턴 검증: 비음수/기본 부하, 패턴별 동작, seed 재현성."""
import numpy as np
import pytest

from envs.patterns import PATTERNS, make_pattern

H = W = 16


@pytest.mark.parametrize("name", list(PATTERNS))
def test_shape_and_lower_bound(name):
    pat = make_pattern(name, H, W)
    w = pat.reset(np.random.default_rng(0))
    for _ in range(100):
        assert w.shape == (H * W,)
        assert np.all(w >= pat.base - 1e-12)
        w = pat.step()


@pytest.mark.parametrize("name", list(PATTERNS))
def test_seed_reproducibility(name):
    def roll(seed):
        pat = make_pattern(name, H, W, noise=0.05)
        ws = [pat.reset(np.random.default_rng(seed))]
        ws += [pat.step() for _ in range(50)]
        return np.stack(ws)

    np.testing.assert_array_equal(roll(7), roll(7))
    assert not np.array_equal(roll(7), roll(8))


def test_static_is_constant():
    pat = make_pattern("static", H, W)
    w0 = pat.reset(np.random.default_rng(0))
    for _ in range(20):
        np.testing.assert_array_equal(pat.step(), w0)
    assert w0.max() > 3 * w0.mean()      # 실제로 핫스팟이 있음


def test_moving_hotspot_moves_and_stays_in_bounds():
    pat = make_pattern("moving", H, W, n_spots=1, speed=0.5)
    w0 = pat.reset(np.random.default_rng(0))
    peaks = []
    for _ in range(200):
        assert np.all((pat.pos >= 0) & (pat.pos <= H - 1))
        peaks.append(np.argmax(pat.step()))
    assert len(set(peaks)) > 10           # 피크 위치가 계속 변함
    # 총 작업량은 경계 근처에서 가우시안이 잘리는 만큼만 변함
    assert np.ptp([pat.step().sum() for _ in range(50)]) < 0.5 * w0.sum()


def test_burst_spawns_and_decays():
    pat = make_pattern("burst", H, W, p_burst=1.0, p_short=1.0, short_life=2.0, max_bursts=1)
    pat.reset(np.random.default_rng(0))
    assert len(pat.bursts) == 1
    amp0 = pat.bursts[0]["amp"]
    pat.step()
    assert pat.bursts[0]["amp"] == pytest.approx(amp0 * np.exp(-0.5))   # 지수 감쇠


def test_burst_long_vs_short_lifetimes():
    pat = make_pattern("burst", H, W, p_burst=0.0)
    pat.reset(np.random.default_rng(0))
    # 수동으로 수명이 다른 두 버스트를 넣고 비교
    pat.bursts = [{"center": np.array([3.0, 3.0]), "amp": 10.0, "decay": np.exp(-1 / 3)},
                  {"center": np.array([12.0, 12.0]), "amp": 10.0, "decay": np.exp(-1 / 40)}]
    for _ in range(20):
        pat.step()
    assert len(pat.bursts) == 1 and pat.bursts[0]["center"][0] == 12.0
