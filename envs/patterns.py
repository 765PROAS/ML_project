"""셀 격자 위의 시간 가변 부하 패턴 3종.

모든 패턴은 같은 인터페이스를 가진다:
    pattern.reset(rng)  -> w0  (C,) 초기 셀별 작업량
    pattern.step()      -> w   (C,) 다음 스텝의 셀별 작업량

패턴은 셀 좌표(도메인 위치)에서 정의되며, 어느 PE가 그 셀을 계산하는지(M)와는 무관하다.
w는 항상 base(기본 부하, > 0) 이상이다.
"""
from __future__ import annotations

import numpy as np


def _gaussian(cell_H: int, cell_W: int, ci: float, cj: float, sigma: float) -> np.ndarray:
    ii, jj = np.mgrid[0:cell_H, 0:cell_W]
    return np.exp(-((ii - ci) ** 2 + (jj - cj) ** 2) / (2.0 * sigma ** 2))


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


PATTERNS = {cls.name: cls for cls in (StaticHotspot, MovingHotspot, RandomBurst)}


def make_pattern(name: str, cell_H: int, cell_W: int, **kwargs) -> LoadPattern:
    if name not in PATTERNS:
        raise ValueError(f"알 수 없는 패턴: {name} (가능: {list(PATTERNS)})")
    return PATTERNS[name](cell_H, cell_W, **kwargs)
