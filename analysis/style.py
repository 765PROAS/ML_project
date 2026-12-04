"""모든 그래프가 공유하는 색·글꼴·축 스타일.

색은 **개체(정책)에 고정**한다: 어떤 그래프에서든 DQN = 파랑, PPO = 주황, 임계값 = 청록, 주기 = 노랑, 안 함 = 분홍.
같은 알고리즘의 변형(γ, 보상 방식)은 색을 바꾸지 않고 **선 모양**(또는 같은 색의 진하기)으로 구분한다.

팔레트: dataviz 기본 범주형 팔레트(라이트 모드). 그래프에서 실제로 나란히 놓이는 순서로
validate_palette.js 검증을 통과한 조합만 쓴다 (2026-12-04 확인):
  막대    안 함, 주기, 임계값, DQN, PPO   -> ALL CHECKS PASS
  선      DQN, PPO, 임계값, 주기           -> ALL CHECKS PASS
  단계색  BLUE_RAMP (연→진, 서수)          -> ALL CHECKS PASS (--ordinal)
청록·노랑·분홍·주황은 배경 대비 3:1 미만(WARN)이라 범례와 직접 라벨을 항상 함께 쓴다.
노랑(임계값 이전 색)과 주황(PPO)은 정상 시각에서도 구분이 어려워(ΔE 13.7) 이전 색 배정을 바꿨다.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

COLORS = {
    "DQN": "#257de0",       # 파랑
    "PPO": "#f47230",       # 주황
    "임계값": "#00b894",     # 청록
    "주기": "#f2a600",       # 노랑
    "안 함": "#ee7fac",      # 분홍
}
POLICY_ORDER = ("안 함", "주기", "임계값", "DQN", "PPO")
BASELINE_COLORS = {"threshold": COLORS["임계값"], "periodic": COLORS["주기"], "none": COLORS["안 함"]}
# 서수(약 → 강) 단계색: 파랑 계열 한 가지 색조
BLUE_RAMP = ("#86b6ef", "#3987e5", "#184f95")
# 같은 색을 쓰는 변형을 구분하는 선 모양
DASHES = ("-", "--", ":", "-.")

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#fcfcfb"


def color_for(label: str, fallback_index: int = 0) -> str:
    """라벨 앞부분으로 개체 색을 찾는다 ("PPO, γ=0.99" -> PPO 색). 못 찾으면 단계색."""
    for key, c in COLORS.items():
        if label.startswith(key):
            return c
    return BLUE_RAMP[fallback_index % len(BLUE_RAMP)]


def assign_styles(labels, colors=None):
    """라벨별 (색, 선 모양). 같은 색이 여러 번 나오면 두 번째부터 다른 선 모양."""
    out, seen = [], {}
    for i, lab in enumerate(labels):
        c = colors[i] if colors else color_for(lab, i)
        k = seen.get(c, 0)
        seen[c] = k + 1
        out.append((c, DASHES[k % len(DASHES)]))
    return out


def korean_font() -> str:
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if name in have:
            return name
    return "DejaVu Sans"


def setup():
    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False})


def style_axes(ax, grid_axis: str = "y"):
    ax.set_facecolor(SURFACE)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
