"""그래프 색 규칙 검증: 개체별 고정 색, 같은 색의 변형은 선 모양으로 구분."""
from analysis.style import BLUE_RAMP, COLORS, DASHES, assign_styles, color_for


def test_entity_colors_fixed_by_label_prefix():
    assert color_for("DQN, γ=0.9") == COLORS["DQN"]
    assert color_for("PPO") == COLORS["PPO"]
    assert color_for("임계값") == COLORS["임계값"]
    assert color_for("시간 보상, γ=0.99", 1) == BLUE_RAMP[1]       # 개체 없음 -> 단계색


def test_entity_colors_are_distinct():
    assert len(set(COLORS.values())) == len(COLORS)


def test_same_color_variants_get_different_dashes():
    styles = assign_styles(["DQN, γ=0.9", "PPO, γ=0.99", "PPO, γ=0.9"])
    assert styles[0] == (COLORS["DQN"], DASHES[0])
    assert styles[1] == (COLORS["PPO"], DASHES[0])
    assert styles[2] == (COLORS["PPO"], DASHES[1])               # 같은 PPO 색, 다른 선


def test_explicit_colors_override():
    styles = assign_styles(["a", "b"], colors=["#000000", "#000000"])
    assert styles == [("#000000", DASHES[0]), ("#000000", DASHES[1])]
