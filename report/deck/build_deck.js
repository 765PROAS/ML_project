// 보고서 PPT 생성: node build_deck.js  ->  ../RL_meta_loadbalancer_report.pptx
// 그림은 ../../results/ 의 PNG 를 그대로 쓰고, 숫자는 results/tables/*.md 와 progress.md 의 확정 결과(12/2 동결)를 옮긴 것.
const path = require("path");
const pptxgen = require("pptxgenjs");
// 테마 색·이름 기록 (선택): PPTX_SKILL_DIR 에 pptx 스킬 경로가 있으면 사용, 없으면 건너뜀
// (슬라이드 색은 모두 직접 지정하므로 결과 모양은 같음)
let applyTheme = async () => console.log("테마 적용 건너뜀 (PPTX_SKILL_DIR 없음)");
if (process.env.PPTX_SKILL_DIR) {
  ({ applyTheme } = require(path.join(process.env.PPTX_SKILL_DIR, "scripts", "apply_theme.js")));
}

const STUDENT_ID = process.env.STUDENT_ID || "[학번]";
const STUDENT_NAME = process.env.STUDENT_NAME || "[이름]";
const GITHUB = "https://github.com/765PROAS/ML_project";
const ROOT = path.resolve(__dirname, "..", "..");
const R = (p) => path.join(ROOT, p);
const OUT = path.resolve(__dirname, "..", "RL_meta_loadbalancer_report.pptx");

// ---------------------------------------------------------------- 테마
const THEME = {
  name: "RL Meta Load Balancer",
  headFontFace: "Malgun Gothic",
  bodyFontFace: "Malgun Gothic",
  colors: {
    dk1: "1B1F2A", lt1: "FFFFFF", dk2: "1E2761", lt2: "F3F5F9",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894",
    accent4: "F2A600", accent5: "EE7FAC", accent6: "6A4CE2",
    hlink: "257DE0", folHlink: "6A4CE2",
  },
};
// 정책별 고정 색 (analysis/style.py 와 동일) — 데이터 의미이므로 테마와 무관한 hex 로 고정
const E = { DQN: "257DE0", PPO: "F47230", THR: "00B894", PER: "F2A600", NONE: "EE7FAC" };
const NAVY = "1E2761", INK = "1B1F2A", INK2 = "52514E", MUTED = "898781", GRIDC = "E4E3DF", TINT = "F3F5F9";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "RL 기반 메타 로드밸런서 — 강화학습개론 프로젝트 보고서";
pres.author = STUDENT_NAME;
const C = pres.SchemeColor;
const W = 13.333;

// ---------------------------------------------------------------- 레이아웃
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.55, w: 11.7, h: 1.3, fontSize: 40, bold: true, color: "FFFFFF", valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.8, y: 2.95, w: 11.7, h: 0.9, fontSize: 20, color: "CADCFC", valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 2.3, y: 2.9, w: 10.0, h: 1.0, fontSize: 36, bold: true, color: "FFFFFF", valign: "middle", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 2.3, y: 3.9, w: 10.0, h: 0.8, fontSize: 16, color: "CADCFC", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.32, w: 12.1, h: 0.8, fontSize: 28, bold: true, color: NAVY, valign: "middle", align: "left" }, text: "" } },
    { text: { text: "RL 메타 로드밸런서 · 강화학습개론 프로젝트", options: { x: 0.6, y: 7.02, w: 8, h: 0.3, fontSize: 10, color: MUTED } } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.55, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
});

// ---------------------------------------------------------------- 도우미
let curSection = "";
function section(title) { pres.addSection({ title }); curSection = title; }
function content(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: curSection });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function text(s, runs, o) {
  s.addText(runs, Object.assign({ isTextBox: true, fontSize: 15, color: INK, valign: "top", margin: 0.05 }, o));
}
function bullets(s, items, o) {
  const runs = items.map((it, i) => {
    const t = typeof it === "string" ? { text: it } : it;
    return { text: t.text, options: Object.assign({ bullet: t.head ? false : (t.sub ? { indent: 18 } : true), indentLevel: t.sub ? 1 : 0, breakLine: i < items.length - 1, paraSpaceAfter: 6, bold: !!(t.bold || t.head), color: t.color || INK, fontSize: t.sub ? 13 : (o && o.fontSize) || 15 }, t.opt || {}) };
  });
  s.addText(runs, Object.assign({ isTextBox: true, valign: "top", margin: 0.05 }, o));
}
function card(s, x, y, w, h, head, body, accent, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: accent || TINT, transparency: accent ? 88 : 0 }, line: { color: accent || "DDE1EA", width: 0.75, transparency: accent ? 55 : 0 }, objectName: `card ${head}` });
  if (o.tile) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.2, y: y + 0.2, w: 0.42, h: 0.42, rectRadius: 0.06, fill: { color: accent || NAVY }, line: { color: accent || NAVY, width: 0.5 } });
    text(s, o.tile, { x: x + 0.2, y: y + 0.2, w: 0.42, h: 0.42, align: "center", valign: "middle", bold: true, color: "FFFFFF", fontSize: 14, margin: 0 });
  }
  const hx = o.tile ? x + 0.75 : x + 0.2;
  text(s, head, { x: hx, y: y + 0.17, w: w - (hx - x) - 0.15, h: 0.5, bold: true, fontSize: o.headSize || 16, color: INK, valign: "middle" });
  if (body) {
    if (Array.isArray(body)) bullets(s, body, { x: x + 0.2, y: y + 0.72, w: w - 0.35, h: h - 0.85, fontSize: o.bodySize || 14 });
    else text(s, body, { x: x + 0.2, y: y + 0.72, w: w - 0.35, h: h - 0.85, fontSize: o.bodySize || 14, color: INK2 });
  }
}
function stat(s, x, y, w, big, label, color) {
  text(s, big, { x, y, w, h: 0.9, fontSize: 40, bold: true, color: color || NAVY, valign: "bottom", margin: 0 });
  text(s, label, { x, y: y + 0.95, w, h: 0.9, fontSize: 13, color: INK2, margin: 0 });
}
function img(s, file, x, y, w, ratio, alt) {
  s.addImage({ path: R(file), x, y, w, h: w / ratio, altText: alt || file });
  return y + w / ratio;
}
function caption(s, t, x, y, w) { text(s, t, { x, y, w, h: 0.35, fontSize: 10, color: MUTED }); }
const hdr = (t, fill) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: fill || NAVY }, align: "center", valign: "middle" } });
const cell = (t, o = {}) => ({ text: t, options: Object.assign({ color: INK, valign: "middle" }, o) });
function table(s, rows, o) {
  s.addTable(rows, Object.assign({ fontSize: 12, border: { type: "solid", pt: 0.5, color: "D9DCE3" }, fill: { color: "FFFFFF" }, valign: "middle", margin: 0.05 }, o));
}

// ================================================================ 1. 표지
section("소개");
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: curSection });
  s.addText("언제, 얼마나 세게 재분배할 것인가", { placeholder: "title" });
  s.addText("2D 메시 확산 로드밸런싱을 위한 강화학습 메타 로드밸런서", { placeholder: "subtitle" });
  // PE 타일 모티프
  for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
    const d = Math.hypot(i - 2.5, j - 5.2);
    const tr = Math.min(92, 30 + d * 14);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.55 + j * 0.36, y: 4.0 + i * 0.36, w: 0.3, h: 0.3, rectRadius: 0.04, fill: { color: "9EC5F4", transparency: tr }, line: { color: "9EC5F4", transparency: 100 } });
  }
  text(s, [
    { text: `학번 ${STUDENT_ID}   ·   이름 ${STUDENT_NAME}`, options: { breakLine: true, bold: true } },
    { text: "GitHub  ", options: { color: "CADCFC" } },
    { text: GITHUB, options: { hyperlink: { url: GITHUB }, color: "FFFFFF", breakLine: true } },
    { text: "강화학습개론 프로젝트 · 2026년 12월", options: { color: "CADCFC" } },
  ], { x: 0.8, y: 4.55, w: 8.4, h: 1.6, fontSize: 18, color: "FFFFFF", paraSpaceAfter: 8 });
  s.addNotes("첫 슬라이드: 학번, 이름, GitHub 링크 (핸드아웃 요구사항).");
}

// ================================================================ 2. 핵심 요약
{
  const s = content("한눈에 보기", "결론을 먼저: 튜닝된 임계값 휴리스틱이 매우 강한 기준선이고, PPO는 그 수준까지 안정적으로 따라왔지만 넘지 못했다.");
  stat(s, 0.7, 1.35, 3.8, "×1.9–2.7", "재분배 시점을 잘 고르면 효율이 '재분배 안 함' 대비 이만큼 오름 (튜닝된 휴리스틱 기준)", E.THR);
  stat(s, 4.75, 1.35, 3.8, "+0 ~ 1.8%", "PPO의 총 실행 시간 — 튜닝된 임계값 휴리스틱 대비 (3패턴). 이동 패턴은 동률", E.PPO);
  stat(s, 8.8, 1.35, 3.9, "93–100%", "학습된 RL의 재분배 결정 중 단일 임계값 규칙으로 설명되는 비율 (정적·버스트)", E.DQN);
  card(s, 0.7, 3.75, 11.95, 3.0, "핵심 결론", [
    "직접 구현한 8×8 메시 확산 시뮬레이터에서, 재분배 여부와 세기를 고르는 메타 정책을 DQN·PPO로 학습",
    "RL은 튜닝된 임계값 휴리스틱을 이기지 못함: PPO +0~1.8%, DQN +1.5~11.5% (seed 5개, 95% CI)",
    "행동 분석: RL도 결국 '불균형이 기준을 넘으면 강하게 재분배'하는 임계값형 정책을 학습",
    "보상에서 행동과 무관한 성분을 빼고(초과 시간 보상) γ를 조정하자 DQN의 seed 간 편차가 ±0.048 → ±0.004",
    "비용이 즉시 크고 이득이 늦게 오는 설정(마이그레이션 비용 ×8)에서는 RL이 '재분배 안 함'으로 수렴",
  ], null, { bodySize: 15 });
}

// ================================================================ 3. 문제와 목표
{
  const s = content("문제: 재분배는 공짜가 아니다", "WSE 같은 2D 메시에서 부하가 몰리면 가장 느린 PE가 스텝 시간을 결정. 확산 재분배는 불균형을 줄이지만 통신·동기화 비용이 든다.");
  bullets(s, [
    { text: "배경", head: true },
    { text: "Cerebras WSE 같은 2D 메시 PE 구조의 대규모 시뮬레이션에서 부하가 시간에 따라 한쪽으로 몰림", sub: true },
    { text: "한 스텝은 가장 느린 PE가 끝나야 끝남 → 불균형이 곧 시간 손실", sub: true },
    { text: "확산(diffusion) 로드밸런싱: 이웃 PE끼리 부하를 주고받는 국소 재분배 (이산 열방정식 유추)", sub: true },
    { text: "이 프로젝트의 질문", head: true },
    { text: "재분배 알고리즘은 기존 확산 그대로 두고, 매 스텝 '재분배할지, 한다면 얼마나 세게'를 RL 에이전트가 결정", sub: true },
    { text: "목표: 에피소드 총 실행 시간 Σ 스텝 시간 최소화", sub: true },
  ], { x: 0.7, y: 1.35, w: 6.6, h: 5.4 });
  card(s, 7.7, 1.45, 4.95, 1.55, "자주 재분배하면", "마이그레이션 통신과 동기화 오버헤드가 쌓임", E.PPO, { tile: "↑" });
  card(s, 7.7, 3.25, 4.95, 1.55, "드물게 재분배하면", "불균형이 쌓여 가장 느린 PE가 전체를 붙잡음", E.DQN, { tile: "↓" });
  text(s, "→ 상황에 맞는 균형점을 고르는 것이 학습 목표", { x: 7.75, y: 5.0, w: 4.9, h: 0.45, fontSize: 14, color: INK, bold: true });
}

// ================================================================ 4. 시뮬레이터
section("환경 설계");
{
  const s = content("시뮬레이터: 8×8 메시와 소유 행렬", "부하 패턴(어디서 일이 생기나)과 로드밸런서(누가 계산하나)를 소유 행렬 M으로 분리 — 핫스팟이 움직여도 보존이 깨지지 않음.");
  // 메시 그림: 셀 부하를 순차 색으로
  const shades = ["F3F6FB", "D6E6FA", "9EC5F4", "5598E7", "2A78D6", "184F95"];
  for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
    const v = Math.exp(-((i - 4.6) ** 2 + (j - 2.4) ** 2) / 4.5) * 5.5;
    const k = Math.min(shades.length - 1, Math.floor(v));
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.8 + j * 0.62, y: 1.45 + i * 0.62, w: 0.54, h: 0.54, rectRadius: 0.05, fill: { color: shades[k] }, line: { color: "C9D3E3", width: 0.5 }, objectName: `PE ${i},${j}` });
  }
  s.addShape(pres.shapes.LINE, { x: 2.6, y: 4.55, w: 0.55, h: 0, line: { color: E.PPO, width: 2.5, endArrowType: "triangle" } });
  // 위쪽 화살표: 크기는 양수로 두고 flipV 로 방향을 뒤집음 (음수 크기는 PowerPoint가 열지 못함)
  s.addShape(pres.shapes.LINE, { x: 2.55, y: 3.4, w: 0, h: 0.5, flipV: true, line: { color: E.PPO, width: 2.5, endArrowType: "triangle" } });
  caption(s, "PE 64개(4-이웃). 색 = 부하, 화살표 = 높은 곳 → 낮은 곳으로의 확산", 0.8, 6.45, 5.0);
  bullets(s, [
    { text: "셀 작업량 w(t): 부하 패턴이 결정 (정적·이동·버스트)", bold: true },
    { text: "소유 행렬 M[c, p]: 셀 c의 일 중 PE p가 맡은 비율 → PE 부하 L = w · M", bold: true },
    { text: "확산 1회: flow(p→q) = α·max(Lp − Lq, 0), p가 가진 셀 구성 그대로 이동", sub: true },
    { text: "M ← M·K (K는 행 확률 행렬) → α ≤ 0.25면 셀 단위 보존·비음수 보장", sub: true },
    { text: "왜 M이 필요한가: 단순히 L에 패턴 변화량을 더하면, 이미 옮긴 일이 원래 PE에서 빠져 음수 부하가 생김", sub: true },
    { text: "검증 (단위 테스트)", head: true },
    { text: "총부하·셀 단위 보존, 비음수, 균등 수렴, 느린 참조 구현과 일치, 이동 비용 손계산, seed 재현성", sub: true },
  ], { x: 6.15, y: 1.35, w: 6.55, h: 5.5 });
}

// ================================================================ 5. 부하 패턴
{
  const s = content("부하 패턴 3종", "같은 seed에서 재분배 없이 본 셀 작업량. 정적은 고정, 이동은 핫스팟이 떠다니고, 버스트는 생겼다 사라진다.");
  img(s, "results/figures/patterns.png", 0.6, 1.3, 7.75, 1.507, "부하 패턴 3종의 시간별 셀 작업량");
  card(s, 8.65, 1.35, 4.05, 1.65, "정적 핫스팟", "가우시안 2개 고정 (A 4, σ 1.2). 한 번 세게 고치면 오래 유지", E.THR);
  card(s, 8.65, 3.15, 4.05, 1.65, "이동 핫스팟", "2개가 0.15셀/스텝으로 이동, 벽에서 반사. 계속 따라가야 함", E.DQN);
  card(s, 8.65, 4.95, 4.05, 1.85, "랜덤 버스트", "스텝당 15% 생성, 지수 감쇠. 60%는 수명 3(곧 사라짐), 40%는 수명 40", E.PPO);
}

// ================================================================ 6. MDP
{
  const s = content("MDP 설계: 상태 · 행동 · 보상", "관측은 전역 요약 통계 12차원, 행동은 이산 4개, 보상은 초과 시간의 음수. 에피소드 200스텝(시간 제한 종료).");
  card(s, 0.6, 1.35, 4.0, 4.55, "상태 (12차원)", [
    "불균형 max/mean − 1",
    "변동계수 std/mean",
    "불균형 변화량 (패턴에 의한)",
    "부하 분포 변화율",
    "이웃 최대 부하차",
    "전체 부하 수준",
    "마지막 재분배 후 경과",
    "시간 진행률 t/200",
    "직전 행동 one-hot (4)",
  ], E.DQN, { bodySize: 13 });
  card(s, 4.8, 1.35, 3.75, 4.55, "행동 (이산 4개)", null, E.PER);
  table(s, [
    [hdr("a"), hdr("α"), hdr("k"), hdr("의미")],
    [cell("0", { align: "center" }), cell("–", { align: "center" }), cell("0", { align: "center" }), cell("안 함")],
    [cell("1", { align: "center" }), cell("0.1", { align: "center" }), cell("2", { align: "center" }), cell("약")],
    [cell("2", { align: "center" }), cell("0.2", { align: "center" }), cell("4", { align: "center" }), cell("중")],
    [cell("3", { align: "center" }), cell("0.2", { align: "center" }), cell("16", { align: "center" }), cell("강")],
  ], { x: 5.0, y: 2.15, w: 3.35, colW: [0.55, 0.75, 0.7, 1.35], fontSize: 13, rowH: 0.42 });
  text(s, "확산을 계수 α로 k회 반복. 세게 할수록 불균형은 많이 줄지만 비용도 커짐", { x: 5.0, y: 4.45, w: 3.35, h: 1.2, fontSize: 13, color: INK2 });
  card(s, 8.75, 1.35, 3.95, 4.55, "보상", null, E.THR);
  text(s, [
    { text: "r = −(스텝 시간 − 이상적 시간)", options: { bold: true, breakLine: true } },
    { text: "초과 시간 보상 (실험에서 사용)", options: { color: INK2, fontSize: 13, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "이상적 시간 = 평균 부하. 부하 패턴만으로 정해지고 행동과 무관 → 최적 정책은 −(스텝 시간)과 같음", options: { fontSize: 13, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "행동과 무관한 큰 성분을 빼서 Q값·가치의 크기와 분산을 줄임 (DQN 안정화의 핵심)", options: { fontSize: 13 } },
  ], { x: 8.95, y: 2.1, w: 3.55, h: 3.7, fontSize: 15 });
  text(s, "에피소드 200스텝, 시간 제한으로만 종료 (terminated 없음, truncated 처리)", { x: 0.7, y: 6.15, w: 12.0, h: 0.4, fontSize: 14, color: INK2 });
}

// ================================================================ 7. 비용 모델
{
  const s = content("비용 모델: 스텝 시간은 네 부분의 합", "계산 시간 + 마이그레이션 + iteration 지연 + 착수 고정 비용. 상수는 실측이 아닌 보정값(개선사항: Cerebras SDK 실측).");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.35, w: 12.1, h: 1.05, rectRadius: 0.08, fill: { color: TINT }, line: { color: "DDE1EA", width: 0.75 } });
  text(s, "스텝 시간 = max PE 부하 + c_mig · Σ iteration (PE 최대 송신량) + c_iter · k + c_fixed · [k > 0]",
    { x: 0.8, y: 1.5, w: 11.7, h: 0.75, fontSize: 18, bold: true, color: NAVY, valign: "middle", align: "center" });
  card(s, 0.6, 2.7, 2.85, 2.0, "계산", "가장 느린 PE의 부하 (확산 후). 불균형이 클수록 큼", E.DQN, { tile: "1" });
  card(s, 3.7, 2.7, 2.85, 2.0, "마이그레이션", "c_mig = 1.0 × iteration별 가장 바쁜 PE의 송신량 (링크 병렬 전송)", E.PPO, { tile: "2" });
  card(s, 6.8, 2.7, 2.85, 2.0, "iteration 지연", "c_iter = 0.05 × k. 이웃끼리 부하 값을 주고받는 지연", E.PER, { tile: "3" });
  card(s, 9.9, 2.7, 2.8, 2.0, "착수 고정 비용", "c_fixed = 0.5. 재분배하는 스텝마다 세기와 무관하게 1회 (동기화·준비)", E.NONE, { tile: "4" });
  bullets(s, [
    "상수는 '안 함'도 '항상 함'도 최적이 아니도록 보정 (8×8, 200스텝 기준)",
    "착수 고정 비용이 커서 '한 번에 세게, 드물게'가 유리 → 약·중 세기가 거의 쓰이지 않음 (토의·ablation에서 확인)",
  ], { x: 0.7, y: 5.0, w: 12.0, h: 1.3, fontSize: 15 });
}

// ================================================================ 8. 비교 기준
section("방법");
{
  const s = content("비교 기준: 튜닝된 휴리스틱 3종", "휴리스틱은 RL이 따라 배우는 정답지가 아니라, 학습이 끝난 RL과 겨루는 기준점. RL은 보상만으로 학습.");
  card(s, 0.6, 1.35, 3.9, 1.5, "안 함", "항상 재분배하지 않음. 시점 결정의 가치를 재는 하한선", E.NONE);
  card(s, 4.7, 1.35, 3.9, 1.5, "고정 주기", "T 스텝마다 세기 a로 재분배. HPC 코드에서 가장 흔한 방식", E.PER);
  card(s, 8.8, 1.35, 3.9, 1.5, "불균형 임계값", "불균형 > θ면 세기 a로 재분배. 모니터링 기반 트리거", E.THR);
  table(s, [
    [hdr("패턴"), hdr("주기 (T, a)"), hdr("임계값 (θ, a)")],
    [cell("정적"), cell("(10, 3)", { align: "center" }), cell("(0.01, 3)", { align: "center" })],
    [cell("이동"), cell("(3, 3)", { align: "center" }), cell("(0.25, 3)", { align: "center" })],
    [cell("버스트"), cell("(4, 3)", { align: "center" }), cell("(0.25, 3)", { align: "center" })],
  ], { x: 0.6, y: 3.75, w: 5.2, colW: [1.2, 2.0, 2.0], fontSize: 13, rowH: 0.42 });
  text(s, "휴리스틱은 RL이 따라 배우는 정답지가 아니라, 학습이 끝난 RL과 겨루는 비교 기준점 (RL은 보상만으로 학습)", { x: 0.6, y: 3.0, w: 12.1, h: 0.45, fontSize: 15, bold: true, color: NAVY });
  bullets(s, [
    "튜닝: 튜닝 seed 20개에서 그리드 서치 (패턴당 115개 설정: 주기 54 + 임계값 60 + 안 함 1)",
    "평가: 튜닝에 안 쓴 평가 seed 30개 — RL과 같은 에피소드",
    { text: "튜닝 일반화 점검: 평가 seed에서 다시 고른 사후 최적과 비교 → 18가지 중 12가지 일치, 최대 효율 차이 0.004", bold: true },
    "→ 기준선은 처음 보는 에피소드에서도 사실상 최적 (충분히 강함)",
  ], { x: 6.15, y: 3.7, w: 6.55, h: 3.1, fontSize: 14 });
}

// ================================================================ 9. 알고리즘
{
  const s = content("알고리즘: DQN과 PPO (PyTorch 직접 구현)", "강의 예제(ex016, ex022) 구조를 기반으로 이 환경에 맞게 수정. 두 알고리즘 모두 휴리스틱을 보지 않고 보상만으로 학습.");
  table(s, [
    [hdr("DQN", E.DQN), hdr("값", E.DQN)],
    [cell("네트워크"), cell("MLP 128-128, Double DQN")],
    [cell("lr / γ"), cell("5e-4 / 0.9 (moving 안정화로 선택)")],
    [cell("batch / buffer"), cell("64 / 100k, 학습 시작 5k")],
    [cell("타깃 갱신"), cell("1000 스텝 hard copy")],
    [cell("탐색 ε"), cell("1.0 → 0.05 (총 스텝의 30%)")],
    [cell("loss"), cell("Huber, grad clip 10")],
  ], { x: 0.6, y: 1.35, w: 5.9, colW: [1.9, 4.0], fontSize: 13, rowH: 0.45 });
  table(s, [
    [hdr("PPO", E.PPO), hdr("값", E.PPO)],
    [cell("네트워크"), cell("정책·가치 분리 MLP 128-128 (tanh)")],
    [cell("lr / γ / λ"), cell("3e-4 (선형 감소) / 0.99 / 0.95")],
    [cell("롤아웃"), cell("2048 스텝, 미니배치 256 × 10 epoch")],
    [cell("clip ε"), cell("0.2")],
    [cell("손실 계수"), cell("가치 0.5, 엔트로피 0.01")],
    [cell("기타"), cell("어드밴티지 정규화, grad clip 0.5")],
  ], { x: 6.8, y: 1.35, w: 5.9, colW: [1.9, 4.0], fontSize: 13, rowH: 0.45 });
  bullets(s, [
    "강의 예제 대비: 스텝 단위 업데이트(DQN), 미니배치·어드밴티지 정규화·엔트로피(PPO), 시간 제한 종료를 bootstrap으로 처리 (200스텝은 실패가 아니라 시간 제한)",
    "20만 스텝 학습, 보고 모델 = 마지막 모델 (체크포인트 선택 없음). 평가는 탐색 없이 가장 선호하는 행동",
    "단위 테스트: TD 타깃·GAE 손계산, 재현성, 저장/불러오기 등 (전체 70개)",
  ], { x: 0.7, y: 4.85, w: 12.0, h: 2.0, fontSize: 14 });
}

// ================================================================ 10. 실험 설정
{
  const s = content("실험 설정: seed 분리와 평가 지표", "튜닝·평가·검증·학습 seed를 분리. 모든 정책이 같은 평가 에피소드 30개를 겪고, 에피소드별로 짝지어 비교.");
  table(s, [
    [hdr("seed"), hdr("범위"), hdr("쓰는 곳")],
    [cell("튜닝"), cell("0–19"), cell("휴리스틱 그리드 서치")],
    [cell("평가"), cell("10000–10029"), cell("최종 결과 (휴리스틱·RL 공통)")],
    [cell("검증"), cell("20000–20009"), cell("RL 학습 곡선")],
    [cell("학습"), cell("100000 + run·10⁶ + 번호"), cell("RL 학습 에피소드")],
    [cell("run"), cell("0–4"), cell("RL 모델 5개 (초기화·탐색)")],
  ], { x: 0.6, y: 1.35, w: 6.6, colW: [1.0, 2.6, 3.0], fontSize: 13, rowH: 0.46 });
  card(s, 7.5, 1.35, 5.2, 1.85, "평가 지표", [
    "효율 = Σ 이상적 시간 / Σ 스텝 시간 (1이 이상적)",
    "총 실행 시간 = 에피소드 200스텝의 스텝 시간 합",
  ], E.THR, { bodySize: 14 });
  card(s, 7.5, 3.45, 5.2, 2.35, "신뢰구간과 비교", [
    "95% t-신뢰구간: RL은 run seed 5개 단위, 휴리스틱은 에피소드 30개 단위",
    "짝지은 비교: 같은 에피소드의 총 시간 차이 → 에피소드 난이도 상쇄",
  ], E.DQN, { bodySize: 14 });
  text(s, "평가 seed로 체크포인트를 고르지 않도록 학습 곡선은 별도 검증 seed로 그림", { x: 0.7, y: 4.35, w: 6.4, h: 0.8, fontSize: 13, color: INK2 });
}

// ================================================================ 11. DQN 안정화
section("결과");
{
  const s = content("DQN 안정화: 보상에서 행동과 무관한 성분 빼기", "처음 DQN은 행동 간 Q값 차이가 Q값 크기의 0.1% → 근사 오차만으로 행동이 뒤집힘. 초과 시간 보상 + γ 0.9로 해결.");
  img(s, "results/figures/dqn_stabilization_moving.png", 0.6, 1.3, 6.7, 1.681, "DQN 안정화 학습 곡선");
  caption(s, "이동 패턴, 검증 에피소드 10개, run 5개 평균 ± 95% CI", 0.6, 5.35, 6.7);
  table(s, [
    [hdr("보상"), hdr("γ"), hdr("효율"), hdr("vs 임계값")],
    [cell("시간"), cell("0.99", { align: "center" }), cell("0.645 ± 0.048"), cell("+5.9%")],
    [cell("시간"), cell("0.95", { align: "center" }), cell("0.663 ± 0.007"), cell("+2.8%")],
    [cell("초과"), cell("0.99", { align: "center" }), cell("0.661 ± 0.018"), cell("+3.1%")],
    [cell("초과"), cell("0.95", { align: "center" }), cell("0.667 ± 0.013"), cell("+2.2%")],
    [cell("초과", { bold: true }), cell("0.9", { align: "center", bold: true }), cell("0.671 ± 0.004", { bold: true }), cell("+1.5%", { bold: true })],
  ], { x: 7.55, y: 1.35, w: 5.15, colW: [0.9, 0.8, 1.9, 1.55], fontSize: 12, rowH: 0.4 });
  bullets(s, [
    "원인: 보상 대부분이 행동과 무관한 평균 부하 → 행동 간 Q 차이가 묻힘",
    "보상 변경과 γ 감소 둘 다 효과, 함께 쓸 때 seed 간 편차 ±0.048 → ±0.004",
    "그래도 임계값보다 1.5% 느림",
  ], { x: 7.6, y: 3.95, w: 5.1, h: 2.9, fontSize: 14 });
}

// ================================================================ 12. 본 실험
{
  const s = content("본 실험: RL은 튜닝된 임계값을 넘지 못함", "3패턴 × 정책 5개. PPO는 0~1.8% 차이로 근접, DQN은 1.5~11.5% 뒤짐. 모든 패턴에서 PPO > DQN.");
  const labels = ["정적", "이동", "버스트"];
  const data = [
    { name: "안 함", labels, values: [0.355, 0.355, 0.347] },
    { name: "주기", labels, values: [0.884, 0.669, 0.627] },
    { name: "임계값", labels, values: [0.948, 0.681, 0.689] },
    { name: "DQN", labels, values: [0.851, 0.671, 0.668] },
    { name: "PPO", labels, values: [0.931, 0.681, 0.683] },
  ];
  s.addChart(pres.charts.BAR, data, {
    x: 0.6, y: 1.3, w: 7.3, h: 5.55, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55, barOverlapPct: -8,
    chartColors: [E.NONE, E.PER, E.THR, E.DQN, E.PPO],
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0",
    showValAxisTitle: true, valAxisTitle: "효율 (↑)", valAxisTitleFontSize: 11, valAxisTitleColor: INK2, valAxisTitleFontFace: "+mn-lt",
    catAxisLabelColor: INK2, valAxisLabelColor: INK2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
    valGridLine: { color: GRIDC, size: 0.5 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: INK2,
    showTitle: true, title: "효율 = 이상적 시간 / 실제 시간 (평가 에피소드 30개)", titleFontSize: 12, titleColor: INK, titleFontFace: "+mn-lt",
  });
  table(s, [
    [hdr("vs 임계값"), hdr("정적"), hdr("이동"), hdr("버스트")],
    [cell("DQN", { bold: true, color: E.DQN }), cell("+11.5%\n± 1.1", { align: "center" }), cell("+1.5%\n± 0.6", { align: "center" }), cell("+3.1%\n± 1.7", { align: "center" })],
    [cell("PPO", { bold: true, color: E.PPO }), cell("+1.8%\n± 0.3", { align: "center" }), cell("+0.0%\n± 0.1", { align: "center" }), cell("+0.9%\n± 0.4", { align: "center" })],
  ], { x: 8.2, y: 1.4, w: 4.5, colW: [1.2, 1.1, 1.1, 1.1], fontSize: 12, rowH: [0.42, 0.7, 0.7] });
  caption(s, "같은 에피소드의 총 시간 차이. 양수 = RL이 느림 (run 5개, 95% CI)", 8.2, 3.3, 4.5);
  bullets(s, [
    "정적: 임계값 θ=0.01(조금만 불균형해도 재분배)이 이미 이상치의 95%",
    "이동: PPO가 임계값과 통계적 동률",
    "버스트: 짧은 버스트를 무시할 여지가 있었지만 RL도 넘지 못함",
  ], { x: 8.25, y: 3.85, w: 4.45, h: 3.0, fontSize: 14 });
}

// ================================================================ 13. 학습 곡선
{
  const s = content("학습 곡선: PPO는 빠르고 안정적으로 수렴", "검증 에피소드 10개로 1만 스텝마다 평가. PPO는 약 3만 스텝에 수렴 후 평탄, DQN은 기준선 아래에서 출렁임.");
  img(s, "results/figures/main_learning_static.png", 0.6, 1.3, 6.0, 1.681, "정적 패턴 학습 곡선");
  img(s, "results/figures/main_learning_burst.png", 6.75, 1.3, 6.0, 1.681, "버스트 패턴 학습 곡선");
  caption(s, "run 5개 평균 ± 95% CI. 점선 = 같은 검증 에피소드에서 다시 평가한 튜닝된 휴리스틱", 0.6, 4.95, 12.1);
  bullets(s, [
    "PPO: 클리핑으로 정책이 한 번에 크게 바뀌지 않아 run 간 편차가 매우 작음 (이동 ±0.001)",
    "DQN: 정적 패턴에서 주기 휴리스틱보다도 낮은 수준에 머묾 → 원인은 할인율 (γ 비교 슬라이드)",
    "이동 패턴 곡선은 DQN 안정화 슬라이드와 동일한 설정 (results/figures/main_learning_moving.png)",
  ], { x: 0.7, y: 5.35, w: 12.0, h: 1.55, fontSize: 14 });
}

// ================================================================ 14. 행동 분석
{
  const s = content("행동 분석: RL도 결국 임계값 규칙을 배웠다", "재분배 결정을 가장 잘 설명하는 'imbalance > θ' 규칙을 찾아 일치율을 계산.");
  img(s, "results/behavior/moving/rebalance_vs_imbalance.png", 0.6, 1.3, 6.9, 1.756, "이동 패턴 불균형별 재분배 확률");
  caption(s, "이동 패턴, 평가 에피소드 10개. RL 띠 = run 5개의 범위", 0.6, 5.3, 6.9);
  table(s, [
    [hdr("적합 θ (일치율)"), hdr("DQN"), hdr("PPO")],
    [cell("정적 (최적 0.01)"), cell("0.215 (99.9%)", { align: "center" }), cell("0.052 (99.9%)", { align: "center" })],
    [cell("이동 (최적 0.25)"), cell("0.395 (85.0%)", { align: "center" }), cell("0.277 (88.6%)", { align: "center" })],
    [cell("버스트 (최적 0.25)"), cell("0.645 (93.2%)", { align: "center" }), cell("0.404 (96.6%)", { align: "center" })],
  ], { x: 7.75, y: 1.4, w: 4.95, colW: [1.85, 1.55, 1.55], fontSize: 12, rowH: 0.46 });
  bullets(s, [
    "재분배할 때는 거의 항상 가장 강한 a=3",
    "PPO: 최적 θ 근처의 '부드러운 임계값'",
    "DQN: θ가 높아 재분배가 늦음 → 휴리스틱보다 느린 직접 원인",
    "버스트의 짧은 버스트 무시: 층화 비교에서도 대조군(주기)과 구분 안 됨 → 확정 불가",
  ], { x: 7.8, y: 3.45, w: 4.9, h: 3.4, fontSize: 14 });
}

// ================================================================ 15. 하이퍼파라미터
{
  const s = content("하이퍼파라미터: 적절한 γ는 알고리즘과 문제에 따라 다르다", "DQN은 이동에서 γ 0.9가, 정적에서 γ 0.99가 좋음. PPO는 γ 0.99.");
  img(s, "results/figures/report_gamma.png", 0.6, 1.3, 12.1, 2.824, "할인율 비교");
  card(s, 0.6, 5.75, 3.9, 1.1, "DQN · 이동", "0.99에서 Q 추정 불안정 → 0.9", E.DQN, { headSize: 14, bodySize: 12 });
  card(s, 4.7, 5.75, 3.9, 1.1, "DQN · 정적", "이득이 오래 남음 → 0.99로 0.941", E.DQN, { headSize: 14, bodySize: 12 });
  card(s, 8.8, 5.75, 3.9, 1.1, "PPO · 이동", "긴 지평에서도 안정 → 0.99", E.PPO, { headSize: 14, bodySize: 12 });
}

// ================================================================ 16. Ablation: 마이그레이션 비용
{
  const s = content("Ablation ①: 비용이 커지면 RL이 '안 함'으로 무너진다", "마이그레이션 비용 ×1~×16. 휴리스틱은 설정마다 다시 튜닝, RL은 기본 설정의 하이퍼파라미터 그대로.");
  img(s, "results/figures/report_cmig.png", 1.0, 1.25, 11.2, 2.392, "마이그레이션 비용 ablation");
  bullets(s, [
    "×8 이동 DQN은 5개 run 모두 재분배 0% → '안 함'과 같은 효율. PPO는 이동에선 동률, 버스트에선 붕괴 (×8 +18.1%)",
    "해석: 비용은 즉시, 이득은 나중 → 초반 재분배가 손해로만 경험되면 '안 함' 국소 최적에 갇힘 (휴리스틱은 정상 → 환경 버그 아님)",
  ], { x: 0.7, y: 6.05, w: 12.0, h: 0.9, fontSize: 14 });
  s.addNotes("×8 moving DQN: 재분배 비율 0.000 (5/5), 임계값 휴리스틱은 재분배 24.7%로 효율 0.467. burst PPO ×4 +9.4%, ×8 +18.1%. 결과는 사후 조정 없이 그대로 보고.");
}

// ================================================================ 17. Ablation: 특징 · 세기
{
  const s = content("Ablation ②: 시간 정보도, 세기 선택도 차이를 만들지 못했다", "버스트 PPO에서 관측 특징을 빼 보고, 착수 고정 비용을 없앤 비용 구조에서 세기 선택을 확인.");
  card(s, 0.6, 1.35, 5.95, 4.35, "관측 특징 제거 (버스트, PPO)", null, E.PPO);
  table(s, [
    [hdr("관측"), hdr("효율"), hdr("vs 임계값")],
    [cell("전체 12차원"), cell("0.683 ± 0.003", { align: "center" }), cell("+0.9%", { align: "center" })],
    [cell("시간 변화 특징 제거"), cell("0.678 ± 0.004", { align: "center" }), cell("+1.6%", { align: "center" })],
    [cell("불균형만 (1차원)"), cell("0.678 ± 0.005", { align: "center" }), cell("+1.6%", { align: "center" })],
  ], { x: 0.8, y: 2.15, w: 5.55, colW: [2.15, 1.85, 1.55], fontSize: 12, rowH: 0.45 });
  bullets(s, [
    "불균형 하나만 봐도 성능이 거의 같음",
    "→ RL은 짧은/긴 버스트 구분에 시간 정보를 의미 있게 쓰지 않았음",
  ], { x: 0.8, y: 4.15, w: 5.6, h: 1.45, fontSize: 14 });
  text(s, "→ 두 ablation 모두: 이 문제에서 RL이 배우는 것은 본질적으로 '불균형 기준 재분배 규칙'", { x: 0.6, y: 5.95, w: 12.1, h: 0.5, fontSize: 15, bold: true, color: NAVY });
  card(s, 6.75, 1.35, 5.95, 4.35, "세기 선택이 의미 있는 비용 (c_fixed 0, c_iter 0.2)", null, E.THR, { headSize: 15 });
  table(s, [
    [hdr("패턴"), hdr("임계값 (θ, a)"), hdr("DQN"), hdr("PPO")],
    [cell("이동"), cell("0.608 (0.3, 2)", { align: "center" }), cell("0.592", { align: "center" }), cell("0.608", { align: "center" })],
    [cell("버스트"), cell("0.629 (0.4, 3)", { align: "center" }), cell("0.615", { align: "center" }), cell("0.627", { align: "center" })],
  ], { x: 6.95, y: 2.15, w: 5.55, colW: [1.05, 1.9, 1.3, 1.3], fontSize: 12, rowH: 0.45 });
  bullets(s, [
    "고정 비용을 없애자 휴리스틱도 RL도 중간 세기(a=2)를 주로 씀 → 설계 보완 확인",
    "그래도 RL ≤ 휴리스틱 (PPO 동률, DQN +2~3%). RL도 '안 함 + 세기 하나' 형태를 학습",
  ], { x: 6.95, y: 3.7, w: 5.6, h: 1.95, fontSize: 14 });
}

// ================================================================ 18. 기준선 강도
{
  const s = content("기준선은 충분히 강했나: 파라미터 민감도", "튜닝 seed에서의 파라미터별 효율. 원 = 그리드 서치로 고른 설정. 선택은 뚜렷한 봉우리에 위치.");
  img(s, "results/figures/report_heuristic_sensitivity.png", 0.6, 1.3, 9.6, 1.831, "휴리스틱 파라미터 민감도");
  stat(s, 10.45, 1.6, 2.3, "12 / 18", "튜닝으로 고른 설정이 평가 seed의 사후 최적과 같았던 경우", E.THR);
  stat(s, 10.45, 3.75, 2.3, "≤ 0.004", "나머지 경우의 사후 최적과의 효율 차이", E.THR);
  caption(s, "사후 최적 = 평가 seed를 보고 고른 값 (확인용, 결과표에는 쓰지 않음)", 0.6, 6.55, 9.6);
}

// ================================================================ 19. 토의
section("토의 및 결론");
{
  const s = content("토의: 왜 RL은 이기지 못했나", "세 가지 원인. 결과를 숨기지 않고 원인을 실험으로 좁혀 감.");
  card(s, 0.6, 1.35, 3.9, 3.35, "단순 규칙이 이미 거의 최적", [
    "튜닝된 임계값은 처음 보는 에피소드에서도 사실상 최적",
    "RL의 결정 93~100%가 단일 임계값으로 설명됨",
    "불균형 1차원 관측만으로도 성능 거의 동일",
  ], E.THR, { tile: "1", bodySize: 14 });
  card(s, 4.7, 1.35, 3.9, 3.35, "세기 선택의 퇴화 (설계 반성)", [
    "착수 고정 비용 0.5가 커서 '세게, 드물게'가 늘 유리",
    "휴리스틱 튜닝의 '최강 행동이 최적' 경고를 초기에 더 강한 행동 쪽만 확인하고 넘김",
    "고정 비용을 없애면 중간 세기가 최적이 됨 (ablation ②)",
  ], E.PER, { tile: "2", bodySize: 14 });
  card(s, 8.8, 1.35, 3.9, 3.35, "즉시 비용, 늦은 이득", [
    "비용이 크면 RL이 '안 함' 국소 최적에 갇힘",
    "근시안적 γ에서 심함 (정적 DQN γ 0.9 → 0.99로 회복)",
    "보상 설계: 행동과 무관한 성분 제거가 안정성에 결정적",
  ], E.PPO, { tile: "3", bodySize: 14 });
  text(s, "→ 이 문제에서 RL의 이점은 알고리즘보다 비용 구조와 할인율·보상 설계에 달려 있었다", { x: 0.6, y: 5.0, w: 12.1, h: 0.5, fontSize: 16, bold: true, color: NAVY });
}

// ================================================================ 20. 결론과 개선
{
  const s = content("결론과 개선사항", "결론 4줄과 다음 단계.");
  card(s, 0.6, 1.35, 6.0, 4.0, "결론", [
    "재분배 시점 결정은 실행 시간을 크게 좌우 (안 함 대비 효율 1.9~2.7배)",
    "PPO는 튜닝된 휴리스틱 수준까지 안정적으로 학습했지만 넘지 못함",
    "학습된 정책도 임계값형 — 이 문제에서 RL의 이점은 비용 구조에 달려 있음",
    "보상에서 행동과 무관한 성분을 빼는 것과 γ 선택이 학습 안정성을 좌우",
  ], NAVY, { bodySize: 15 });
  card(s, 6.8, 1.35, 5.9, 4.0, "개선사항", [
    "PE 하나하나를 에이전트로 보는 로컬 정책 (parameter-sharing PPO, 관측 반경 실험)",
    "Cerebras SDK 실측값으로 비용 상수 보정 (착수 비용이 세기와 무관한 상수인지 포함)",
    "더 큰 메시로의 일반화 (8×8 → 32×32), 정수 셀 할당",
    "탐색 강화·n-step 반환·reward shaping으로 '안 함' 국소 최적 탈출",
    "더 강한 기준선: 주기 + 임계값 혼합 휴리스틱",
  ], E.DQN, { bodySize: 14 });
  text(s, "평가 기준이 될 휴리스틱을 충분히 강하게 만들고, 이기지 못한 이유를 실험으로 좁혀 간 것이 이 프로젝트의 핵심 결과", { x: 0.6, y: 5.7, w: 12.1, h: 0.8, fontSize: 15, color: INK2 });
}

// ================================================================ 21. 재현
{
  const s = content("재현과 산출물", "GitHub 저장소 하나로 코드·결과·학습된 모델을 모두 제공. 새로 clone해서 테스트와 모델 평가가 그대로 재현됨을 확인.");
  text(s, [
    { text: GITHUB, options: { hyperlink: { url: GITHUB }, bold: true, color: E.DQN } },
  ], { x: 0.6, y: 1.3, w: 12.1, h: 0.5, fontSize: 18 });
  card(s, 0.6, 2.0, 3.9, 3.3, "코드", [
    "envs/: 메시·확산·패턴·Gym 환경",
    "baselines/: 휴리스틱·그리드 서치",
    "agents/: DQN·PPO",
    "experiments/, analysis/: 학습·평가·표·그래프",
    "tests/: 단위 테스트 70개",
  ], NAVY, { bodySize: 13 });
  card(s, 4.7, 2.0, 3.9, 3.3, "학습된 모델", [
    "results/models/ (105개, 12MB)",
    "본 실험 30 + ablation 75",
    "manifest.csv: 실험·설정·평가 효율",
    "평가: experiments.evaluate_model",
  ], E.DQN, { bodySize: 13 });
  card(s, 8.8, 2.0, 3.9, 3.3, "결과와 기록", [
    "results/tables/: 본 실험·ablation·튜닝 점검 표",
    "results/figures/, behavior/: 그래프",
    "README: 전체 재현 순서",
    "progress.md: 설계 결정·실험 기록·코드 해설",
  ], E.THR, { bodySize: 13 });
  text(s, "검증: GitHub에서 새로 clone → 테스트 70개 통과, 본 실험 모델 30개의 평가 효율이 manifest와 모두 일치, 결과표 재생성 결과 동일", { x: 0.6, y: 5.6, w: 12.1, h: 0.8, fontSize: 14, color: INK2 });
}

// ---------------------------------------------------------------- 저장
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("저장:", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
