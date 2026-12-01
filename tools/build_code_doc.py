"""progress.md 의 "명세 / 코드 구조 / 코드 해설" 장을 생성한다.

    python tools/build_code_doc.py           # progress.md 갱신
    python tools/build_code_doc.py --check   # 갱신이 필요한지만 확인 (필요하면 종료 코드 1)

- 설명 원본: tools/code_doc_template.md (사람이 쓰는 부분)
- 템플릿의 `@@SRC <파일>::<이름>@@` 한 줄은 해당 함수/클래스/상수의 **실제 소스**로 치환된다.
  이름 형식: `func`, `Class`, `Class.method`, `CONST` (모듈 최상위 대입)
  원문을 손으로 옮기지 않으므로 코드가 바뀌면 다시 실행만 하면 된다.
- progress.md 의 `<!-- CODE-DOC:START -->` ~ `<!-- CODE-DOC:END -->` 사이만 교체한다.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tools" / "code_doc_template.md"
TARGET = ROOT / "progress.md"
START, END = "<!-- CODE-DOC:START -->", "<!-- CODE-DOC:END -->"
SRC_RE = re.compile(r"^@@SRC\s+(\S+)::(\S+)@@\s*$")


def find_node(tree: ast.Module, qualname: str):
    parts = qualname.split(".")
    body = tree.body
    node = None
    for i, name in enumerate(parts):
        node = None
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name:
                node = n
            elif i == 0 and isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                    node = n
            if node is not None:
                break
        if node is None:
            raise KeyError(qualname)
        body = getattr(node, "body", [])
    return node


def render_src(rel: str, qualname: str) -> str:
    path = ROOT / rel
    text = path.read_text(encoding="utf-8")
    node = find_node(ast.parse(text), qualname)
    start = node.lineno
    if getattr(node, "decorator_list", None):
        start = min(d.lineno for d in node.decorator_list)
    lines = text.splitlines()[start - 1:node.end_lineno]
    indent = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    code = "\n".join(l[indent:] for l in lines)
    link = f"[{rel}:{start}]({rel}#L{start}-L{node.end_lineno})"
    return (f"<details><summary>원문 <code>{qualname}</code> — {link} "
            f"({node.end_lineno - start + 1}줄)</summary>\n\n```python\n{code}\n```\n\n</details>")


def build() -> str:
    out = []
    for line in TEMPLATE.read_text(encoding="utf-8").splitlines():
        m = SRC_RE.match(line)
        out.append(render_src(m.group(1), m.group(2)) if m else line)
    return "\n".join(out).strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    doc = TARGET.read_text(encoding="utf-8")
    section = f"{START}\n{build()}{END}"
    if START in doc and END in doc:
        new = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: section, doc, flags=re.S)
    else:
        new = doc.rstrip() + "\n\n" + section + "\n"
    if args.check:
        sys.exit(0 if new == doc else 1)
    TARGET.write_text(new, encoding="utf-8")
    n_src = len(re.findall(r"<details><summary>원문", new))
    print(f"progress.md 갱신: 원문 블록 {n_src}개")


if __name__ == "__main__":
    main()
