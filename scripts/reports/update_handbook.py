"""Sync the common theme, navigation and two Markdown chapters of the manual.

Run python3 scripts/reports/update_handbook.py [--page experiments] [--check] with markdown-it-py
and beautifulsoup4. No simulator, model or network access is required.
"""
import argparse
import os
import re
from html import escape
from pathlib import Path

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
GUIDE = ROOT / "examples/real2sim/README.md"
RESULTS = ROOT / "docs/assets/experiments/fast_action.md"


def chapter(source, prefix):
    raw = source.read_text(encoding="utf-8")
    start = "## 一个场景一份 YAML" if source == GUIDE else "## 实验背景"
    raw = raw[raw.index(start):]
    md = MarkdownIt("commonmark").enable("table")
    doc = BeautifulSoup(md.render(raw), "html.parser")
    for a in doc.select("a[href]"):
        href = a["href"]
        if href.startswith("#"):
            a["href"] = f"#{prefix}-{href[1:]}"
        elif not href.startswith(("http:", "https:", "mailto:")):
            path, mark, anchor = href.partition("#")
            dest = (source.parent / path).resolve()
            if not dest.exists():
                raise FileNotFoundError(dest)
            a["href"] = os.path.relpath(dest, DOCS) + mark + anchor
    for i, pre in enumerate(doc.find_all("pre")):
        pre["id"] = f"{prefix}-code-{i}"
        box = doc.new_tag("div", attrs={"class": "codebox"})
        pre.wrap(box)
        language = (pre.code.get("class") or [""])[0].removeprefix("language-")
        toolbar = (f'<div class="spread">{escape(language)}<button class="copy" '
                   f'data-target="{pre["id"]}">复制命令</button></div>')
        box.insert(0, BeautifulSoup(toolbar, "html.parser"))
    for table in doc.find_all("table"):
        table.wrap(doc.new_tag("div", attrs={"class": "tablebox"}))
    # Keep the report visible. Only the appendices and their subsections fold.
    appendix = False
    for i, heading in enumerate(doc.select("h2, h3, h4" if source == RESULTS else "h2")):
        name = heading.get_text(strip=True)
        slug = re.sub(r"[^\w -]", "", name.lower()).replace(" ", "-")
        anchor = f"{prefix}-{slug}"
        if source == RESULTS:
            if heading.name == "h2":
                appendix = name.startswith("附录")
            if not appendix or heading.name == "h4":
                heading["id"] = anchor
                continue
        section = doc.new_tag("details", id=anchor)
        if source == GUIDE and i == 0:
            section["open"] = ""
        heading.insert_before(section)
        while heading.next_sibling and heading.next_sibling.name != heading.name:
            section.append(heading.next_sibling.extract())
        heading.name = "summary"
        section.insert(0, heading.extract())
    return "\n".join(line.rstrip() for line in str(doc).strip().splitlines())


def split_block(page, start, end):
    if page.count(start) != 1:
        raise ValueError(f"Expected one block starting at {start}")
    before, rest = page.split(start)
    content, found, after = rest.partition(end)
    if not found or (end.startswith("<!--") and end in after):
        raise ValueError(f"Missing or duplicate block end {end}")
    if end == "</header>" and ("<main" in content or "<header" in content):
        raise ValueError("Unclosed shared header")
    if end == "</style>" and re.search(r"<style\b|</head>", content):
        raise ValueError("Unclosed shared theme")
    return before + start, content, end + after


def main():
    pages = ("simulation", "cot", "sft", "rl", "benchmark", "experiments")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", choices=pages, help="Sync or check only this page")
    parser.add_argument("--check", action="store_true", help="Fail on stale pages without writing")
    args = parser.parse_args()
    # The overview owns the common theme and navigation. The other pages work offline.
    home = (DOCS / "index.html").read_text(encoding="utf-8")
    header = ('<header class="top">', '</header>')
    theme = ('<style id="theme">', '</style>')
    active = ' class="active" aria-current="page"'
    navigation = split_block(home, *header)[1]
    if navigation.count('aria-current=') != 1 or f'<a href="index.html"{active}>' not in navigation:
        raise ValueError("Only the overview link should be marked current in index.html")
    navigation = navigation.replace(active, "")
    pending = {}
    for name in (args.page,) if args.page else pages:
        path = DOCS / f"{name}.html"
        current = path.read_text(encoding="utf-8")
        before, _, after = split_block(current, *header)
        link = f'<a href="{path.name}">'
        if navigation.count(link) != 1:
            raise ValueError(f"Expected one navigation link to {path.name}")
        page = before + navigation.replace(link, f'<a href="{path.name}"{active}>') + after
        # The sample viewer owns its styles and embedded training data.
        if name != "sft":
            before, _, after = split_block(page, *theme)
            page = before + split_block(home, *theme)[1] + after
        if name in ("simulation", "experiments"):
            source, prefix = (GUIDE, "guide") if name == "simulation" else (RESULTS, "results")
            before, _, after = split_block(page, f"<!-- begin {prefix} -->", f"<!-- end {prefix} -->")
            page = before + "\n" + chapter(source, prefix) + "\n" + after
        if page != current:
            if args.check:
                raise SystemExit(f"{path.name} is stale. Run python3 scripts/reports/update_handbook.py")
            pending[path] = page
    # Validate all source blocks before replacing any page.
    for path, page in pending.items():
        path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
