#!/usr/bin/env python3
"""Build and validate the Project Genesis documentation search index.

The script scans the static documentation sources using only the Python
standard library:

* ``docs/index.html`` — documentation hub sections and document entries;
* ``docs/reader.html`` — reader document titles and body excerpts;
* ``docs/GENESIS_TEXTBOOK.html`` — textbook chapter and section headings.

It writes ``docs/search-index.json`` with one record per searchable item.
Each record has at least ``id``, ``title``, ``description``, ``url``,
``locale``, ``kind`` and ``body``.

Run without arguments to (re)generate the index::

    python3 -B scripts/build_docs_search_index.py

Run with ``--check`` to validate the committed index without writing::

    python3 -B scripts/build_docs_search_index.py --check

Exit codes: 0 on success, 1 when the index is stale/invalid or sources cannot
be read, 2 for invalid usage.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import quote, unquote, urlsplit

INDEX_VERSION = 1
INDEX_RELATIVE_PATH = Path("docs") / "search-index.json"
SOURCE_RELATIVE_PATHS = (
    Path("docs") / "index.html",
    Path("docs") / "reader.html",
    Path("docs") / "GENESIS_TEXTBOOK.html",
)
ALLOWED_LOCALES = ("zh", "en")
ALLOWED_KINDS = ("section", "entry", "document", "chapter")
REQUIRED_FIELDS = (
    "id",
    "title",
    "description",
    "url",
    "locale",
    "kind",
    "body",
)
MAX_BODY_CHARS = 12000
MAX_DESCRIPTION_CHARS = 180
TEXTBOOK_SNIPPET_CHARS = 600

VOID_ELEMENTS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
SKIPPED_TEXT_ELEMENTS = {"script", "style", "noscript", "template"}

@dataclass
class Node:
    """A small DOM-like node built from the standard-library HTML parser."""

    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    parent: "Node | None" = None
    children: list["Node | str"] = field(default_factory=list)

    def classes(self) -> list[str]:
        return self.attrs.get("class", "").split()

    def has_class(self, name: str) -> bool:
        return name in self.classes()

    def text(self, *, skip: Iterable[str] = ()) -> str:
        skipped = set(skip)
        parts: list[str] = []
        for child in self.children:
            if isinstance(child, str):
                parts.append(child)
            elif child.tag not in skipped:
                parts.append(child.text(skip=skipped))
        return "".join(parts)

    def find_all(
        self,
        tag: str | tuple[str, ...] | None = None,
        *,
        cls: str | None = None,
        id: str | None = None,
    ) -> list["Node"]:
        tags = None
        if isinstance(tag, str):
            tags = {tag}
        elif tag is not None:
            tags = set(tag)
        found: list[Node] = []
        for child in self.children:
            if not isinstance(child, Node):
                continue
            if (
                (tags is None or child.tag in tags)
                and (cls is None or child.has_class(cls))
                and (id is None or child.attrs.get("id") == id)
            ):
                found.append(child)
            found.extend(child.find_all(tag, cls=cls, id=id))
        return found

    def find(
        self,
        tag: str | tuple[str, ...] | None = None,
        *,
        cls: str | None = None,
        id: str | None = None,
    ) -> "Node | None":
        found = self.find_all(tag, cls=cls, id=id)
        return found[0] if found else None

    def element_children(self) -> list["Node"]:
        return [child for child in self.children if isinstance(child, Node)]


class _TreeParser(HTMLParser):
    """HTMLParser that records a lightweight tree of tags and text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#document")
        self.stack: list[Node] = [self.root]

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        node = Node(tag, {name: value or "" for name, value in attrs}, self.stack[-1])
        self.stack[-1].children.append(node)
        if tag not in VOID_ELEMENTS:
            self.stack.append(node)

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        node = Node(tag, {name: value or "" for name, value in attrs}, self.stack[-1])
        self.stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data: str) -> None:
        self.stack[-1].children.append(data)

    def handle_comment(self, data: str) -> None:
        # Comments are not searchable content.
        return


def parse_html(path: Path) -> Node:
    parser = _TreeParser()
    parser.feed(path.read_text(encoding="utf-8-sig", errors="replace"))
    parser.close()
    return parser.root


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clip(text: str, limit: int) -> str:
    text = normalize_space(text)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def excerpt(text: str, limit: int = MAX_DESCRIPTION_CHARS) -> str:
    text = normalize_space(text)
    if len(text) <= limit:
        return text
    cut = text[: max(0, limit - 1)]
    # Prefer ending on whitespace for Latin text, but keep CJK text intact.
    space = cut.rfind(" ")
    if space >= limit * 0.6:
        cut = cut[:space]
    return cut.rstrip(" ,;，；。.:：") + "…"


def is_local_href(href: str) -> bool:
    href = href.strip()
    if not href:
        return False
    split = urlsplit(href)
    if split.scheme or split.netloc:
        return False
    return True


def normalize_hub_href(href: str) -> str | None:
    href = href.strip()
    if not is_local_href(href):
        return None
    if href.startswith("#"):
        return "./" + href
    if href.startswith("./") or href.startswith("../"):
        return href
    if href.startswith("/"):
        return href
    # Relative path without ./ (e.g. reader.html#x) stays relative to docs/.
    return "./" + href


def encode_fragment(identifier: str) -> str:
    return quote(identifier, safe="-_.~")


def clean_heading_text(node: Node | None) -> str:
    if node is None:
        return ""
    return normalize_space(node.text())


def make_description(text: str, fallback: str) -> str:
    cleaned = excerpt(text)
    if cleaned:
        return cleaned
    return excerpt(fallback) or fallback


def first_substantive_paragraph(node: Node) -> str:
    """Pick a readable first paragraph, skipping language/nav boilerplate."""

    for paragraph in node.find_all("p"):
        text = normalize_space(paragraph.text())
        if not text:
            continue
        if len(text) < 12:
            continue
        if text in {"简体中文 · English", "English · 简体中文"}:
            continue
        if text.startswith(
            ("Home ·", "回到首页", "项目首页", "配套教材", "简体中文", "English ·")
        ):
            continue
        # Breadcrumb/nav paragraphs typically have several middle-dot separators.
        if text.count("·") >= 2 and len(text) < 100:
            continue
        return text
    return ""


def find_list_containers(root: Node) -> list[Node]:
    result: list[Node] = []
    for node in root.find_all():
        if node.tag in ("ol", "ul") and (
            node.has_class("ledger") or node.has_class("library")
        ):
            result.append(node)
    return result


def _entry(
    *,
    entry_id: str,
    title: str,
    description: str,
    url: str,
    locale: str,
    kind: str,
    body: str,
    source: str,
) -> dict[str, str]:
    title = normalize_space(title)
    body = normalize_space(body or title)
    return {
        "id": entry_id,
        "title": title,
        "description": make_description(description, title),
        "url": url,
        "locale": locale,
        "kind": kind,
        "body": body[:MAX_BODY_CHARS],
        "source": source,
    }


def extract_docs_hub(root_node: Node) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    counter = 0
    for edition in root_node.find_all("main", cls="edition"):
        lang = (edition.attrs.get("lang") or "").lower()
        locale = "en" if lang.startswith("en") or edition.has_class("edition--en") else "zh"

        # Hub sections.
        for section in edition.find_all("section", cls="section"):
            section_id = section.attrs.get("id", "").strip()
            if not section_id:
                continue
            title = clean_heading_text(section.find("h2"))
            if not title:
                continue
            heading = section.find("div", cls="section-heading")
            lede = ""
            if heading is not None:
                paragraphs = heading.find_all("p")
                if paragraphs:
                    lede = normalize_space(paragraphs[-1].text())
            if not lede:
                first_p = section.find("p")
                lede = normalize_space(first_p.text()) if first_p else ""
            body = normalize_space(section.text(skip=SKIPPED_TEXT_ELEMENTS))
            entries.append(
                _entry(
                    entry_id=f"hub-{locale}-section-{section_id}",
                    title=title,
                    description=lede or body,
                    url=f"./#{encode_fragment(section_id)}",
                    locale=locale,
                    kind="section",
                    body=body,
                    source="hub",
                )
            )

        # Cover entry cards.
        for card in edition.find_all("a", cls="entry-card"):
            href = normalize_hub_href(card.attrs.get("href", ""))
            if not href:
                continue
            title_node = card.find("strong")
            title = clean_heading_text(title_node) or clean_heading_text(card)
            if not title:
                continue
            kind_node = card.find("span", cls="entry-kind")
            status_node = card.find("span", cls="entry-status")
            desc_parts = [
                clean_heading_text(kind_node),
                clean_heading_text(status_node),
            ]
            description = " · ".join(part for part in desc_parts if part)
            counter += 1
            entries.append(
                _entry(
                    entry_id=f"hub-{locale}-entry-{counter:03d}",
                    title=title,
                    description=description or title,
                    url=href,
                    locale=locale,
                    kind="entry",
                    body=normalize_space(card.text()),
                    source="hub",
                )
            )

        # Ledger/library document entries.
        for container in find_list_containers(edition):
            for item in container.element_children():
                if item.tag != "li":
                    continue
                heading = item.find("h3")
                link = (
                    item.find("a", cls="doc-read-link")
                    or item.find("a", cls="doc-card-link")
                    or item.find("a")
                )
                href = normalize_hub_href(link.attrs.get("href", "")) if link else None
                title = clean_heading_text(heading) or (
                    clean_heading_text(link) if link is not None else ""
                )
                if not title or not href:
                    continue
                description = ""
                path_body = item.find("div", cls="path-body")
                if path_body is not None:
                    for paragraph in path_body.find_all("p"):
                        if paragraph.has_class("path-steps") or paragraph.has_class("path-done"):
                            continue
                        description = normalize_space(paragraph.text())
                        if description:
                            break
                if not description:
                    for paragraph in item.find_all("p"):
                        if paragraph.has_class("minor"):
                            continue
                        description = normalize_space(paragraph.text())
                        if description:
                            break
                body = normalize_space(item.text(skip=SKIPPED_TEXT_ELEMENTS))
                counter += 1
                entries.append(
                    _entry(
                        entry_id=f"hub-{locale}-entry-{counter:03d}",
                        title=title,
                        description=description or body,
                        url=href,
                        locale=locale,
                        kind="entry",
                        body=body,
                        source="hub",
                    )
                )

        # Proposal panels.
        for proposal in edition.find_all("div", cls="proposal"):
            heading = proposal.find("h3")
            link = proposal.find("a")
            href = normalize_hub_href(link.attrs.get("href", "")) if link else None
            title = clean_heading_text(heading)
            if not title or not href:
                continue
            description = ""
            for paragraph in proposal.find_all("p"):
                if paragraph.has_class("minor"):
                    continue
                description = normalize_space(paragraph.text())
                if description:
                    break
            body = normalize_space(proposal.text(skip=SKIPPED_TEXT_ELEMENTS))
            counter += 1
            entries.append(
                _entry(
                    entry_id=f"hub-{locale}-entry-{counter:03d}",
                    title=title,
                    description=description or body,
                    url=href,
                    locale=locale,
                    kind="entry",
                    body=body,
                    source="hub",
                )
            )
    return entries


def collect_reader_nav_labels(root_node: Node) -> dict[str, dict[str, str]]:
    labels: dict[str, dict[str, str]] = {}
    contents = root_node.find("aside", cls="contents")
    if contents is None:
        return labels
    for anchor in contents.find_all("a"):
        href = anchor.attrs.get("href", "")
        if not href.startswith("#"):
            continue
        article_id = unquote(href[1:])
        span_labels: dict[str, str] = {}
        for span in anchor.find_all("span"):
            ui = span.attrs.get("data-reader-ui", "")
            if ui in ALLOWED_LOCALES:
                text = normalize_space(span.text())
                if text:
                    span_labels[ui] = text
        full_label = normalize_space(anchor.text())
        labels[article_id] = {
            "zh": span_labels.get("zh") or full_label,
            "en": span_labels.get("en") or full_label,
        }
    return labels


def reader_url(article_id: str, *, english: bool, prefix: str = "./reader.html") -> str:
    return f"{prefix}{'?lang=en' if english else ''}#{encode_fragment(article_id)}"


def extract_reader(
    root_node: Node,
    hub_entries: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    nav_labels = collect_reader_nav_labels(root_node)

    # English-hub entries that point into the reader are good bilingual hints.
    hint_map: dict[str, list[dict[str, str]]] = {}
    for entry in hub_entries:
        if entry["locale"] != "en" or entry["source"] != "hub":
            continue
        split = urlsplit(entry["url"])
        if not split.path.endswith("reader.html") or not split.fragment:
            continue
        article_id = unquote(split.fragment)
        hint_map.setdefault(article_id, []).append(entry)

    articles = root_node.find_all("article", cls="document")
    primary_by_id: dict[str, dict[str, str]] = {}
    article_data: list[tuple[str, str, str, str, str]] = []
    for article in articles:
        article_id = article.attrs.get("id", "").strip()
        if not article_id:
            continue
        lang = (article.attrs.get("lang") or "").lower()
        locale = "en" if lang.startswith("en") else "zh"
        title = clean_heading_text(article.find("h1")) or article_id
        reading = article.find("div", cls="reading")
        content_node = reading if reading is not None else article
        body = normalize_space(content_node.text(skip=SKIPPED_TEXT_ELEMENTS))
        description = first_substantive_paragraph(content_node) or body or title
        url = reader_url(article_id, english=(locale == "en"))
        primary = _entry(
            entry_id=f"reader-{locale}-{article_id}",
            title=title,
            description=make_description(description, title),
            url=url,
            locale=locale,
            kind="document",
            body=f"{title} {body}",
            source="reader",
        )
        primary_by_id[article_id] = primary
        article_data.append((article_id, locale, title, body, description))

    # Primary entries first, then English aliases for the preserved Chinese
    # originals so the English view has the same catalog as the Chinese view.
    entries.extend(primary_by_id[article_id] for article_id, *_ in article_data)

    for article_id, locale, title, _body, _description in article_data:
        if locale != "zh":
            continue
        labels = nav_labels.get(article_id, {})
        english_title = labels.get("en") or title
        english_title = re.sub(
            r"\s*\((?:original|中文原文)\)\s*$", "", english_title, flags=re.IGNORECASE
        ).strip() or title
        hints = hint_map.get(article_id, [])
        hint_parts: list[str] = []
        hint_description = ""
        for hint in hints:
            if not hint_description:
                hint_description = hint.get("description", "")
            hint_parts.extend(
                part for part in (hint.get("title", ""), hint.get("description", "")) if part
            )
        sibling = primary_by_id.get(f"{article_id}-en")
        if not hint_description and sibling is not None:
            hint_description = sibling.get("description", "")
        if sibling is not None:
            hint_parts.extend(
                part
                for part in (sibling.get("title", ""), sibling.get("description", ""))
                if part
            )
        english_description = hint_description or f"Chinese original: {title}"
        english_body_parts = [english_title, *hint_parts]
        english_body = normalize_space(" ".join(part for part in english_body_parts if part))
        entries.append(
            _entry(
                entry_id=f"reader-en-{article_id}",
                title=english_title,
                description=make_description(english_description, english_title),
                url=reader_url(article_id, english=True),
                locale="en",
                kind="document",
                body=english_body or english_title,
                source="reader",
            )
        )
    return entries


def _flatten_textbook_sections(main_node: Node) -> list[tuple[str, str, str, str]]:
    """Return ``(heading_id, level, title, following_text)`` in document order."""

    sections: list[tuple[str, str, str, list[str]]] = []

    def walk(node: Node, current: list[str] | None) -> list[str] | None:
        for child in node.children:
            if isinstance(child, str):
                if (
                    current is not None
                    and sum(len(part) for part in current) < TEXTBOOK_SNIPPET_CHARS
                ):
                    text = normalize_space(child)
                    if text:
                        current.append(text)
                continue
            if child.tag in SKIPPED_TEXT_ELEMENTS:
                continue
            if child.has_class("book-index-return") or child.has_class("book-extras"):
                continue
            if child.tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                heading_id = child.attrs.get("id", "").strip()
                if heading_id:
                    title = normalize_space(child.text())
                    if title:
                        current = []
                        sections.append(
                            (heading_id, child.tag[1], title, current)
                        )
                        # Do not recurse into the heading node itself.
                        continue
            current = walk(child, current)
        return current

    walk(main_node, None)
    result: list[tuple[str, str, str, str]] = []
    for heading_id, level, title, parts in sections:
        snippet = normalize_space(" ".join(parts))
        result.append((heading_id, level, title, snippet[:TEXTBOOK_SNIPPET_CHARS]))
    return result


def extract_textbook(root_node: Node) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    main_node = root_node.find("main", id="textbook-content") or root_node.find("main")
    if main_node is None:
        main_node = root_node
    header = main_node.find("header", cls="doc-book-title")
    document_title = clean_heading_text(header.find("h1") if header else None)
    if not document_title:
        title_node = root_node.find("title")
        document_title = clean_heading_text(title_node) or "Project Genesis Textbook"
    subtitle = ""
    if header is not None:
        # Header text without its eyebrow and title gives the subtitle line.
        subtitle_parts: list[str] = []
        for child in header.children:
            if isinstance(child, str):
                subtitle_parts.append(child)
            elif child.tag not in ("h1", "b"):
                subtitle_parts.append(child.text())
        subtitle = normalize_space(" ".join(subtitle_parts))
    sections = _flatten_textbook_sections(main_node)
    chapter_titles = [title for _id, level, title, _snippet in sections if level == "1"]

    entries.append(
        _entry(
            entry_id="textbook-zh-document",
            title=document_title,
            description=subtitle or "Project Genesis 视觉世界模型入门教材",
            url="./GENESIS_TEXTBOOK.html",
            locale="zh",
            kind="document",
            body=normalize_space(
                " ".join([document_title, subtitle, " ".join(chapter_titles)])
            ),
            source="textbook",
        )
    )
    entries.append(
        _entry(
            entry_id="textbook-en-document",
            title="Genesis textbook (Chinese)",
            description=(
                "Chinese textbook with 12 chapters, four exercise stations, "
                "and expandable answers."
            ),
            url="./GENESIS_TEXTBOOK.html",
            locale="en",
            kind="document",
            body=normalize_space(
                " ".join(
                    [
                        "Genesis textbook Chinese textbook chapters exercises workbook offline",
                        document_title,
                        " ".join(chapter_titles),
                    ]
                )
            ),
            source="textbook",
        )
    )

    for heading_id, level, title, snippet in sections:
        kind = "chapter" if level == "1" else "section"
        description = snippet or title
        entries.append(
            _entry(
                entry_id=f"textbook-zh-{heading_id}",
                title=title,
                description=description,
                url=f"./GENESIS_TEXTBOOK.html#{encode_fragment(heading_id)}",
                locale="zh",
                kind=kind,
                body=normalize_space(f"{title} {snippet}"),
                source="textbook",
            )
        )
    return entries


def build_index(root: Path) -> dict:
    source_nodes: dict[Path, Node] = {}
    for relative in SOURCE_RELATIVE_PATHS:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing source file: {relative.as_posix()}")
        source_nodes[relative] = parse_html(path)

    hub_entries = extract_docs_hub(source_nodes[Path("docs") / "index.html"])
    reader_entries = extract_reader(
        source_nodes[Path("docs") / "reader.html"], hub_entries
    )
    textbook_entries = extract_textbook(
        source_nodes[Path("docs") / "GENESIS_TEXTBOOK.html"]
    )
    entries = [*hub_entries, *reader_entries, *textbook_entries]
    seen_ids: set[str] = set()
    duplicates: set[str] = set()
    for entry in entries:
        entry_id = entry["id"]
        if entry_id in seen_ids:
            duplicates.add(entry_id)
        seen_ids.add(entry_id)
    if duplicates:
        raise ValueError(f"duplicate entry ids: {', '.join(sorted(duplicates))}")
    return {
        "version": INDEX_VERSION,
        "generated_by": "scripts/build_docs_search_index.py",
        "entries": entries,
    }


def collect_html_ids(root: Path, rel_path: Path, cache: dict[Path, set[str]]) -> set[str]:
    if rel_path in cache:
        return cache[rel_path]
    path = root / rel_path
    if not path.is_file():
        cache[rel_path] = set()
        return cache[rel_path]
    node = parse_html(path)
    ids = {
        element.attrs.get("id", "")
        for element in node.find_all()
        if element.attrs.get("id")
    }
    cache[rel_path] = ids
    return ids


def validate_index(root: Path, payload: dict) -> list[str]:
    problems: list[str] = []
    if not isinstance(payload, dict):
        return ["index root must be a JSON object"]
    entries = payload.get("entries")
    if not isinstance(entries, list):
        return ["index must contain an 'entries' list"]

    docs_dir = root / "docs"
    id_cache: dict[Path, set[str]] = {}
    seen_ids: set[str] = set()
    for position, entry in enumerate(entries):
        label = f"entries[{position}]"
        if not isinstance(entry, dict):
            problems.append(f"{label}: must be an object")
            continue
        for field_name in REQUIRED_FIELDS:
            if field_name not in entry:
                problems.append(f"{label}: missing required field '{field_name}'")
            elif not isinstance(entry[field_name], str) or not entry[field_name].strip():
                problems.append(f"{label}: field '{field_name}' must be a non-empty string")
        entry_id = entry.get("id")
        if isinstance(entry_id, str) and entry_id:
            label = f"entry '{entry_id}'"
            if entry_id in seen_ids:
                problems.append(f"{label}: duplicate id")
            seen_ids.add(entry_id)
        if entry.get("locale") not in ALLOWED_LOCALES:
            problems.append(f"{label}: unsupported locale {entry.get('locale')!r}")
        if entry.get("kind") not in ALLOWED_KINDS:
            problems.append(f"{label}: unsupported kind {entry.get('kind')!r}")
        url = entry.get("url")
        if not isinstance(url, str) or not url.strip():
            continue
        split = urlsplit(url)
        if split.scheme or split.netloc:
            problems.append(f"{label}: external URL is not allowed: {url}")
            continue
        path_part = unquote(split.path)
        target = (docs_dir / path_part).resolve() if path_part else (docs_dir / "index.html").resolve()
        if target.is_dir():
            target = target / "index.html"
        try:
            rel_target = target.relative_to(root.resolve())
        except ValueError:
            problems.append(f"{label}: URL escapes the site root: {url}")
            continue
        if not target.is_file():
            problems.append(f"{label}: URL target does not exist: {url}")
            continue
        if split.fragment and target.suffix.lower() in (".html", ".htm"):
            fragment = unquote(split.fragment)
            if fragment.lower() == "top":
                continue
            ids = collect_html_ids(root, rel_target, id_cache)
            if fragment not in ids:
                problems.append(
                    f"{label}: fragment '#{fragment}' not found in {rel_target.as_posix()}"
                )
    return problems


def serialize(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def load_existing_index(root: Path) -> tuple[dict | None, str | None]:
    path = root / INDEX_RELATIVE_PATH
    if not path.is_file():
        return None, f"missing index file: {INDEX_RELATIVE_PATH.as_posix()}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as error:
        return None, f"cannot read {INDEX_RELATIVE_PATH.as_posix()}: {error}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_docs_search_index.py",
        description=(
            "Build or validate docs/search-index.json for the Project Genesis "
            "static documentation site (standard library only)."
        ),
    )
    parser.add_argument(
        "--root",
        metavar="PATH",
        default=None,
        help="site root directory (defaults to the repository containing this script)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the committed index against the current HTML sources without writing",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = (
        Path(args.root).expanduser().resolve()
        if args.root
        else Path(__file__).resolve().parent.parent
    )
    if not root.is_dir():
        print(f"error: site root is not a directory: {root}", file=sys.stderr)
        return 2

    try:
        payload = build_index(root)
    except (OSError, ValueError) as error:
        print(f"error: cannot build search index: {error}", file=sys.stderr)
        return 1

    problems = validate_index(root, payload)
    if problems:
        print("Search index validation failed:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    entries = payload["entries"]
    locale_counts = {locale: 0 for locale in ALLOWED_LOCALES}
    kind_counts: dict[str, int] = {}
    for entry in entries:
        locale_counts[entry["locale"]] += 1
        kind_counts[entry["kind"]] = kind_counts.get(entry["kind"], 0) + 1
    summary = (
        f"{len(entries)} entries (zh={locale_counts['zh']}, en={locale_counts['en']}; "
        + ", ".join(f"{kind}={count}" for kind, count in sorted(kind_counts.items()))
        + ")"
    )

    output_path = root / INDEX_RELATIVE_PATH
    generated_text = serialize(payload)

    if args.check:
        existing, error = load_existing_index(root)
        if error:
            print(f"Search index check failed: {error}", file=sys.stderr)
            return 1
        assert existing is not None
        existing_problems = validate_index(root, existing)
        if existing_problems:
            print("Search index check failed (existing index is invalid):", file=sys.stderr)
            for problem in existing_problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        if existing != payload:
            print(
                "Search index check failed: docs/search-index.json is out of date. "
                "Run: python3 -B scripts/build_docs_search_index.py",
                file=sys.stderr,
            )
            return 1
        print(f"Search index OK: {summary}")
        return 0

    output_path.write_text(generated_text, encoding="utf-8", newline="\n")
    print(f"Wrote {INDEX_RELATIVE_PATH.as_posix()}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
