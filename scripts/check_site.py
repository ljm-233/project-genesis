#!/usr/bin/env python3
"""Static quality checks for the Project Genesis site.

Standard-library only. The checker scans every HTML page in the site and
reports:

* Errors
  - ``missing_file``: a local ``href``/``src`` target does not exist;
  - ``escapes_root``: a local reference points outside the site root;
  - ``broken_fragment``: a local fragment does not match any ``id`` in the
    target HTML document (percent-encoded fragments are decoded first);
  - ``duplicate_id``: the same ``id`` appears more than once in one document.
* Hints (optional accessibility checks, do not fail the run unless --strict)
  - ``img_missing_alt``: an ``<img>`` has no ``alt`` attribute;
  - ``html_missing_lang``: the ``<html>`` element has no ``lang`` attribute.

Non-local references (http/https, mailto:, tel:, data:, javascript:, protocol
relative ``//host/...``) are skipped. Query strings are ignored when resolving
local paths, directory URLs resolve to ``index.html``, and URL-encoded paths
and fragments are decoded. ``docs/GENESIS_TEXTBOOK.html`` is skipped as a
source page by default (its ids are still used as fragment targets), and more
skips can be added with ``--skip``.

Exit codes: 0 when no errors were found (and no hints with --strict), 1 when
errors were found, 2 for invalid usage or when the site root cannot be found.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import posixpath
import sys
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Sequence
from urllib.parse import unquote, urlsplit

DEFAULT_SKIP = ("docs/GENESIS_TEXTBOOK.html",)
HTML_SUFFIXES = {".html", ".htm"}
IGNORED_DIR_PARTS = {".git", "node_modules"}


@dataclass
class Reference:
    tag: str
    attribute: str
    value: str
    line: int
    column: int


@dataclass
class ParsedHTML:
    ids: list[tuple[str, int, int]] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
    img_missing_alt: list[tuple[int, int]] = field(default_factory=list)
    has_html_tag: bool = False
    html_missing_lang: list[tuple[int, int]] = field(default_factory=list)


class SiteHTMLParser(HTMLParser):
    """Collect ids, href/src references and accessibility hints."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.result = ParsedHTML()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        line, col = self.getpos()
        line, col = line, col + 1
        attrs_by_name: dict[str, str | None] = {}
        for name, value in attrs:
            attrs_by_name.setdefault(name, value)
            if name == "id":
                self.result.ids.append((value if value is not None else "", line, col))
            elif name in ("href", "src"):
                self.result.references.append(
                    Reference(tag, name, value if value is not None else "", line, col)
                )
        if tag == "img" and "alt" not in attrs_by_name:
            self.result.img_missing_alt.append((line, col))
        if tag == "html":
            self.result.has_html_tag = True
            lang = attrs_by_name.get("lang")
            if lang is None or not lang.strip():
                self.result.html_missing_lang.append((line, col))


def parse_html_file(path: Path) -> ParsedHTML:
    parser = SiteHTMLParser()
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        text = ""
    parser.feed(text)
    parser.close()
    return parser.result


def _marker_root(start: Path) -> Path | None:
    """Walk from *start* (file or directory) upward to the site root."""
    path = start.resolve()
    if path.is_file():
        path = path.parent
    for candidate in (path, *path.parents):
        if (candidate / ".nojekyll").exists() or (candidate / "index.html").is_file():
            return candidate
    return None


def locate_root(root_arg: str | Path | None = None) -> Path | None:
    """Find the site root from an explicit path, cwd or this script's repo."""
    if root_arg is not None:
        path = Path(root_arg).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            return None
        if path.is_file():
            path = path.parent
        found = _marker_root(path)
        return found if found is not None else path.resolve()
    found = _marker_root(Path.cwd())
    if found is not None:
        return found
    return _marker_root(Path(__file__).resolve().parent)


def collect_html_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in IGNORED_DIR_PARTS for part in rel_parts):
            continue
        if path.suffix.lower() not in HTML_SUFFIXES:
            continue
        files.append(path)
    files.sort(key=lambda p: p.relative_to(root).as_posix())
    return files


def normalize_skip_patterns(
    skip: Sequence[str] = (), no_default_skip: bool = False
) -> list[str]:
    raw = [] if no_default_skip else list(DEFAULT_SKIP)
    if isinstance(skip, str):
        raw.append(skip)
    else:
        raw.extend(skip)
    patterns: list[str] = []
    for item in raw:
        pattern = str(item).replace("\\", "/").strip()
        while pattern.startswith("./"):
            pattern = pattern[2:]
        pattern = pattern.lstrip("/")
        if pattern:
            patterns.append(pattern)
    return patterns


def is_skipped(rel_path: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(rel_path, pattern) for pattern in patterns)


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


def resolve_local_path(
    root: Path, source_file: Path, url_path: str
) -> tuple[Path | None, str | None]:
    """Resolve the path part of a local URL against *source_file*.

    Returns ``(target_file, error_type)`` where *error_type* is ``None`` or
    ``"escapes_root"``. Directories resolve to their ``index.html``.
    """
    decoded = unquote(url_path)
    if decoded == "":
        return source_file, None
    if decoded.startswith("/"):
        joined = posixpath.normpath(decoded.lstrip("/"))
    else:
        source_dir = posixpath.dirname(_relative(root, source_file))
        joined = posixpath.normpath(posixpath.join(source_dir, decoded))
    if joined in ("", "."):
        joined = "index.html"
    if joined == ".." or joined.startswith("../"):
        return None, "escapes_root"
    target = root.joinpath(*joined.split("/"))
    if target.is_dir():
        target = target / "index.html"
    return target, None


def _issue(
    file_rel: str,
    line: int,
    column: int,
    issue_type: str,
    message: str,
    *,
    attribute: str | None = None,
    value: str | None = None,
    target: str | None = None,
) -> dict:
    issue = {
        "file": file_rel,
        "line": line,
        "column": column,
        "type": issue_type,
        "message": message,
    }
    if attribute is not None:
        issue["attribute"] = attribute
    if value is not None:
        issue["value"] = value
    if target is not None:
        issue["target"] = target
    return issue


def run_check(
    root: str | Path,
    *,
    skip: Sequence[str] = (),
    no_default_skip: bool = False,
    accessibility: bool = True,
) -> dict:
    """Check the site rooted at *root* and return a JSON-serialisable report."""
    root_path = Path(root)
    if not root_path.is_absolute():
        root_path = Path.cwd() / root_path
    root_path = root_path.resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"site root is not a directory: {root_path}")

    patterns = normalize_skip_patterns(skip, no_default_skip)
    all_files = collect_html_files(root_path)
    parsed_cache: dict[Path, ParsedHTML] = {}

    def parsed_for(path: Path) -> ParsedHTML:
        key = path.resolve()
        cached = parsed_cache.get(key)
        if cached is None:
            cached = parse_html_file(path)
            parsed_cache[key] = cached
        return cached

    scanned: list[tuple[Path, str]] = []
    skipped_files: list[str] = []
    for file_path in all_files:
        rel_path = _relative(root_path, file_path)
        parsed_for(file_path)  # cache even skipped pages as fragment targets
        if is_skipped(rel_path, patterns):
            skipped_files.append(rel_path)
        else:
            scanned.append((file_path, rel_path))

    errors: list[dict] = []
    hints: list[dict] = []
    local_refs = 0
    external_refs = 0
    local_by_file: dict[str, int] = {}
    by_extension: Counter[str] = Counter()
    target_counts: Counter[str] = Counter()

    for file_path, rel_path in scanned:
        parsed_doc = parsed_for(file_path)
        file_local_refs = 0

        # Duplicate ids within this document.
        seen_ids: dict[str, tuple[int, int]] = {}
        for ident, line, col in parsed_doc.ids:
            if not ident:
                continue
            if ident in seen_ids:
                first_line, _ = seen_ids[ident]
                errors.append(
                    _issue(
                        rel_path,
                        line,
                        col,
                        "duplicate_id",
                        f'duplicate id "{ident}" (first defined at line {first_line})',
                        attribute="id",
                        value=ident,
                    )
                )
            else:
                seen_ids[ident] = (line, col)

        # Accessibility hints.
        if accessibility:
            for line, col in parsed_doc.img_missing_alt:
                hints.append(
                    _issue(
                        rel_path,
                        line,
                        col,
                        "img_missing_alt",
                        "<img> is missing an alt attribute",
                    )
                )
            for line, col in parsed_doc.html_missing_lang:
                hints.append(
                    _issue(
                        rel_path,
                        line,
                        col,
                        "html_missing_lang",
                        "<html> is missing a lang attribute",
                    )
                )

        # Local href/src references.
        for ref in parsed_doc.references:
            raw = ref.value.strip()
            if not raw:
                continue
            split = urlsplit(raw)
            if split.scheme or split.netloc:
                external_refs += 1
                continue

            local_refs += 1
            file_local_refs += 1
            target, path_error = resolve_local_path(root_path, file_path, split.path)
            if path_error == "escapes_root":
                errors.append(
                    _issue(
                        rel_path,
                        ref.line,
                        ref.column,
                        "escapes_root",
                        f'<{ref.tag} {ref.attribute}="{raw}"> escapes the site root',
                        attribute=ref.attribute,
                        value=raw,
                        target=split.path,
                    )
                )
                continue
            assert target is not None
            target_rel = _relative(root_path, target)
            target_counts[target_rel] += 1
            by_extension[Path(target_rel).suffix.lower() or "<none>"] += 1

            if not target.is_file():
                if target.is_dir():
                    message = (
                        f'<{ref.tag} {ref.attribute}="{raw}"> points to a directory '
                        f"without index.html: {target_rel}"
                    )
                else:
                    message = (
                        f'<{ref.tag} {ref.attribute}="{raw}"> target not found: '
                        f"{target_rel}"
                    )
                errors.append(
                    _issue(
                        rel_path,
                        ref.line,
                        ref.column,
                        "missing_file",
                        message,
                        attribute=ref.attribute,
                        value=raw,
                        target=target_rel,
                    )
                )
                continue

            fragment = split.fragment
            if fragment and target.suffix.lower() in HTML_SUFFIXES:
                target_ids = {ident for ident, _, _ in parsed_for(target).ids if ident}
                candidates = {fragment, unquote(fragment)}
                # HTML browsers treat "#top" as the top of the document.
                if fragment.lower() == "top" or candidates & target_ids:
                    continue
                errors.append(
                    _issue(
                        rel_path,
                        ref.line,
                        ref.column,
                        "broken_fragment",
                        f'fragment "#{fragment}" not found in {target_rel} '
                        f'(from <{ref.tag} {ref.attribute}="{raw}">)',
                        attribute=ref.attribute,
                        value=raw,
                        target=f"{target_rel}#{fragment}",
                    )
                )

        if file_local_refs:
            local_by_file[rel_path] = file_local_refs

    top_targets = [
        [name, count]
        for name, count in sorted(
            target_counts.items(), key=lambda item: (-item[1], item[0])
        )[:10]
    ]
    report = {
        "root": str(root_path),
        "skip_patterns": patterns,
        "accessibility_checked": accessibility,
        "summary": {
            "files_scanned": len(scanned),
            "files_skipped": len(skipped_files),
            "errors": len(errors),
            "hints": len(hints),
            "ok": not errors,
        },
        "files": {
            "scanned": [rel for _, rel in scanned],
            "skipped": skipped_files,
        },
        "errors": errors,
        "hints": hints,
        "stats": {
            "local_references": local_refs,
            "external_or_ignored_references": external_refs,
            "local_references_by_file": dict(sorted(local_by_file.items())),
            "local_references_by_extension": dict(sorted(by_extension.items())),
            "top_targets": top_targets,
        },
    }
    return report


def _format_issue(issue: dict) -> str:
    return (
        f"{issue['file']}:{issue['line']}:{issue['column']}: "
        f"[{issue['type']}] {issue['message']}"
    )


def format_text(report: dict, *, show_stats: bool = False) -> str:
    lines: list[str] = []
    summary = report["summary"]
    lines.append(f"Site root: {report['root']}")
    skipped = report["files"]["skipped"]
    skipped_note = f" (skipped: {', '.join(skipped)})" if skipped else ""
    lines.append(
        f"Scanned {summary['files_scanned']} HTML file(s){skipped_note}"
    )
    lines.append("")

    errors = report["errors"]
    if errors:
        lines.append(f"Errors ({len(errors)}):")
        lines.extend(f"  - {_format_issue(issue)}" for issue in errors)
    else:
        lines.append("Errors: none")

    hints = report["hints"]
    if hints:
        lines.append("")
        lines.append(f"Hints ({len(hints)}):")
        lines.extend(f"  - {_format_issue(issue)}" for issue in hints)
    elif report["accessibility_checked"]:
        lines.append("Hints: none")
    else:
        lines.append("Hints: disabled")

    stats = report["stats"]
    lines.append("")
    lines.append(
        f"References: {stats['local_references']} local, "
        f"{stats['external_or_ignored_references']} external/ignored"
    )
    if show_stats:
        lines.append("Reference statistics:")
        lines.append(
            "  by extension: "
            + (
                ", ".join(
                    f"{ext}={count}"
                    for ext, count in stats["local_references_by_extension"].items()
                )
                or "none"
            )
        )
        lines.append("  by file:")
        if stats["local_references_by_file"]:
            for name, count in stats["local_references_by_file"].items():
                lines.append(f"    {count:>4}  {name}")
        else:
            lines.append("    none")
        lines.append("  top targets:")
        if stats["top_targets"]:
            for name, count in stats["top_targets"]:
                lines.append(f"    {count:>4}  {name}")
        else:
            lines.append("    none")

    lines.append("")
    if errors:
        lines.append(
            f"Result: FAILED ({len(errors)} error(s), {len(hints)} hint(s))"
        )
    else:
        lines.append(f"Result: OK (0 errors, {len(hints)} hint(s))")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_site.py",
        description="Static quality checks for the Project Genesis site.",
    )
    parser.add_argument(
        "--root",
        metavar="PATH",
        help="site root directory (auto-detected from cwd or the script location when omitted)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the report as JSON",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        metavar="PATH",
        help="relative HTML path or glob to skip as a source page (repeatable; adds to the default skip list)",
    )
    parser.add_argument(
        "--no-default-skip",
        action="store_true",
        help="do not skip docs/GENESIS_TEXTBOOK.html",
    )
    parser.add_argument(
        "--no-accessibility",
        action="store_true",
        help="disable accessibility hints (img alt, html lang)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit with code 1 when accessibility hints are present",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="print detailed site reference statistics",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = locate_root(args.root)
    if root is None:
        location = args.root if args.root is not None else str(Path.cwd())
        print(f"error: cannot locate site root from {location}", file=sys.stderr)
        return 2
    report = run_check(
        root,
        skip=args.skip,
        no_default_skip=args.no_default_skip,
        accessibility=not args.no_accessibility,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_text(report, show_stats=args.stats))
    if report["errors"]:
        return 1
    if args.strict and report["hints"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
