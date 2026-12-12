"""Print the CHANGELOG.md section of one version, for use as release notes.

Usage: ``python scripts/changelog_section.py [--] <version> [<changelog>]``

Prints the text under ``## [<version>]`` up to the next ``## [`` heading, without the
heading itself. GitHub shows a newline inside a paragraph of a release body as a line break,
so the wrapped lines of paragraphs and list items are joined; everything else is printed as
it is. Exits 1, with the reason on standard error, when the section is missing or empty, so a
release can stop before anything is published.
"""

import argparse
import re
import sys
from pathlib import Path

DEFAULT_CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
HEADING_START = "## ["

_LIST_MARKER = re.compile(r"(?:[-*+]|(?P<number>\d{1,9})[.)])(?:\s+|$)")
_FENCE = re.compile(r"`{3,}(?=[^`]*$)|~{3,}")
# Headings, the lines under a heading or between sections, block quotes, table rows.
_ONE_LINE_BLOCK = re.compile(r"#{1,6}(\s|$)|=+\s*$|([-*_]\s*){3,}$|--?\s*$|>|\|")
_TABLE_DELIMITER = re.compile(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_LINK_TARGET = re.compile(r"\[[^\]]+\]:\s")


def find_section(text: str, version: str) -> str | None:
    """Return the body of ``version``'s section, or ``None`` when it has no heading."""
    body: list[str] | None = None
    for line in text.splitlines():
        if body is not None:
            if line.startswith(HEADING_START):
                break
            body.append(line)
        elif line.startswith(f"{HEADING_START}{version}]"):
            body = []
    return None if body is None else "\n".join(body).strip()


def join_wrapped_lines(text: str) -> str:
    """Put each paragraph and each list item's text on one line, and change nothing else."""
    lines = text.split("\n")
    out: list[str] = []
    items: list[int] = []  # the text column of each open list item
    fence = ""  # the fence that opened the current code block
    in_table = False
    in_paragraph = False  # the last printed line is text that the next line may continue

    for index, line in enumerate(lines):
        rest = line.lstrip()
        column = len(line) - len(rest)

        if fence:
            out.append(line)
            if rest.startswith(fence) and not rest.strip().strip(fence[0]):
                fence = ""
            continue
        if not rest:
            out.append(line)
            in_table = in_paragraph = False
            continue
        if not in_paragraph:
            while items and column < items[-1]:
                items.pop()
            if column - (items[-1] if items else 0) >= 4:
                out.append(line)  # indented code
                continue

        while (marker := _LIST_MARKER.match(rest)) and not _ONE_LINE_BLOCK.match(rest):
            inside = not items or column >= items[-1]
            if in_paragraph and inside and marker["number"] not in (None, "1"):
                break  # a sentence that goes on with a number, such as a year
            while items and column < items[-1]:
                items.pop()
            column += marker.end()
            items.append(column)
            rest = rest[marker.end() :]
            in_paragraph = False

        if opening := _FENCE.match(rest):
            fence = opening[0]
        following = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if "|" in rest and "|" in following and _TABLE_DELIMITER.match(following):
            in_table = True
        is_text = not (
            fence
            or in_table
            or not rest
            or _ONE_LINE_BLOCK.match(rest)
            or (not in_paragraph and _LINK_TARGET.match(rest))
        )
        if is_text and in_paragraph:
            out[-1] = f"{out[-1].rstrip()} {rest}"
        else:
            out.append(line)
        # Two spaces or a backslash at the end ask for a line break.
        in_paragraph = is_text and not line.endswith(("  ", "\\"))
    return "\n".join(out)


def main() -> int:
    """Print the requested section and return the process exit code."""
    parser = argparse.ArgumentParser(description="Print one version's CHANGELOG section.")
    parser.add_argument("version", help="the version without a leading v, for example 1.2.3")
    parser.add_argument("changelog", nargs="?", type=Path, default=DEFAULT_CHANGELOG)
    args = parser.parse_args()

    section = find_section(args.changelog.read_text(encoding="utf-8"), args.version)
    if section is None:
        print(f"{args.changelog.name} has no section for version {args.version}", file=sys.stderr)
        return 1
    if not section:
        print(
            f"the section for version {args.version} in {args.changelog.name} is empty",
            file=sys.stderr,
        )
        return 1
    print(join_wrapped_lines(section))
    return 0


if __name__ == "__main__":
    sys.exit(main())
