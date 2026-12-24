"""``scripts/changelog_section.py`` prints the release notes of one version.

The release workflow runs the script twice: before the PyPI upload, where a non-zero exit
must stop the release, and again to write the notes of the GitHub Release. The tests run
the script the same way, as a separate process.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "changelog_section.py"

CHANGELOG = """\
# Changelog

Text above the first version.

## [0.11.10] — 2027-01-02

Notes of 0.11.10.

## [0.11.2] — 2026-12-12

## [0.11.1] — 2026-11-28

Notes of 0.11.1.

### Fixed
- One fix.

## [0.1.0] — 2026-06-04

First release.
- Last line of the file.
"""


def _run(version: str, *changelog: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), version, *map(str, changelog)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


def _section(version: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(CHANGELOG, encoding="utf-8")
    return _run(version, changelog)


def test_a_section_ends_at_the_next_version_and_keeps_its_subheadings(tmp_path: Path) -> None:
    # Bug caught: the section ends at any heading (notes cut at "### Fixed"), does not end
    # at all (older versions leak in), or still carries its own heading.
    proc = _section("0.11.1", tmp_path)

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "Notes of 0.11.1.\n\n### Fixed\n- One fix.\n"


def test_the_last_section_runs_to_the_end_of_the_file(tmp_path: Path) -> None:
    # Bug caught: the section is only emitted when a next heading is found.
    proc = _section("0.1.0", tmp_path)

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "First release.\n- Last line of the file.\n"


def test_a_version_that_is_only_a_prefix_of_another_is_missing(tmp_path: Path) -> None:
    # Bug caught: the heading is matched without its closing bracket, so 0.11.1 prints the
    # notes of 0.11.10. The file holds 0.11.10 only, so a prefix match has nothing else to hit.
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text("## [0.11.10] — 2027-01-02\n\nNotes of 0.11.10.\n", encoding="utf-8")

    proc = _run("0.11.1", changelog)

    assert (proc.returncode, proc.stdout) == (1, "")


def test_a_dot_in_the_version_matches_only_a_dot(tmp_path: Path) -> None:
    # Bug caught: the version goes into a regular expression unescaped, so 0.1.0 also
    # matches a heading such as [0.110].
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text("## [0.110]\n\nNotes of another version.\n", encoding="utf-8")

    proc = _run("0.1.0", changelog)

    assert (proc.returncode, proc.stdout) == (1, "")


def test_a_missing_section_fails_and_names_the_version(tmp_path: Path) -> None:
    # Bug caught: a missing section prints nothing and exits 0, so the release goes on
    # with empty notes.
    proc = _section("9.9.9", tmp_path)

    assert (proc.returncode, proc.stdout) == (1, "")
    assert proc.stderr == "CHANGELOG.md has no section for version 9.9.9\n"


def test_an_empty_section_fails_and_names_the_version(tmp_path: Path) -> None:
    # Bug caught: a heading with nothing under it counts as release notes.
    proc = _section("0.11.2", tmp_path)

    assert (proc.returncode, proc.stdout) == (1, "")
    assert proc.stderr == "the section for version 0.11.2 in CHANGELOG.md is empty\n"


def test_the_project_changelog_is_the_default() -> None:
    # Bug caught: without a path the script reads another file, or it does not match the
    # heading style this project's CHANGELOG.md uses.
    proc = _run("0.11.1")

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith(
        "This release changes documentation only. The CLI, exit codes, JSON output, report text "
        "and Python API behave exactly as in 0.11.0."
    )
    assert proc.stdout.endswith(
        "changes no behavior; one test pins one such case. A fix needs a "
        "wider change to how paths are shortened.\n"
    )
    assert "## [" not in proc.stdout


# --- wrapped lines ----------------------------------------------------------------------
# GitHub shows a newline inside a paragraph of a release body as a line break.


def _notes(body: str, tmp_path: Path) -> str:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(f"## [1.0.0]\n\n{body}\n", encoding="utf-8")
    proc = _run("1.0.0", changelog)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.removesuffix("\n")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            "One\ntwo\nthree.\n\nNext\none.", "One two three.\n\nNext one.", id="paragraphs"
        ),
        pytest.param("- one\n  wrapped\n- two", "- one wrapped\n- two", id="list-item"),
        pytest.param(
            "- a\n  wrapped:\n  - b\n    wrapped\n    twice\n  - c\n- d",
            "- a wrapped:\n  - b wrapped twice\n  - c\n- d",
            id="nested-items",
        ),
        pytest.param(
            "- a\n\n  more\n  text\n\n  - b\n\n    last\n    one",
            "- a\n\n  more text\n\n  - b\n\n    last one",
            id="paragraphs-inside-items-keep-their-indent",
        ),
        pytest.param(
            "1. one\n   wrapped\n2. two\n10) ten", "1. one wrapped\n2. two\n10) ten", id="numbered"
        ),
        pytest.param(
            "Released in\n2026. Then\n-5 and\n#35 and\n*this* and\n```so``` and\n`- that`.",
            "Released in 2026. Then -5 and #35 and *this* and ```so``` and `- that`.",
            id="text-that-only-looks-like-a-marker",
        ),
        pytest.param(
            "### Fixed\nSome\ntext\n### Changed\n- a\n  b",
            "### Fixed\nSome text\n### Changed\n- a b",
            id="around-headings",
        ),
        pytest.param(
            "Run\nthis:\n```bash\na\nb\n```\nand\nthat.",
            "Run this:\n```bash\na\nb\n```\nand that.",
            id="around-a-fence",
        ),
        pytest.param(
            "a | b\n--- | ---\n1 | 2\n\nMore\ntext.",
            "a | b\n--- | ---\n1 | 2\n\nMore text.",
            id="after-a-table",
        ),
        pytest.param("One \ntwo.", "One two.", id="one-space-at-the-end"),
    ],
)
def test_wrapped_lines_of_a_paragraph_or_list_item_are_joined(
    body: str, expected: str, tmp_path: Path
) -> None:
    # Bug caught: a wrapped line stays on its own line, a list item or heading is pulled into
    # the text before it, or a continuation keeps its indent in the middle of a sentence.
    assert _notes(body, tmp_path) == expected


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("```bash\na\nb\n\n- c\nd\n```", id="fence"),
        pytest.param("- a\n\n  ```text\n  b\n    c\n  ```", id="fence-in-an-item"),
        pytest.param("- ```text\n  a\n  b\n  ```", id="fence-that-starts-an-item"),
        pytest.param("````text\n```\na\nb\n~~~\nc\nd\n````", id="fence-that-shows-a-fence"),
        pytest.param("Text\n\n    a = 1\n    b = 2", id="indented-code"),
        pytest.param("- a\n\n      b = 1\n      c = 2", id="indented-code-in-an-item"),
        pytest.param("# One\n## Two\n### Three", id="headings"),
        pytest.param("One\n===\nTwo\n---\nThree", id="underlined-headings"),
        pytest.param("Table:\n| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |", id="table"),
        pytest.param("a | b\n--- | ---\n1 | 2\n3 | 4", id="table-without-outer-pipes"),
        pytest.param("> one\n> two\n\n- > three\n  > four", id="block-quote"),
        pytest.param("- a\n* b\n+ c\n  - d\n    - e", id="list-markers"),
        pytest.param("- a\n  - b\n2. c\n3. d", id="numbers-after-a-bullet-list"),
        pytest.param("One  \ntwo\\\nthree", id="line-breaks-asked-for"),
        pytest.param("[a]: https://example.com/a\n[b]: https://example.com/b", id="link-targets"),
        pytest.param("One\n\n\n\nTwo", id="blank-lines"),
    ],
)
def test_everything_else_is_printed_as_it_is(body: str, tmp_path: Path) -> None:
    # Bug caught: a newline that means something is taken for a wrap, so code, a table, a
    # quote or a list runs together on one line.
    assert _notes(body, tmp_path) == body
