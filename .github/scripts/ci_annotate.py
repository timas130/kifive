#!/usr/bin/env python3
"""Turn CI failures into GitHub annotations (shown on the run's summary page).

    python .github/scripts/ci_annotate.py --junit 'hub/pytest-results.xml' --log hub/pytest.log

``--junit`` takes glob patterns of JUnit XML reports (pytest, Gradle, CTest) and emits one
``::error`` annotation per failed or errored test case. ``--log`` emits the tail of a log file
as one annotation, for failures that produce no report (install errors, build errors). Never
fails itself, so it can run in an ``if: failure()`` step.
"""

from __future__ import annotations

import argparse
import glob
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

MAX_ANNOTATIONS = 10   # GitHub keeps at most 10 error annotations per step
MAX_CHARS = 4000


def _escape(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def _escape_prop(text: str) -> str:
    return _escape(text).replace(":", "%3A").replace(",", "%2C")


def junit_failures(patterns: list[str]) -> list[tuple[str, str]]:
    out = []
    for pattern in patterns:
        for name in sorted(glob.glob(pattern, recursive=True)):
            try:
                root = ET.parse(name).getroot()
            except (ET.ParseError, OSError) as e:
                out.append((f"unreadable test report {name}", str(e)))
                continue
            for case in root.iter("testcase"):
                for kind in ("failure", "error"):
                    node = case.find(kind)
                    if node is None:
                        continue
                    title = f"{case.get('classname', '')}.{case.get('name', '')} ({kind})"
                    body = (node.get("message") or "") + "\n" + (node.text or "")
                    out.append((title, body.strip()))
    return out


def log_tail(path: str, lines: int) -> tuple[str, str] | None:
    p = Path(path)
    if not p.is_file():
        return None
    text = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return (f"last {min(lines, len(text))} lines of {path}", "\n".join(text[-lines:]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--junit", nargs="*", default=[], help="glob patterns of JUnit XML reports")
    ap.add_argument("--log", nargs="*", default=[], help="log files whose tail to report")
    ap.add_argument("--lines", type=int, default=60, help="log lines per --log file")
    args = ap.parse_args(argv)
    items = junit_failures(args.junit)
    for path in args.log:
        tail = log_tail(path, args.lines)
        if tail is not None:
            items.append(tail)
    for title, body in items[:MAX_ANNOTATIONS]:
        if len(body) > MAX_CHARS:
            body = "...\n" + body[-MAX_CHARS:]
        print(f"::error title={_escape_prop(title)}::{_escape(body)}", flush=True)
    if len(items) > MAX_ANNOTATIONS:
        print(f"::error title=more failures::{len(items) - MAX_ANNOTATIONS} more not shown", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # never fail the reporting step itself
        print(f"ci_annotate: {e}", file=sys.stderr)
        sys.exit(0)
