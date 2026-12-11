#!/usr/bin/env python3
"""Check that R8 kept the classes that native code looks up by name.

    check_r8_keep.py DEBUG_APK RELEASE_APK [--prefix ai/onnxruntime/ ...]

ONNX Runtime's JNI code (libonnxruntime4j_jni.so) and the QNN plugin find their Java classes,
fields and methods by name. R8 cannot see those uses, so android/app/proguard-rules.pro keeps
them. This compares every class, field and method under the prefixes in the debug APK (no R8)
with the release APK (R8) and fails if R8 removed or changed any of them, for example after an
ONNX Runtime update or a change to the rules. Needs ANDROID_HOME with build-tools (dexdump).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

CLASS_RE = re.compile(r"^\s*Class descriptor\s*:\s*'L(.+);'")
NAME_RE = re.compile(r"^\s*name\s*:\s*'(.*)'")
TYPE_RE = re.compile(r"^\s*type\s*:\s*'(.*)'")
# Made by the dexer (D8 / R8 desugaring lambdas and the like), not part of the library's API and
# never looked up by name; D8 and R8 make different ones, so they are left out of the comparison.
SYNTHETIC_RE = re.compile(r"\$\$ExternalSynthetic|\$\$Lambda|^-\$\$|^\$r8\$")


def dexdump() -> str:
    tools = Path(os.environ["ANDROID_HOME"]) / "build-tools"
    versions = sorted((p for p in tools.iterdir() if (p / "dexdump").exists()),
                      key=lambda p: [int(x) if x.isdigit() else 0 for x in re.split(r"[.-]", p.name)])
    if not versions:
        sys.exit(f"no dexdump under {tools}")
    return str(versions[-1] / "dexdump")


def members(apk: str, prefixes: list[str]) -> dict[str, set[str]]:
    """{class: {member name + type descriptor}} for the classes under the prefixes."""
    out: dict[str, set[str]] = defaultdict(set)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(apk) as z:
        dexes = [n for n in z.namelist() if re.fullmatch(r"classes\d*\.dex", n)]
        if not dexes:
            sys.exit(f"{apk}: no classes*.dex")
        paths = [z.extract(n, tmp) for n in dexes]
        text = subprocess.run([dexdump(), *paths], check=True, capture_output=True, text=True,
                              errors="replace").stdout  # dex strings are modified UTF-8
    cls = None
    name = None
    for line in text.splitlines():
        m = CLASS_RE.match(line)
        if m:
            c = m.group(1)
            cls = c if c.startswith(tuple(prefixes)) and not SYNTHETIC_RE.search(c) else None
            if cls:
                out[cls]  # a class without members still counts
            name = None
            continue
        if cls is None:
            continue
        m = NAME_RE.match(line)
        if m:
            name = m.group(1)
            continue
        m = TYPE_RE.match(line)
        if m and name is not None:
            if not SYNTHETIC_RE.search(name):
                out[cls].add(name + m.group(1))
            name = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("debug_apk")
    ap.add_argument("release_apk")
    ap.add_argument("--prefix", action="append", help="class name prefix (default ai/onnxruntime/)")
    a = ap.parse_args()
    prefixes = a.prefix or ["ai/onnxruntime/"]

    want = members(a.debug_apk, prefixes)
    have = members(a.release_apk, prefixes)
    if not want:
        print(f"::error title=R8 keep check::no classes under {prefixes} in {a.debug_apk}")
        return 1
    missing_classes = sorted(set(want) - set(have))
    missing_members = sorted((c, m) for c in want if c in have for m in want[c] - have[c])
    n_members = sum(len(v) for v in want.values())
    if missing_classes or missing_members:
        lines = [f"class {c}" for c in missing_classes[:20]] + [f"{c}.{m}" for c, m in missing_members[:20]]
        print(f"::error title=R8 keep check::R8 removed or changed {len(missing_classes)} classes and "
              f"{len(missing_members)} members under {prefixes} that native code looks up by name; "
              f"fix android/app/proguard-rules.pro. First ones: " + "; ".join(lines))
        return 1
    print(f"R8 keep check: OK: all {len(want)} classes and {n_members} members under {prefixes} "
          f"are in {Path(a.release_apk).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
