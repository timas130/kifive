#!/usr/bin/env python3
"""Download and verify the model zips the test suites need into a cache directory.

Used by CI to fill (and then cache) the model zip cache once per run:

    python hub/tools/fetch_model_zips.py DIR                 # default test set
    python hub/tools/fetch_model_zips.py DIR rtmw-l-256 ...  # explicit catalogue ids

Every zip comes from the model catalogue (``kifive_hub.models``) and is checked against its
pinned size and sha256; a zip that is already in DIR and verifies is not downloaded again.
Point the tests at DIR with ``KIFIVE_MODEL_CACHE=DIR``. ``--extract`` also unpacks each zip into
``DIR/<zip name without .zip>/`` (the Android real-model test reads the ONNX files from there).
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kifive_hub import models  # noqa: E402

#: Pose models whose zips the hub and Android tests use (the detector zip is always added).
DEFAULT_IDS = ("rtmw-m-256", "rtmpose-m-halpe26")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", type=Path, help="zip cache directory (created if missing)")
    ap.add_argument("ids", nargs="*", default=list(DEFAULT_IDS), help="catalogue model ids")
    ap.add_argument("--extract", action="store_true", help="also unpack every zip next to it")
    args = ap.parse_args(argv)

    specs = []
    for mid in args.ids:
        if mid not in models.CATALOG:
            ap.error(f"unknown model id {mid!r}; known: {', '.join(models.CATALOG)}")
        specs.append(models.CATALOG[mid])
    specs.append(models.DETECTOR)

    cache = args.dir.resolve()
    for spec in specs:
        path = models._ensure_zip(spec, cache, None)
        print(f"ok  {path.name}  ({path.stat().st_size} bytes, sha256 verified)", flush=True)
        if args.extract:
            dest = cache / path.name.removesuffix(".zip")
            if not dest.is_dir():
                with zipfile.ZipFile(path) as zf:
                    zf.extractall(dest)
            print(f"    extracted to {dest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
