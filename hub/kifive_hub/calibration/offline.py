"""Offline calibration from a folder of saved calibration JPEGs (``kifive-hub calibrate --frames``).

Folder layout (what :class:`CalibrationSession` writes when given ``record_dir``)::

    <frames>/
      board.json                         optional BoardConfig (cols, rows, square_m, marker_m, dictionary)
      cameras.json                       optional {device_id: {"name", "intrinsics_hint", "distortion_hint",
                                                               "upright_deg"}}
      intrinsics/<device_id>/<t>.jpg     per-phone intrinsics views
      extrinsics/<device_id>/<t>.jpg     synchronised room-scale views (grouped by <t>, and by the
                                         upload slot when the name is slot<k>_<t>.jpg)
      floor/<device_id>/<t>.jpg          board lying on the floor

``<t>`` is the frame's effective capture time in hub nanoseconds: the last integer in the file
name stem (``123456789.jpg``, ``frame_000012_123456789.jpg``, ``slot4711_123456789.jpg``). A
stem starting with ``slot<k>_`` also gives the upload slot ``k`` (``X-KF-Slot``). A flat layout
``<frames>/<device_id>/<t>.jpg`` (no step folders) is also accepted; those frames are used for
both intrinsics and extrinsics. ``.jpg``, ``.jpeg`` and ``.png`` files are read.

The frames are fed through the same :class:`CalibrationSession` code path as live uploads; the
world frame comes from the floor frames (or is the provisional camera-0 frame), never from the
``initial`` calibration, which only provides intrinsics.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .session import CalibrationSession
from .store import BoardConfig, Calibration

__all__ = ["FrameFile", "scan_frames_dir", "calibrate_frames_dir", "build_arg_parser", "cli_main"]

_STEP_DIRS = ("intrinsics", "extrinsics", "floor")
_IMAGE_EXT = {".jpg", ".jpeg", ".png"}
_DEVICE_RE = re.compile(r"^[0-9a-fA-F]{1,16}$|^[A-Za-z0-9_.-]+$")
_SLOT_RE = re.compile(r"^slot(-?\d+)_")


@dataclass(frozen=True)
class FrameFile:
    step: str
    device_id: str
    t_hub_ns: int
    path: Path
    slot: int | None = None


def _timestamp(stem: str) -> int | None:
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else None


def _slot(stem: str) -> int | None:
    m = _SLOT_RE.match(stem)
    return int(m.group(1)) if m else None


def _scan_device_dirs(root: Path, step: str) -> list[FrameFile]:
    out = []
    for ddir in sorted(p for p in root.iterdir() if p.is_dir()):
        if not _DEVICE_RE.match(ddir.name):
            continue
        for f in sorted(ddir.iterdir()):
            if f.suffix.lower() in _IMAGE_EXT and f.is_file():
                t = _timestamp(f.stem)
                if t is not None:
                    out.append(FrameFile(step, ddir.name.lower(), t, f, _slot(f.stem)))
    return out


def scan_frames_dir(frames_dir: str | Path) -> tuple[list[FrameFile], dict]:
    """List the frames of a calibration folder and its optional metadata (``board``, ``cameras``)."""
    root = Path(frames_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    files: list[FrameFile] = []
    step_dirs = [root / s for s in _STEP_DIRS if (root / s).is_dir()]
    if step_dirs:
        for sd in step_dirs:
            files += _scan_device_dirs(sd, sd.name)
    else:
        files += _scan_device_dirs(root, "extrinsics")
    meta: dict = {}
    if (root / "board.json").is_file():
        meta["board"] = json.loads((root / "board.json").read_text())
    if (root / "cameras.json").is_file():
        meta["cameras"] = json.loads((root / "cameras.json").read_text())
    return files, meta


def calibrate_frames_dir(frames_dir: str | Path, board: BoardConfig | None = None, out_path: str | Path | None = None,
                         ref_device: str | None = None, floor: bool = True, refine_intrinsics: bool = False,
                         workers: int | None = None, initial: Calibration | None = None,
                         progress: Callable[[str], None] | None = None) -> tuple[Calibration, dict]:
    """Run intrinsics -> extrinsics -> floor on a saved frame folder.

    ``board`` defaults to ``board.json`` in the folder, then the SPEC default. Intrinsics come
    from the folder's views; phones without enough views fall back to ``initial`` (an existing
    calibration). Returns ``(calibration, report)``; writes ``out_path`` when given (with backups).
    Raises ``RuntimeError`` if no calibration could be computed.
    """
    say = progress or (lambda _m: None)
    files, meta = scan_frames_dir(frames_dir)
    if not files:
        raise RuntimeError(f"no frames found in {frames_dir}")
    if board is None:
        board = BoardConfig.from_json(meta.get("board")) if "board" in meta else BoardConfig()
    cams_meta = meta.get("cameras", {}) or {}
    data_dir = Path(out_path).parent if out_path is not None else Path(tempfile.gettempdir())
    report: dict = {"frames": len(files), "board": board.to_json()}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        session = CalibrationSession(board, data_dir, executor=pool, initial=initial,
                                     max_pending=1 << 30)
        for step in _STEP_DIRS:
            step_files = sorted((f for f in files if f.step == step), key=lambda f: (f.t_hub_ns, f.device_id))
            if not step_files:
                continue
            say(f"{step}: {len(step_files)} frames")
            session.set_step(step)
            for f in step_files:
                cm = cams_meta.get(f.device_id, {}) or {}
                session.add_frame(f.device_id, f.t_hub_ns, f.path.read_bytes(), None, cm.get("intrinsics_hint"),
                                  name=cm.get("name"), distortion_hint=cm.get("distortion_hint"), slot=f.slot,
                                  upright_deg=cm.get("upright_deg"))
            session.flush()
        session.set_step("idle")
        st = session.status()
        report["detections"] = {k: v["detected"] for k, v in st["cameras"].items()}
        # Intrinsics: phones with intrinsics-step views, and phones the initial calibration does not
        # cover (those are calibrated from whatever views they have). Otherwise keep the initial ones:
        # room-scale views alone usually give poorer intrinsics than a dedicated close-up session.
        report["intrinsics"] = {"ok": True, "cameras": {}}
        for did, cst in st["cameras"].items():
            init_cam = initial.by_device(did) if initial is not None else None
            covered = init_cam is not None and list(init_cam.image_size) == cst["image_size"]
            if cst["frames"]["intrinsics"] > 0 or not covered:
                r = session.compute_intrinsics(did)
                report["intrinsics"]["cameras"].update(r["cameras"])
                report["intrinsics"]["ok"] &= r["ok"]
            else:
                report["intrinsics"]["cameras"][did] = {"source": "initial", "rms_px": init_cam.intrinsics_rms_px,
                                                        "fx": float(init_cam.K[0, 0]), "views_used": 0}
        for did, r in report["intrinsics"]["cameras"].items():
            say(f"intrinsics {did}: " + (f"rms {r['rms_px']:.3f} px, {r['views_used']} views, fx {r['fx']:.1f}"
                                         if "error" not in r else f"FAILED: {r['error']}"))
        report["extrinsics"] = session.compute_extrinsics(ref_device=ref_device, refine_intrinsics=refine_intrinsics,
                                                          merge=False)
        if not report["extrinsics"].get("ok"):
            raise RuntimeError(f"extrinsic calibration failed: {report['extrinsics'].get('error')}")
        say(f"extrinsics: rms {report['extrinsics']['rms_px']:.3f} px over {report['extrinsics']['groups_used']} groups")
        if floor and "floor" in report["extrinsics"]:
            report["floor"] = report["extrinsics"]["floor"]
            if report["floor"].get("ok"):
                say(f"floor: board on the floor, rms {report['floor']['rms_px']:.3f} px")
            else:
                say(f"floor: FAILED: {report['floor'].get('error')}")
        calib = session.result()
        if calib is None:
            raise RuntimeError("no calibration result")
        if out_path is not None:
            report["saved"] = str(session.save(Path(out_path)))
            say(f"saved {report['saved']}")
        session.close()
    return calib, report


def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Arguments of ``kifive-hub calibrate`` (can extend an existing sub-parser)."""
    p = parser or argparse.ArgumentParser(prog="kifive-hub calibrate",
                                          description="Calibrate the cameras from a folder of saved calibration frames.")
    p.add_argument("--frames", required=True, help="folder with intrinsics/ extrinsics/ floor/ sub-folders")
    p.add_argument("--out", default=None, help="output calibration.json (default: <data-dir>/calibration.json)")
    p.add_argument("--data-dir", default=None, help="hub data dir (default: the frames folder)")
    p.add_argument("--board", default=None, help="board JSON file (default: <frames>/board.json or the SPEC default)")
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--square-mm", type=float, default=None, help="measured square size in mm")
    p.add_argument("--marker-mm", type=float, default=None, help="measured marker size in mm")
    p.add_argument("--dict", dest="dictionary", default=None)
    p.add_argument("--ref", default=None, help="device id of the reference camera")
    p.add_argument("--initial", default=None, help="existing calibration.json to take intrinsics from")
    p.add_argument("--no-floor", action="store_true", help="ignore floor frames")
    p.add_argument("--refine-intrinsics", action="store_true", help="also refine fx, fy, cx, cy, k1, k2 in the BA")
    p.add_argument("--workers", type=int, default=None, help="decode/detect threads")
    p.add_argument("--report", default=None, help="write the full JSON report here")
    p.add_argument("-q", "--quiet", action="store_true")
    return p


def cli_main(argv: list[str] | None = None) -> int:
    """``kifive-hub calibrate --frames <dir>``; returns a process exit code."""
    args = build_arg_parser().parse_args(argv)
    frames = Path(args.frames)
    board = None
    if args.board:
        board = BoardConfig.from_json(json.loads(Path(args.board).read_text()))
    if any(v is not None for v in (args.cols, args.rows, args.square_mm, args.marker_mm, args.dictionary)):
        base = board or (BoardConfig.from_json(json.loads((frames / "board.json").read_text()))
                         if (frames / "board.json").is_file() else BoardConfig())
        board = BoardConfig(cols=args.cols or base.cols, rows=args.rows or base.rows,
                            square_m=args.square_mm / 1000.0 if args.square_mm else base.square_m,
                            marker_m=args.marker_mm / 1000.0 if args.marker_mm else base.marker_m,
                            dictionary=args.dictionary or base.dictionary)
    out = Path(args.out) if args.out else Path(args.data_dir or frames) / "calibration.json"
    initial = Calibration.load(args.initial) if args.initial else None
    say = (lambda m: None) if args.quiet else (lambda m: print(m, flush=True))
    try:
        calib, report = calibrate_frames_dir(frames, board, out, ref_device=args.ref, floor=not args.no_floor,
                                             refine_intrinsics=args.refine_intrinsics, workers=args.workers,
                                             initial=initial, progress=say)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"kifive-hub calibrate: {e}", file=sys.stderr)
        return 1
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, default=str) + "\n")
    if not args.quiet:
        for cam in calib.cameras:
            c = cam.center_w
            print(f"{cam.device_id} {cam.name!r}: fx {cam.K[0, 0]:.1f} intr {cam.intrinsics_rms_px:.3f} px, "
                  f"extr {cam.extrinsics_rms_px:.3f} px, centre ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) m")
        print(f"world: {calib.world.get('method')}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(cli_main())
