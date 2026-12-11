"""``kifive-hub``: the hub's command line.

::

    kifive-hub [--data-dir DIR] [--config FILE] [-v|-q] <command> [options]

    run              start the hub (phones on UDP 39500, dashboard on http://<host>:39580/)
    sim              simulated phones + actor talking to a hub (no hardware needed)
    virtual-phone    use a webcam or a video file as a phone
    replay           replay a .kfrec recording into the fusion engine (and the outputs)
    board            write a printable ChArUco board (PNG + PDF)
    models           list / fetch / quantize the 2D keypoint models served to the phones
    export-skeleton  write KiFive.glb (the streamed skeleton, for import into Unreal)
    calibrate        calibrate offline from saved calibration frames
    config           print the effective configuration

Every command has its own ``--help``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .clock import now_s
from .config import ConfigError, HubConfig, config_to_dict, load_config
from .protocol import PORT_LIVELINK, PORT_UDP, PORT_VMC

__all__ = ["main", "COMMANDS", "replay_path"]

log = logging.getLogger("kifive_hub")

COMMANDS: dict[str, str] = {
    "run": "start the hub (phones on UDP 39500, dashboard on http://<host>:39580/)",
    "sim": "simulated phones + actor talking to a hub (no hardware needed)",
    "virtual-phone": "use a webcam or a video file as a phone",
    "replay": "replay a .kfrec recording into the fusion engine (and the outputs)",
    "board": "write a printable ChArUco board (PNG + PDF)",
    "models": "list / fetch / quantize the 2D keypoint models served to the phones",
    "export-skeleton": "write KiFive.glb (the streamed skeleton, for import into Unreal)",
    "calibrate": "calibrate offline from saved calibration frames",
    "config": "print the effective configuration",
}

_EPILOG = "commands:\n" + "\n".join(f"  {k:<16} {v}" for k, v in COMMANDS.items()) + """

Typical session:
  kifive-hub run --mode track            start the hub, open the dashboard URL it prints
  kifive-hub sim --install-gt            (another terminal) 3 simulated phones, calibrated
                                         (the hub's calibration.json is not changed)
  kifive-hub models fetch                fetch the default model for the phones

Data dir (calibration, models, recordings, hub.toml): --data-dir, $KIFIVE_DATA_DIR, ~/.kifive.
"""


def _host_port(s: str, default_port: int) -> tuple[str, int]:
    from .net.phone import parse_hub_address

    try:
        return parse_hub_address(s, default_port)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected HOST[:PORT], got {s!r}") from None


def _setup_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)


def _load(gargs: argparse.Namespace) -> HubConfig:
    warnings: list[str] = []
    cfg = load_config(gargs.config, gargs.data_dir, warnings=warnings)
    for w in warnings:
        log.warning("config: %s (ignored)", w)
    return cfg


def _run_async(coro: Any, *, fine_timers: bool = False) -> int:
    """Run ``coro``; with ``fine_timers`` at 1 ms timer resolution on Windows (as the hub has
    while it runs): the simulated and virtual phones pace 60 fps FRAMEs and answer clock-sync
    pings with asyncio timers, which otherwise end only on the 15.6 ms system timer tick there."""
    fine = False
    if fine_timers:
        from .app import set_timer_resolution

        fine = set_timer_resolution(True)
    try:
        return asyncio.run(coro) or 0
    except KeyboardInterrupt:
        return 130
    finally:
        if fine:
            set_timer_resolution(False)


# ============================================================================================ run
def _cmd_run(gargs: argparse.Namespace, argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="kifive-hub run", description=(
        "Start the hub: phone registry + clock sync (UDP), fusion engine, Live Link / VMC outputs and the "
        "dashboard (HTTP). Stop with Ctrl+C."))
    p.add_argument("--bind", help="address to bind (default from hub.toml: 0.0.0.0)")
    p.add_argument("--udp-port", type=int, help=f"phone UDP port (default {PORT_UDP})")
    p.add_argument("--http-port", type=int, help="dashboard / upload port (default 39580)")
    p.add_argument("--advertise-host", help="host the phones should use for HTTP (default: automatic)")
    p.add_argument("--mode", choices=("idle", "preview", "track", "calibrate"), help="initial phone mode")
    p.add_argument("--no-beacon", action="store_true", help="do not broadcast the discovery beacon")
    p.add_argument("--livelink", metavar="HOST[:PORT]", help=f"Live Link (KFLL) target (default 127.0.0.1:{PORT_LIVELINK})")
    p.add_argument("--no-livelink", action="store_true", help="disable the Live Link output")
    p.add_argument("--vmc", metavar="HOST[:PORT]", help=f"enable the VMC output to this target (port default {PORT_VMC})")
    p.add_argument("--fps", type=float, help="fusion / output rate (default 60)")
    p.add_argument("--layout", type=int, choices=(1, 2), help="keypoint layout to fuse (1 = COCO-WholeBody, 2 = Halpe-26)")
    p.add_argument("--record", nargs="?", const="", metavar="NAME", help="start recording raw input right away")
    p.add_argument("--no-calibration", action="store_true", help="start without loading calibration.json")
    a = p.parse_args(argv)
    cfg = _load(gargs)
    n = cfg.network
    if a.bind:
        n.bind = a.bind
    if a.udp_port is not None:
        n.udp_port = a.udp_port
    if a.http_port is not None:
        n.http_port = a.http_port
    if a.advertise_host:
        n.advertise_host = a.advertise_host
    if a.no_beacon:
        n.beacon = False
    if a.mode:
        cfg.phones.mode = a.mode
    if a.fps:
        cfg.engine.output_fps = a.fps
    if a.layout:
        cfg.hub.layout_id = a.layout
    cfg.validate()                                       # e.g. --layout against phones.model_id
    from .app import HubApp

    app = HubApp(cfg, load_calibration=not a.no_calibration)
    # command-line output options override hub.toml and the dashboard settings for this run
    if a.livelink or a.no_livelink:
        ll = cfg.outputs.livelink
        ll.enabled = not a.no_livelink
        if a.livelink:
            ll.host, ll.port = _host_port(a.livelink, PORT_LIVELINK)
    if a.vmc:
        cfg.outputs.vmc.enabled = True
        cfg.outputs.vmc.host, cfg.outputs.vmc.port = _host_port(a.vmc, PORT_VMC)
    app._make_outputs()

    async def go() -> int:
        await app.start()
        if a.record is not None:
            r = app.start_recording(a.record or None)
            if not r.get("ok"):
                log.error("recording: %s", r.get("error"))
        print(f"kifive hub {app.hub_name} running - dashboard: http://{_display_host(cfg)}:{app.http_port}/  "
              f"(UDP {app.udp.port}, data dir {cfg.data_dir}); Ctrl+C to stop", flush=True)
        ev = app.stop_event
        loop = asyncio.get_running_loop()
        import signal

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, ev.set)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        try:
            await ev.wait()
        finally:
            await app.stop()
        return 0

    return _run_async(go())


def _display_host(cfg: HubConfig) -> str:
    if cfg.network.advertise_host:
        return cfg.network.advertise_host
    if cfg.network.bind not in ("0.0.0.0", ""):
        return cfg.network.bind
    from .net.udp import local_ip_toward

    ip = local_ip_toward("192.0.2.1")
    return ip if ip else "127.0.0.1"


# ============================================================================================ sim
def _cmd_sim(gargs: argparse.Namespace, argv: list[str]) -> int:
    from .sim import SimConfig

    d = SimConfig()
    p = argparse.ArgumentParser(prog="kifive-hub sim", description=(
        "Simulated phones and a synthetic actor (walking in a circle, waving, finger curls, talking) that speak the "
        "real phone protocol to a hub: HELLO/STATUS, clock-sync pongs, 60 fps keypoint FRAMEs, preview JPEGs and, "
        "in calibrate mode, rendered ChArUco board JPEGs that follow the dashboard's calibration wizard. "
        "--install-gt gives the hub the true calibration so tracking works immediately; the hub's saved "
        "calibration.json stays as it is unless --save-gt is given (Revert in the dashboard goes back to it)."))
    p.add_argument("--hub", metavar="HOST[:PORT]", default=None, help=f"hub UDP address (default 127.0.0.1:{PORT_UDP})")
    p.add_argument("--discover", action="store_true", help="find the hub by its broadcast beacon")
    p.add_argument("--phones", type=int, default=d.phones, help=f"number of phones (default {d.phones})")
    p.add_argument("--seed", type=int, default=d.seed, help="random seed (rig, clocks, noise)")
    p.add_argument("--noise-px", type=float, default=d.noise_px, help=f"keypoint noise scale in px (default {d.noise_px})")
    p.add_argument("--outliers", type=float, default=d.outlier_prob, help="probability of a gross keypoint error")
    p.add_argument("--loss", type=float, default=d.loss, help=f"datagram loss probability (default {d.loss})")
    p.add_argument("--latency-ms", type=float, default=d.latency_ms, help="one-way network delay")
    p.add_argument("--jitter-ms", type=float, default=d.jitter_ms, help="mean exponential network jitter")
    p.add_argument("--radius", type=float, default=d.radius_m, help="camera circle radius in m")
    p.add_argument("--height", type=float, default=d.height_m, help="camera height in m")
    p.add_argument("--landscape", action="store_true", help="phones in landscape (default portrait)")
    p.add_argument("--board-step", choices=("follow", "intrinsics", "extrinsics", "floor", "none"), default=d.board_step,
                   help="calibration board behaviour: follow the hub's wizard step (default) or a fixed step")
    p.add_argument("--board-hold", type=float, default=d.board_hold_s, help="seconds the board is held still per pose")
    p.add_argument("--room-poses", type=int, default=d.room_poses, help="board poses in the extrinsics step")
    p.add_argument("--supersample", type=int, default=d.supersample, help="board render supersampling (1 or 2)")
    p.add_argument("--no-face", action="store_true", help="keep the face still")
    p.add_argument("--ts-unknown", metavar="I[,I...]", default="",
                   help="phones (0-based indices) whose camera timestamp source is UNKNOWN (uptime base)")
    p.add_argument("--ts-no-convert", action="store_true",
                   help="those phones send the uptime-base timestamps unconverted (an old app: bad_time on the hub)")
    p.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    p.add_argument("--gt-out", metavar="FILE", help="write the ground-truth calibration.json here")
    p.add_argument("--install-gt", action="store_true",
                   help="send the ground-truth calibration to the hub, which uses it until it restarts (tracking works "
                        "at once); its calibration.json is not changed")
    p.add_argument("--save-gt", action="store_true",
                   help="like --install-gt, and the hub also saves it as its calibration.json (the old file is kept "
                        "in calibration_backups/)")
    p.add_argument("--stats-every", type=float, default=5.0, help="print a status line every N s (0 = never)")
    p.add_argument("--t0-ns", type=int, default=None, help=argparse.SUPPRESS)       # tests: shared actor time origin
    a = p.parse_args(argv)
    try:
        ts_unknown = tuple(int(x) for x in a.ts_unknown.split(",") if x.strip())
    except ValueError:
        p.error(f"--ts-unknown: expected phone indices like 0,2, got {a.ts_unknown!r}")
    cfg = _load(gargs)

    async def run() -> int:
        from .net.phone import discover_hub
        from .sim import ActorConfig, Simulator

        if a.hub:
            host, port = _host_port(a.hub, PORT_UDP)
        elif a.discover:
            print("waiting for a hub beacon ...", flush=True)
            b = await discover_hub(10.0, cfg.network.beacon_port)
            if b is None:
                print("no hub found", file=sys.stderr)
                return 1
            host, port = b["host"], int(b.get("udp_port", PORT_UDP))
            print(f"found hub {b.get('hub_name')} at {host}:{port}", flush=True)
        else:
            host, port = "127.0.0.1", cfg.network.udp_port or PORT_UDP
        sc = SimConfig(phones=a.phones, seed=a.seed, hub_host=host, hub_port=port, radius_m=a.radius, height_m=a.height,
                       portrait=not a.landscape, noise_px=a.noise_px, outlier_prob=a.outliers, loss=a.loss,
                       latency_ms=a.latency_ms, jitter_ms=a.jitter_ms, board_step=a.board_step,
                       board_hold_s=a.board_hold, room_poses=a.room_poses, supersample=a.supersample, t0_ns=a.t0_ns,
                       ts_unknown=ts_unknown, ts_convert=not a.ts_no_convert, actor=ActorConfig(face=not a.no_face))
        # the simulator is timing-critical Python: hand the GIL back to the event loop sooner when
        # the JPEG render threads are busy (default switch interval 5 ms)
        sys.setswitchinterval(0.001)
        sim = Simulator(sc, cfg.calibration.board)
        if a.gt_out:
            print(f"ground truth written to {sim.write_ground_truth(a.gt_out)}", flush=True)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        import signal

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        await sim.start()
        print(f"simulating {len(sim.phones)} phones -> {host}:{port} (actor t0 {sim.t0_ns})", flush=True)
        try:
            if a.install_gt or a.save_gt:
                r = await sim.install_ground_truth(save=a.save_gt, timeout_s=15.0)
                if r.get("ok"):
                    print("ground-truth calibration installed on the hub" + (
                        " and saved as its calibration.json" if a.save_gt else " (not saved)"), flush=True)
                else:
                    print(f"could not install the ground truth: {r.get('error')}", flush=True)
            t_end = now_s() + a.duration if a.duration else None
            next_stats = now_s() + a.stats_every if a.stats_every > 0 else None
            while not stop.is_set():
                now = now_s()
                if t_end is not None and now >= t_end:
                    break
                if next_stats is not None and now >= next_stats:
                    next_stats = now + a.stats_every
                    parts = [f"{s['name']}: {s['state']} {s['frames_sent']} frames, {s['uploads_ok']} uploads"
                             for s in sim.stats().values()]
                    print(" | ".join(parts), flush=True)
                try:
                    await asyncio.wait_for(stop.wait(), 0.25)
                except TimeoutError:
                    pass
        finally:
            await sim.stop()
        return 0

    return _run_async(run(), fine_timers=True)


# ============================================================================================ virtual phone
def _cmd_virtual_phone(gargs: argparse.Namespace, argv: list[str]) -> int:
    from .models import DEFAULT_MODEL_ID

    p = argparse.ArgumentParser(prog="kifive-hub virtual-phone", description=(
        "Run the phone pipeline (detector + RTMW on ONNX Runtime, SPEC 4.7) on a webcam or a video file and speak "
        "the phone protocol to a hub, so a PC camera can stand in for a phone (calibration wizard included)."))
    p.add_argument("source", nargs="?", default="0", help="webcam index (default 0) or video file / URL")
    p.add_argument("--hub", metavar="HOST[:PORT]", default=None, help=f"hub UDP address (default 127.0.0.1:{PORT_UDP})")
    p.add_argument("--discover", action="store_true", help="find the hub by its broadcast beacon")
    p.add_argument("--name", default="", help="name shown in the dashboard")
    p.add_argument("--device-id", default="", help="16 hex chars (default: derived from host + source)")
    p.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"model id to start with (default {DEFAULT_MODEL_ID})")
    p.add_argument("--upright", type=float, default=0.0, help="rotation that makes the person upright (0/90/180/270)")
    p.add_argument("--loop", action="store_true", help="loop a video file")
    p.add_argument("--capture-latency-ms", type=float, default=30.0, help="capture -> read() latency to subtract")
    p.add_argument("--fov", type=float, default=70.0, help="horizontal FOV for the intrinsics hint (0 = none)")
    p.add_argument("--threads", type=int, default=None, help="ONNX Runtime threads")
    p.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    a = p.parse_args(argv)
    cfg = _load(gargs)
    try:
        import onnxruntime  # noqa: F401  (the phone pipeline runs on it)
    except ImportError as e:
        from .models import missing_dependency_message

        print(f"kifive-hub virtual-phone: {missing_dependency_message(e)}", file=sys.stderr)
        return 2

    async def run() -> int:
        from .net.phone import discover_hub
        from .virtual_phone import VirtualPhone, VirtualPhoneConfig

        if a.hub:
            hub = _host_port(a.hub, PORT_UDP)
        elif a.discover:
            b = await discover_hub(10.0, cfg.network.beacon_port)
            if b is None:
                print("no hub found", file=sys.stderr)
                return 1
            hub = (b["host"], int(b.get("udp_port", PORT_UDP)))
        else:
            hub = ("127.0.0.1", cfg.network.udp_port or PORT_UDP)
        vp = VirtualPhone(VirtualPhoneConfig(source=a.source, hub=hub, name=a.name, device_id=a.device_id,
                                             model_id=a.model, data_dir=cfg.data_dir, upright_deg=a.upright,
                                             loop=a.loop, capture_latency_ms=a.capture_latency_ms, threads=a.threads,
                                             fov_deg=a.fov))
        try:
            await vp.start()
        except RuntimeError as e:
            print(f"kifive-hub virtual-phone: {e}", file=sys.stderr)
            return 1
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        import signal

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        t_end = now_s() + a.duration if a.duration else None
        try:
            while not stop.is_set() and not vp.finished:
                if t_end is not None and now_s() >= t_end:
                    break
                try:
                    await asyncio.wait_for(stop.wait(), 0.25)
                except TimeoutError:
                    pass
        finally:
            await vp.stop()
        print(f"virtual phone {vp.name}: {vp.frames_sent} frames sent, {vp.uploads_ok} uploads", flush=True)
        return 0

    return _run_async(run(), fine_timers=True)


# ============================================================================================ replay
def _cmd_replay(gargs: argparse.Namespace, argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="kifive-hub replay", description=(
        "Replay a .kfrec recording (raw phone packets + calibration) into a fresh fusion engine, at real speed or "
        "as fast as possible, optionally streaming to Live Link / VMC or saving the solved poses."))
    p.add_argument("file", help=".kfrec file; a name that is not a file is looked up in the recordings directory "
                               "(.kfrec may be left out)")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time (default), 2 = twice as fast")
    p.add_argument("--max-speed", action="store_true", help="as fast as possible")
    p.add_argument("--calibration", metavar="FILE", help="use this calibration.json instead of the recorded one")
    p.add_argument("--livelink", metavar="HOST[:PORT]", help="stream the result to Live Link (KFLL)")
    p.add_argument("--vmc", metavar="HOST[:PORT]", help="stream the result over VMC")
    p.add_argument("--fps", type=float, default=None, help="fusion rate (default: recorded engine setting)")
    p.add_argument("--out", metavar="FILE.npz", help="save timestamps, joints, bone transforms and curves")
    p.add_argument("--info", action="store_true", help="only print what the recording contains")
    a = p.parse_args(argv)
    cfg = _load(gargs)
    from .recorder import RecordingReader, replay

    path = replay_path(a.file, cfg.recordings_dir)
    try:
        reader = RecordingReader(path)
    except (OSError, ValueError) as e:
        print(f"kifive-hub replay: {e}", file=sys.stderr)
        return 1
    if a.info:
        print(json.dumps(reader.summary(), indent=2))
        return 0
    calib = None
    if a.calibration:
        from .calibration.store import Calibration

        calib = Calibration.load(a.calibration)
    outputs: list[Any] = []
    if a.livelink:
        from .outputs.livelink import LiveLinkOutput

        h, pt = _host_port(a.livelink, PORT_LIVELINK)
        outputs.append(LiveLinkOutput(h, pt, cfg.outputs.livelink.subject, cfg.outputs.livelink.face_subject or None))
    if a.vmc:
        from .outputs.vmc import VmcOutput

        h, pt = _host_port(a.vmc, PORT_VMC)
        outputs.append(VmcOutput(h, pt))
    rows: dict[str, list] = {k: [] for k in ("t", "joints", "joint_conf", "local_rot", "local_pos", "global_rot",
                                              "global_pos", "curves")}

    def on_pose(res: Any) -> None:
        for o in outputs:
            o.send(res)
        if a.out:
            rows["t"].append(res.timestamp_ns)
            rows["joints"].append(res.joints_w)
            rows["joint_conf"].append(res.joint_conf)
            rows["local_rot"].append(res.bone_local_rot)
            rows["local_pos"].append(res.bone_local_pos)
            rows["global_rot"].append(res.bone_global_rot)
            rows["global_pos"].append(res.bone_global_pos)
            rows["curves"].append(res.curve_values)

    if reader.calibration is None and calib is None:
        print("note: the recording starts without a calibration; poses appear from the first calibration record "
              "on (or pass --calibration FILE)", file=sys.stderr)
    import threading

    stop = threading.Event()
    try:
        _, stats = replay(reader, speed=0.0 if a.max_speed else a.speed, output_fps=a.fps, calibration=calib,
                          on_pose=on_pose, stop=stop)
    except KeyboardInterrupt:
        stop.set()
        return 130
    finally:
        for o in outputs:
            o.close()
    print(json.dumps(stats.to_json(), indent=2))
    if a.out:
        import numpy as np

        from .skeleton import BONES, CURVE_NAMES

        np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in rows.items()}, bones=np.array(BONES),
                            curve_names=np.array(CURVE_NAMES))
        print(f"saved {len(rows['t'])} poses to {a.out}")
    return 0


def replay_path(name: str, recordings_dir: Path) -> Path:
    """The recording ``kifive-hub replay NAME`` means: ``NAME`` itself when it exists, else (for a
    relative name) ``<recordings_dir>/NAME`` or ``<recordings_dir>/NAME.kfrec``; ``NAME`` when none
    exists (the reader then reports it)."""
    path = Path(name)
    if path.exists() or path.is_absolute():
        return path
    for alt in (recordings_dir / name, recordings_dir / (name + ".kfrec")):
        if alt.is_file():
            return alt
    return path


# ============================================================================================ misc
def _cmd_export_skeleton(gargs: argparse.Namespace, argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="kifive-hub export-skeleton", description=(
        "Write the KiFive skeleton (64 UE5-Mannequin-named bones, T-pose, SPEC 8) with a simple skinned body mesh as "
        "a binary glTF for Unreal's importer; the streamed rest pose equals its reference pose."))
    p.add_argument("--out", default="KiFive.glb", help="output file (default KiFive.glb)")
    p.add_argument("--no-mesh", action="store_true", help="skeleton only (Unreal needs a mesh to import a skeleton)")
    a = p.parse_args(argv)
    from .gltf_export import export_glb

    info = export_glb(a.out, with_mesh=not a.no_mesh)
    print(f"wrote {info['path']}: {info['bones']} bones, {info['vertices']} vertices, {info['bytes']} bytes")
    return 0


def _cmd_config(gargs: argparse.Namespace, argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="kifive-hub config", description="Print the effective configuration as JSON.")
    p.parse_args(argv)
    cfg = _load(gargs)
    d = config_to_dict(cfg)
    d["_paths"] = {"config": None if cfg.config_path is None else str(cfg.config_path),
                   "calibration": str(cfg.calibration_path), "recordings": str(cfg.recordings_dir),
                   "dashboard_settings": str(cfg.dashboard_settings_path)}
    print(json.dumps(d, indent=2))
    return 0


def _cmd_board(gargs: argparse.Namespace, argv: list[str]) -> int:
    from .calibration import board

    return board.cli_main(argv)


def _cmd_models(gargs: argparse.Namespace, argv: list[str]) -> int:
    from . import models
    from .config import resolve_data_dir

    data_dir = gargs.data_dir
    if data_dir is None and gargs.config is None:
        data_dir = resolve_data_dir(None)
    elif data_dir is None:
        data_dir = _load(gargs).data_dir
    return models.cli_main(argv, data_dir=data_dir)


def _cmd_calibrate(gargs: argparse.Namespace, argv: list[str]) -> int:
    from .calibration import offline

    if not any(x in ("--out", "--data-dir") or x.startswith(("--out=", "--data-dir=")) for x in argv) and \
            not any(x in ("-h", "--help") for x in argv):
        cfg = _load(gargs)
        argv = [*argv, "--out", str(cfg.calibration_path)]
    return offline.cli_main(argv)


_DISPATCH = {
    "run": _cmd_run,
    "sim": _cmd_sim,
    "virtual-phone": _cmd_virtual_phone,
    "replay": _cmd_replay,
    "board": _cmd_board,
    "models": _cmd_models,
    "export-skeleton": _cmd_export_skeleton,
    "calibrate": _cmd_calibrate,
    "config": _cmd_config,
}


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``kifive-hub`` console script."""
    parser = argparse.ArgumentParser(prog="kifive-hub", description=(
        "kifive hub: markerless multi-phone motion capture -> Unreal Live Link (and VMC)."),
        epilog=_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=None, help="data directory (default $KIFIVE_DATA_DIR or ~/.kifive)")
    parser.add_argument("--config", default=None, help="hub.toml to use (default <data-dir>/hub.toml, $KIFIVE_CONFIG)")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="more log output (-vv: debug)")
    parser.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")
    parser.add_argument("--version", action="version", version=f"kifive-hub {__version__}")
    parser.add_argument("command", nargs="?", choices=list(COMMANDS), metavar="command", help="see below")
    parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    gargs = parser.parse_args(argv)
    if gargs.command is None:
        parser.print_help()
        return 0
    level = "warning" if gargs.quiet else "debug" if gargs.verbose >= 2 else "info"
    if not gargs.quiet and gargs.verbose == 0 and gargs.command not in ("board", "models", "calibrate", "config",
                                                                        "export-skeleton", "replay"):
        try:
            level = load_config(gargs.config, gargs.data_dir, warnings=[]).hub.log_level
        except ConfigError:
            level = "info"
    elif gargs.command in ("config", "export-skeleton", "replay") and not gargs.verbose:
        level = "warning"
    _setup_logging(level)
    try:
        return int(_DISPATCH[gargs.command](gargs, list(gargs.args)) or 0)
    except ConfigError as e:
        print(f"kifive-hub: configuration error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
