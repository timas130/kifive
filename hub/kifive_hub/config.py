"""Hub configuration: dataclasses with documented defaults, ``hub.toml`` loading and the data dir.

Precedence (lowest to highest): the dataclass defaults below -> ``hub.toml`` -> command-line
options. The configuration file is found as follows: ``--config FILE``, else ``$KIFIVE_CONFIG``,
else ``<data_dir>/hub.toml`` when it exists (no file is fine: everything has a default).

The **data dir** holds ``hub.toml``, ``calibration.json`` (+ backups), ``models/``,
``recordings/``, ``snapshots/``, the persistent ``hub_id`` and ``dashboard.json`` (settings changed
from the dashboard, see :class:`DashboardSettings`). It is ``--data-dir``, else
``$KIFIVE_DATA_DIR``, else ``data_dir`` in an explicitly given config file, else ``~/.kifive``.

TOML layout (``hub/hub.example.toml`` lists every key with its default)::

    [hub]               name, id, layout_id, log_level
    [network]           bind, ports, beacon, sync ping rates, liveness timeout
    [phones]            CONFIG defaults sent to every phone (SPEC 4.4)
    [phones.overrides."<device_id>"]   per-phone CONFIG overrides
    [engine]            EngineConfig fields (SPEC 7), flat
    [outputs.livelink]  KFLL target (SPEC 10)
    [outputs.vmc]       VMC/OSC target (SPEC 11)
    [calibration]       wizard options; [calibration.board] = the ChArUco board (SPEC 9)
    [web]               dashboard push rates, upload limits
    [recording]         .kfrec directory

Unknown keys are reported as warnings (typos should not silently change behaviour) and
type errors raise :class:`ConfigError`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import secrets
import socket
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .calibration.store import BoardConfig
from .engine import EngineConfig
from .layouts import LAYOUTS
from .models import catalog_layout_id
from .protocol import PORT_BEACON, PORT_HTTP, PORT_LIVELINK, PORT_UDP, PORT_VMC

__all__ = [
    "CONFIG_FILE_NAME",
    "DEFAULT_DATA_DIR",
    "ENV_CONFIG",
    "ENV_DATA_DIR",
    "PHONE_CONFIG_KEYS",
    "PHONE_MODES",
    "PHONE_SETTING_RANGES",
    "CalibrationConfig",
    "ConfigError",
    "DashboardSettings",
    "HubConfig",
    "HubSection",
    "LiveLinkConfig",
    "NetworkConfig",
    "OutputsConfig",
    "PhoneDefaults",
    "RecordingConfig",
    "VmcConfig",
    "WebConfig",
    "check_phone_setting",
    "config_from_dict",
    "config_to_dict",
    "hub_identity",
    "load_config",
    "resolve_data_dir",
]

log = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("~/.kifive")
ENV_DATA_DIR = "KIFIVE_DATA_DIR"
ENV_CONFIG = "KIFIVE_CONFIG"
CONFIG_FILE_NAME = "hub.toml"
PHONE_MODES = ("idle", "preview", "track", "calibrate")
PROPORTIONS_MODES = ("standard", "actor")
#: Allowed values of the integer CONFIG settings ([phones], per-phone overrides, set_phone_config).
PHONE_SETTING_RANGES: dict[str, tuple[int, int]] = {
    "width": (64, 8192), "height": (64, 8192), "fps": (1, 240), "calib_interval_ms": (10, 60_000),
    "preview_interval_ms": (0, 60_000), "preview_max_width": (64, 8192), "jpeg_quality": (10, 100)}
#: Per-phone CONFIG overrides the dashboard's ``set_phone_config`` command accepts (and keeps in
#: ``dashboard.json``).
PHONE_CONFIG_KEYS = ("model_id", "width", "height", "fps", "preview_interval_ms", "calib_interval_ms")


class ConfigError(ValueError):
    """Invalid configuration value or file."""


def check_phone_setting(key: str, value: Any, layout_id: int, where: str = "") -> Any:
    """Validate one phone CONFIG setting (``[phones]`` key, per-phone override or dashboard
    ``set_phone_config``) and return the value to store. ``model_id`` must be a catalogue model of
    the hub's keypoint layout ``layout_id`` (models outside the catalogue cannot be checked here:
    the dashboard flags their FRAMEs); ``name`` is a display name. Raises :class:`ConfigError`."""
    where = where or key
    if key in PHONE_SETTING_RANGES:
        lo, hi = PHONE_SETTING_RANGES[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
            raise ConfigError(f"{where} must be an integer, got {value!r}")
        if not lo <= int(value) <= hi:
            raise ConfigError(f"{where} must be in [{lo}, {hi}], got {value!r}")
        return int(value)
    if key == "model_id":
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{where} must be a model id, got {value!r}")
        lay = catalog_layout_id(value.strip())
        if lay is not None and lay != layout_id:
            raise ConfigError(f"{where} {value!r} outputs keypoint layout {lay} but the hub fuses layout {layout_id}: "
                              f"set hub.layout_id = {lay} or choose a layout-{layout_id} model")
        return value.strip()
    if key == "name":
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string, got {value!r}")
        return value
    raise ConfigError(f"unknown phone setting {where!r}")


# ============================================================================================
# sections
# ============================================================================================


@dataclass
class HubSection:
    """``[hub]``: identity shown to phones and the dashboard."""

    name: str = ""                 # hub name in BEACON/CONFIG; "" = this computer's host name
    id: str = ""                   # 8 hex chars; "" = generated once and kept in <data_dir>/hub_id
    layout_id: int = 1             # keypoint layout the engine fuses (1 = COCO-WholeBody-133, 2 = Halpe-26)
    log_level: str = "info"        # debug | info | warning | error


@dataclass
class NetworkConfig:
    """``[network]``: sockets, discovery, clock sync and liveness (SPEC 3, 4.5, 4.6)."""

    bind: str = "0.0.0.0"          # address the UDP and HTTP servers bind to
    udp_port: int = PORT_UDP       # phone <-> hub UDP (0 = any free port, for tests)
    http_port: int = PORT_HTTP     # dashboard / uploads / models (0 = any free port)
    advertise_host: str = ""       # host put into CONFIG.http_base; "" = the local address facing each phone
    beacon: bool = True            # broadcast BEACON packets
    beacon_port: int = PORT_BEACON
    beacon_interval_s: float = 1.0
    beacon_targets: list[str] = field(default_factory=list)   # extra beacon destinations (unicast or broadcast IPs)
    phone_timeout_s: float = 3.0   # a phone is offline after this long without any packet
    sync_fast_hz: float = 10.0     # SYNC_PING rate during the first sync_fast_s after HELLO
    sync_fast_s: float = 10.0
    sync_slow_hz: float = 2.0      # SYNC_PING rate afterwards
    config_resend_s: float = 2.0   # re-send CONFIG while a phone's reported state differs from the desired mode


@dataclass
class PhoneDefaults:
    """``[phones]``: the CONFIG every phone receives (SPEC 4.4). ``overrides`` maps a device id to
    a table with any of these keys (except ``mode``) plus ``name`` (shown on the dashboard)."""

    mode: str = "idle"             # initial global mode: idle | preview | track | calibrate
    width: int = 1280
    height: int = 720
    fps: int = 60
    model_id: str = "rtmw-m-256"
    calib_interval_ms: int = 250
    preview_interval_ms: int = 500
    preview_max_width: int = 640
    jpeg_quality: int = 90
    overrides: dict[str, dict] = field(default_factory=dict)


@dataclass
class LiveLinkConfig:
    """``[outputs.livelink]``: KFLL stream to the Unreal plugin (SPEC 10)."""

    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = PORT_LIVELINK
    subject: str = "KiFive"
    face_subject: str = "KiFive_Face"   # "" = do not publish the face-only subject


@dataclass
class VmcConfig:
    """``[outputs.vmc]``: VMC protocol over OSC (SPEC 11)."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = PORT_VMC
    vrm0: bool = True              # VRM0 blend presets (A I U E O Blink ...)
    perfect_sync: bool = False     # also send the ARKit curve names
    send_upper_chest: bool = True


@dataclass
class OutputsConfig:
    livelink: LiveLinkConfig = field(default_factory=LiveLinkConfig)
    vmc: VmcConfig = field(default_factory=VmcConfig)


@dataclass
class CalibrationConfig:
    """``[calibration]``: wizard options; ``[calibration.board]`` is the printed board."""

    file: str = "calibration.json"          # relative to the data dir
    board: BoardConfig = field(default_factory=BoardConfig)
    record_frames: bool = False             # keep every calibration upload under <data_dir>/calib_frames/<time>/
    target_views: int = 25                  # intrinsics views per phone shown as the target
    min_views: int = 8                      # minimum views for calibrateCamera
    group_tolerance_ms: float = 15.0        # capture times closer than this form one synchronised board pose
    floor_origin: str = "board_origin"      # board_origin | board_center
    board_thickness_m: float = 0.0          # panel thickness when the board lies on the floor
    camera0_height_m: float = 1.5           # provisional world before the floor step
    feet_capture_s: float = 10.0            # "floor from feet": walking time recorded
    refine_capture_s: float = 30.0          # keypoint refinement: tracking time recorded


@dataclass
class WebConfig:
    """``[web]``: dashboard WebSocket push rates and upload limits (SPEC 5)."""

    status_hz: float = 4.0
    pose_hz: float = 30.0
    upload_max_mb: float = 16.0


@dataclass
class RecordingConfig:
    """``[recording]``: where ``.kfrec`` recordings go (relative to the data dir unless absolute)."""

    dir: str = "recordings"


@dataclass
class HubConfig:
    """The complete hub configuration."""

    data_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR.expanduser())
    hub: HubSection = field(default_factory=HubSection)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    phones: PhoneDefaults = field(default_factory=PhoneDefaults)
    engine: EngineConfig = field(default_factory=EngineConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    web: WebConfig = field(default_factory=WebConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    config_path: Path | None = None          # the file this was loaded from (None = defaults only)

    # ------------------------------------------------------------------ derived paths
    def _in_data_dir(self, p: str | Path) -> Path:
        p = Path(p).expanduser()
        return p if p.is_absolute() else Path(self.data_dir) / p

    @property
    def calibration_path(self) -> Path:
        return self._in_data_dir(self.calibration.file)

    @property
    def recordings_dir(self) -> Path:
        return self._in_data_dir(self.recording.dir)

    @property
    def snapshots_dir(self) -> Path:
        return Path(self.data_dir) / "snapshots"

    @property
    def calib_frames_dir(self) -> Path:
        return Path(self.data_dir) / "calib_frames"

    @property
    def dashboard_settings_path(self) -> Path:
        return Path(self.data_dir) / "dashboard.json"

    def validate(self) -> None:
        """Cross-field checks; raises :class:`ConfigError`."""
        if self.hub.layout_id not in LAYOUTS:
            raise ConfigError(f"hub.layout_id must be one of {sorted(LAYOUTS)}")
        if self.phones.mode not in PHONE_MODES:
            raise ConfigError(f"phones.mode must be one of {', '.join(PHONE_MODES)}")
        for name, port in (("network.udp_port", self.network.udp_port), ("network.http_port", self.network.http_port),
                           ("network.beacon_port", self.network.beacon_port),
                           ("outputs.livelink.port", self.outputs.livelink.port),
                           ("outputs.vmc.port", self.outputs.vmc.port)):
            if not 0 <= int(port) <= 65535:
                raise ConfigError(f"{name} out of range: {port}")
        if self.engine.output_fps <= 0 or self.engine.output_fps > 1000:
            raise ConfigError("engine.output_fps must be in (0, 1000]")
        for name, v in (("web.status_hz", self.web.status_hz), ("web.pose_hz", self.web.pose_hz),
                        ("network.sync_fast_hz", self.network.sync_fast_hz),
                        ("network.sync_slow_hz", self.network.sync_slow_hz),
                        ("network.beacon_interval_s", self.network.beacon_interval_s)):
            if v <= 0:
                raise ConfigError(f"{name} must be > 0")
        if self.engine.proportions_mode not in PROPORTIONS_MODES:
            raise ConfigError("engine.proportions_mode must be 'standard' or 'actor'")
        if self.calibration.board.rows % 2 == 0:
            raise ConfigError("calibration.board.rows must be odd (SPEC 9)")
        layout = self.hub.layout_id
        for k in (*PHONE_SETTING_RANGES, "model_id"):
            check_phone_setting(k, getattr(self.phones, k), layout, f"phones.{k}")
        for did, o in self.phones.overrides.items():
            try:
                int(did, 16)
            except ValueError:
                raise ConfigError(f"phones.overrides key {did!r} is not a hex device id") from None
            for k, v in o.items():
                if k in PHONE_SETTING_RANGES or k in ("model_id", "name"):
                    check_phone_setting(k, v, layout, f"phones.overrides.{did}.{k}")
                else:
                    log.warning("config: unknown key phones.overrides.%s.%s (ignored)", did, k)


@dataclass
class DashboardSettings:
    """Settings changed from the dashboard, kept in ``<data_dir>/dashboard.json`` and applied on top
    of ``hub.toml`` at start (so e.g. the Live Link target survives a restart). Delete the file to
    return to ``hub.toml``. The global phone mode is deliberately not persisted: a restarted hub
    starts in ``[phones] mode``."""

    livelink: dict = field(default_factory=dict)       # keys of LiveLinkConfig
    vmc: dict = field(default_factory=dict)            # keys of VmcConfig
    delay_ms: float | None = None                      # None = adaptive delay
    filter_strength: float = 1.0                       # 1 = SPEC filter parameters; > 1 smoother
    proportions_mode: str | None = None                # None = engine.proportions_mode
    phone_names: dict[str, str] = field(default_factory=dict)
    model_id: str | None = None                        # model of all phones; None = [phones] model_id
    # per-phone CONFIG overrides set with set_phone_config ({device_id: {key: value}}); they replace
    # those of [phones.overrides]; a null value removes that override (the phone gets the global value)
    phone_config: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> DashboardSettings:
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as e:
            log.warning("ignoring unreadable %s: %s", path, e)
            return cls()
        if not isinstance(d, dict):
            return cls()
        names = {f.name for f in dataclasses.fields(cls)}
        s = cls(**{k: v for k, v in d.items() if k in names})
        if not isinstance(s.livelink, dict):
            s.livelink = {}
        if not isinstance(s.vmc, dict):
            s.vmc = {}
        if not isinstance(s.phone_names, dict):
            s.phone_names = {}
        else:
            s.phone_names = {str(k): v for k, v in s.phone_names.items() if isinstance(v, str)}
        if not isinstance(s.model_id, str) or not s.model_id.strip():
            s.model_id = None
        if not isinstance(s.phone_config, dict):
            s.phone_config = {}
        else:
            s.phone_config = {str(k).lower(): dict(v) for k, v in s.phone_config.items() if isinstance(v, dict)}
        # a hand-edited (or older, NaN-holding) file must not break the engine at every start
        s.filter_strength = _finite_or(s.filter_strength, 1.0)
        if s.delay_ms is not None:
            s.delay_ms = _finite_or(s.delay_ms, None)
        if s.proportions_mode not in PROPORTIONS_MODES:
            s.proportions_mode = None
        return s

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(dataclasses.asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def apply_to(self, cfg: HubConfig) -> None:
        """Overlay the persisted output settings, the model of all phones and the per-phone CONFIG
        overrides onto ``cfg`` (engine settings are applied by the app). A value that is not valid
        for ``cfg`` (e.g. a model of another keypoint layout than ``hub.layout_id``) is skipped
        with a warning."""
        for target, values in ((cfg.outputs.livelink, self.livelink), (cfg.outputs.vmc, self.vmc)):
            for k, v in values.items():
                if hasattr(target, k):
                    try:
                        setattr(target, k, _coerce(v, type(getattr(target, k)), f"dashboard.{k}"))
                    except ConfigError as e:
                        log.warning("ignoring dashboard setting: %s", e)
        layout = cfg.hub.layout_id
        if self.model_id is not None:
            try:
                cfg.phones.model_id = check_phone_setting("model_id", self.model_id, layout, "dashboard.model_id")
            except ConfigError as e:
                log.warning("ignoring dashboard setting: %s", e)
        for did, values in self.phone_config.items():
            o = cfg.phones.overrides.setdefault(did, {})
            for k, v in values.items():
                if k not in PHONE_CONFIG_KEYS:
                    log.warning("ignoring dashboard setting phone_config.%s.%s (unknown key)", did, k)
                elif v is None:
                    o.pop(k, None)
                else:
                    try:
                        o[k] = check_phone_setting(k, v, layout, f"dashboard.phone_config.{did}.{k}")
                    except ConfigError as e:
                        log.warning("ignoring dashboard setting: %s", e)
            if not o:
                del cfg.phones.overrides[did]


def _finite_or(v: Any, default: Any) -> Any:
    """``float(v)`` when it is a finite number, else ``default``."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return default
    return float(v)


# ============================================================================================
# loading
# ============================================================================================


def resolve_data_dir(cli_value: str | Path | None = None, config_value: str | Path | None = None) -> Path:
    """``--data-dir`` > ``$KIFIVE_DATA_DIR`` > ``data_dir`` from an explicit config file > ``~/.kifive``."""
    for v in (cli_value, os.environ.get(ENV_DATA_DIR, "").strip() or None, config_value):
        if v:
            return Path(v).expanduser()
    return DEFAULT_DATA_DIR.expanduser()


_NONE_STRINGS = {"", "none", "null", "auto"}


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Check / convert a TOML value to the annotated type ``tp``."""
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if value is None or (isinstance(value, str) and value.strip().lower() in _NONE_STRINGS
                             and type(None) in typing.get_args(tp) and str not in args):
            return None
        errors = []
        for a in args:
            try:
                return _coerce(value, a, where)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(errors[0] if errors else f"{where}: invalid value {value!r}")
    if tp is Any:
        return value
    if dataclasses.is_dataclass(tp):
        if isinstance(value, tp):
            return value
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a table, got {type(value).__name__}")
        return _dataclass_from_dict(tp, value, where)
    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        args = typing.get_args(tp)
        item = args[0] if args else Any
        return [_coerce(v, item, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict or tp is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a table, got {type(value).__name__}")
        args = typing.get_args(tp)
        vt = args[1] if len(args) == 2 else Any
        return {str(k): _coerce(v, vt, f"{where}.{k}") for k, v in value.items()}
    if tp is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected true/false, got {value!r}")
    if tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    if tp is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"{where}: expected a string, got {value!r}")
    if tp is Path:
        if isinstance(value, (str, Path)):
            return Path(value).expanduser()
        raise ConfigError(f"{where}: expected a path string, got {value!r}")
    return value


def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _dataclass_from_dict(cls: type, d: dict, where: str, warnings: list[str] | None = None) -> Any:
    hints = _hints(cls)
    known = {f.name: f for f in dataclasses.fields(cls) if f.init}
    kwargs = {}
    for k, v in d.items():
        if k not in known:
            msg = f"unknown key {where + '.' if where else ''}{k}"
            if warnings is not None:
                warnings.append(msg)
            else:
                log.warning("config: %s (ignored)", msg)
            continue
        kwargs[k] = _coerce(v, hints[k], f"{where + '.' if where else ''}{k}")
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{where or 'config'}: {e}") from e


def config_from_dict(d: dict, data_dir: Path | None = None, *, warnings: list[str] | None = None) -> HubConfig:
    """Build a :class:`HubConfig` from a parsed TOML document (``data_dir`` key excluded)."""
    d = dict(d)
    d.pop("data_dir", None)
    sections = {f.name for f in dataclasses.fields(HubConfig)} - {"data_dir", "config_path"}
    kwargs: dict[str, Any] = {}
    hints = _hints(HubConfig)
    for k, v in d.items():
        if k not in sections:
            msg = f"unknown section or key {k!r}"
            if warnings is not None:
                warnings.append(msg)
            else:
                log.warning("config: %s (ignored)", msg)
            continue
        if not isinstance(v, dict):
            raise ConfigError(f"[{k}] must be a table")
        kwargs[k] = _dataclass_from_dict(hints[k], v, k, warnings)
    cfg = HubConfig(**kwargs)
    if data_dir is not None:
        cfg.data_dir = Path(data_dir).expanduser()
    cfg.phones.overrides = {str(k).lower(): dict(v) for k, v in cfg.phones.overrides.items()}
    cfg.validate()
    return cfg


def load_config(path: str | Path | None = None, data_dir: str | Path | None = None,
                *, warnings: list[str] | None = None) -> HubConfig:
    """Load the hub configuration (see module docstring for the search order)."""
    explicit = path or os.environ.get(ENV_CONFIG, "").strip() or None
    doc: dict = {}
    cfg_path: Path | None = None
    if explicit:
        cfg_path = Path(explicit).expanduser()
        if not cfg_path.is_file():
            raise ConfigError(f"config file not found: {cfg_path}")
        doc = _read_toml(cfg_path)
        ddir = resolve_data_dir(data_dir, doc.get("data_dir"))
    else:
        ddir = resolve_data_dir(data_dir)
        candidate = ddir / CONFIG_FILE_NAME
        if candidate.is_file():
            cfg_path = candidate
            doc = _read_toml(candidate)
            if "data_dir" in doc:
                msg = f"{candidate}: 'data_dir' inside the data dir's own hub.toml is ignored"
                if warnings is not None:
                    warnings.append(msg)
                else:
                    log.warning("config: %s", msg)
    cfg = config_from_dict(doc, ddir, warnings=warnings)
    cfg.config_path = cfg_path
    return cfg


def _read_toml(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    except OSError as e:
        raise ConfigError(f"{path}: {e}") from e


def _plain(v: Any) -> Any:
    if dataclasses.is_dataclass(v):
        return {f.name: _plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def config_to_dict(cfg: HubConfig) -> dict:
    """JSON-able view of the configuration (dashboard, diagnostics)."""
    return _plain(cfg)


# ============================================================================================
# identity
# ============================================================================================


def hub_identity(cfg: HubConfig) -> tuple[str, str]:
    """``(hub_id, hub_name)``: the configured values, else a random 8-hex id persisted in
    ``<data_dir>/hub_id`` and the host name."""
    hub_id = cfg.hub.id.strip().lower()
    if not hub_id:
        p = Path(cfg.data_dir) / "hub_id"
        try:
            hub_id = p.read_text(encoding="utf-8").strip().lower()
        except OSError:
            hub_id = ""
        if len(hub_id) != 8 or any(c not in "0123456789abcdef" for c in hub_id):
            hub_id = secrets.token_hex(4)
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(hub_id + "\n", encoding="utf-8")
            except OSError as e:
                log.warning("could not store the hub id in %s: %s", p, e)
    name = cfg.hub.name.strip() or socket.gethostname() or "kifive-hub"
    return hub_id, name
