"""Hub configuration: defaults, hub.toml parsing, the example file, data dir resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kifive_hub.config import (
    ConfigError,
    DashboardSettings,
    HubConfig,
    config_from_dict,
    config_to_dict,
    hub_identity,
    load_config,
    resolve_data_dir,
)

EXAMPLE = Path(__file__).resolve().parent.parent / "hub.example.toml"


def test_example_file_documents_exactly_the_defaults(tmp_path: Path) -> None:
    warnings: list[str] = []
    cfg = load_config(EXAMPLE, data_dir=tmp_path, warnings=warnings)
    assert warnings == []
    default = HubConfig(data_dir=tmp_path)
    default.config_path = cfg.config_path
    assert cfg == default
    # and every section / key of the dataclasses appears in the example
    text = EXAMPLE.read_text()

    def walk(d: dict, path: str) -> None:
        for key, v in d.items():
            if isinstance(v, dict) and key != "overrides":
                walk(v, f"{path}.{key}")
            elif key != "overrides":
                assert f"\n{key} =" in text, f"{path}.{key} missing from hub.example.toml"

    walk({k: v for k, v in config_to_dict(default).items() if k not in ("data_dir", "config_path")}, "")


def test_defaults_match_spec() -> None:
    c = HubConfig()
    assert (c.network.udp_port, c.network.http_port, c.network.beacon_port) == (39500, 39580, 39501)
    assert (c.outputs.livelink.port, c.outputs.vmc.port) == (39600, 39539)
    assert c.outputs.livelink.subject == "KiFive" and c.outputs.livelink.face_subject == "KiFive_Face"
    assert not c.outputs.vmc.enabled
    assert (c.network.sync_fast_hz, c.network.sync_fast_s, c.network.sync_slow_hz, c.network.phone_timeout_s) == (10, 10, 2, 3)
    assert c.phones.calib_interval_ms == 250 and c.phones.preview_interval_ms == 500 and c.phones.model_id == "rtmw-m-256"
    b = c.calibration.board
    assert (b.cols, b.rows, b.square_m, b.marker_m, b.dictionary) == (7, 5, 0.110, 0.082, "DICT_4X4_50")
    assert c.engine.output_fps == 60.0


def test_toml_values_types_and_unknown_keys(tmp_path: Path) -> None:
    (tmp_path / "hub.toml").write_text("""
[hub]
name = "studio"
layout_id = 2
[network]
udp_port = 40000
beacon_targets = ["192.168.50.255"]
[phones]
mode = "track"
fps = 30
model_id = "rtmpose-m-halpe26"   # layout 2, like hub.layout_id
[phones.overrides."9F3C2A1B7D4E5F60"]
name = "Phone A"
model_id = "rtmpose-m-halpe26-a16w8"
[engine]
output_fps = 50          # int-valued floats and ints are both accepted
delay_max_ms = 120
max_reproj_px = 20
typo_key = 1
[outputs.livelink]
host = "10.0.0.5"
[calibration.board]
square_m = 0.0805
marker_m = 0.06
rows = 7
[nonsense]
x = 1
""")
    warnings: list[str] = []
    cfg = load_config(data_dir=tmp_path, warnings=warnings)
    assert cfg.config_path == tmp_path / "hub.toml"
    assert cfg.hub.name == "studio" and cfg.hub.layout_id == 2
    assert cfg.network.udp_port == 40000 and cfg.network.beacon_targets == ["192.168.50.255"]
    assert cfg.phones.mode == "track" and cfg.phones.fps == 30
    assert cfg.phones.overrides == {"9f3c2a1b7d4e5f60": {"name": "Phone A", "model_id": "rtmpose-m-halpe26-a16w8"}}
    assert cfg.engine.output_fps == 50.0 and isinstance(cfg.engine.output_fps, float)
    assert cfg.engine.max_reproj_px == 20.0
    assert cfg.outputs.livelink.host == "10.0.0.5" and cfg.outputs.livelink.port == 39600
    assert cfg.calibration.board.square_m == 0.0805 and cfg.calibration.board.rows == 7
    assert any("typo_key" in w for w in warnings) and any("nonsense" in w for w in warnings)
    assert cfg.calibration_path == tmp_path / "calibration.json"
    assert cfg.recordings_dir == tmp_path / "recordings"


@pytest.mark.parametrize("doc, match", [
    ({"network": {"udp_port": "39500"}}, "integer"),
    ({"network": {"beacon": 1}}, "true/false"),
    ({"phones": {"mode": "dance"}}, "phones.mode"),
    ({"hub": {"layout_id": 9}}, "layout_id"),
    ({"engine": {"output_fps": 0}}, "output_fps"),
    ({"calibration": {"board": {"rows": 6}}}, "odd"),
    ({"phones": {"overrides": {"not-hex": {}}}}, "hex device id"),
    ({"network": []}, "table"),
    ({"outputs": {"livelink": {"port": 70000}}}, "out of range"),
    # the phones' model must output the keypoint layout the engine fuses (else every FRAME is dropped)
    ({"phones": {"model_id": "rtmpose-m-halpe26"}}, "layout 2 but the hub fuses layout 1"),
    ({"hub": {"layout_id": 2}}, "rtmw-m-256.*layout 1 but the hub fuses layout 2"),
    ({"phones": {"overrides": {"ab": {"model_id": "rtmpose-m-halpe26-a16w8"}}}}, "overrides.ab.model_id"),
    ({"phones": {"overrides": {"ab": {"fps": "60fps"}}}}, "overrides.ab.fps must be an integer"),
    ({"phones": {"fps": 0}}, r"phones.fps must be in \[1, 240\]"),
])
def test_invalid_values_raise(doc: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        config_from_dict(doc)


def test_max_reproj_auto_and_bad_toml(tmp_path: Path) -> None:
    cfg = config_from_dict({"engine": {"max_reproj_px": "auto"}})
    assert cfg.engine.max_reproj_px is None
    bad = tmp_path / "bad.toml"
    bad.write_text("[hub\nname=")
    with pytest.raises(ConfigError):
        load_config(bad)
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")


def test_data_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KIFIVE_DATA_DIR", raising=False)
    monkeypatch.delenv("KIFIVE_CONFIG", raising=False)
    assert resolve_data_dir() == Path("~/.kifive").expanduser()
    assert resolve_data_dir(config_value=tmp_path / "c") == tmp_path / "c"
    monkeypatch.setenv("KIFIVE_DATA_DIR", str(tmp_path / "env"))
    assert resolve_data_dir(config_value=tmp_path / "c") == tmp_path / "env"
    assert resolve_data_dir(tmp_path / "cli", tmp_path / "c") == tmp_path / "cli"
    # data_dir inside an explicit config file is honoured (below --data-dir and the env var)
    monkeypatch.delenv("KIFIVE_DATA_DIR")
    f = tmp_path / "x.toml"
    # a TOML literal string: a Windows path's backslashes are not escapes there
    f.write_text(f"data_dir = '{tmp_path / 'fromfile'}'\n[hub]\nname = \"n\"\n")
    assert load_config(f).data_dir == tmp_path / "fromfile"
    assert load_config(f, data_dir=tmp_path / "cli").data_dir == tmp_path / "cli"
    monkeypatch.setenv("KIFIVE_CONFIG", str(f))
    assert load_config().hub.name == "n"


def test_dashboard_settings_roundtrip_and_overlay(tmp_path: Path) -> None:
    p = tmp_path / "dashboard.json"
    s = DashboardSettings(livelink={"host": "10.1.1.1", "port": 41000, "bogus": 1}, delay_ms=55.0, filter_strength=2.0,
                          phone_names={"00000000000000aa": "Left"})
    s.save(p)
    s2 = DashboardSettings.load(p)
    assert s2 == s
    cfg = HubConfig(data_dir=tmp_path)
    s2.apply_to(cfg)
    assert cfg.outputs.livelink.host == "10.1.1.1" and cfg.outputs.livelink.port == 41000
    p.write_text("{not json")
    assert DashboardSettings.load(p) == DashboardSettings()
    assert DashboardSettings.load(tmp_path / "none.json") == DashboardSettings()


def test_hub_identity_is_persistent(tmp_path: Path) -> None:
    cfg = HubConfig(data_dir=tmp_path)
    hid, name = hub_identity(cfg)
    assert len(hid) == 8 and int(hid, 16) >= 0 and name
    assert hub_identity(cfg)[0] == hid
    assert (tmp_path / "hub_id").read_text().strip() == hid
    cfg.hub.id, cfg.hub.name = "C0FFEE12", "studio-pc"
    assert hub_identity(cfg) == ("c0ffee12", "studio-pc")
    json.dumps(config_to_dict(cfg))


def test_dashboard_settings_with_non_finite_values_load_as_defaults(tmp_path: Path) -> None:
    """An older hub stored NaN (Python's json writes it); a hand edit may put anything there."""
    p = tmp_path / "dashboard.json"
    p.write_text('{"filter_strength": NaN, "delay_ms": Infinity, "proportions_mode": "giant", '
                 '"phone_names": {"00000000000000aa": "Left", "00000000000000bb": 7}}')
    s = DashboardSettings.load(p)
    assert s.filter_strength == 1.0 and s.delay_ms is None and s.proportions_mode is None
    assert s.phone_names == {"00000000000000aa": "Left"}
    p.write_text('{"filter_strength": "x", "delay_ms": "60"}')
    s = DashboardSettings.load(p)
    assert s.filter_strength == 1.0 and s.delay_ms is None
    p.write_text('{"filter_strength": 2, "delay_ms": 80}')
    s = DashboardSettings.load(p)
    assert s.filter_strength == 2.0 and s.delay_ms == 80.0
    s.filter_strength = float("nan")
    with pytest.raises(ValueError):                      # never written again
        s.save(p)


def test_dashboard_model_choices_overlay_hub_toml(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    a, b, c = "00000000000000aa", "00000000000000bb", "00000000000000cc"
    p = tmp_path / "dashboard.json"
    s = DashboardSettings(model_id="rtmw-l-256",
                          phone_config={a: {"model_id": None, "fps": 30}, b: {"model_id": "rtmw-m-256-a16w8"},
                                        c: {"model_id": "rtmpose-m-halpe26", "exposure": 1, "width": 10}})
    s.save(p)
    s2 = DashboardSettings.load(p)
    assert s2 == s
    cfg = config_from_dict({"phones": {"overrides": {a: {"model_id": "rtmw-l-384", "name": "Left"}}}}, tmp_path)
    with caplog.at_level("WARNING", logger="kifive_hub.config"):
        s2.apply_to(cfg)
    assert cfg.phones.model_id == "rtmw-l-256"
    # null removes the hub.toml override; invalid values (layout, range) and unknown keys are skipped
    assert cfg.phones.overrides == {a: {"name": "Left", "fps": 30}, b: {"model_id": "rtmw-m-256-a16w8"}}
    text = caplog.text
    assert "layout 2" in text and "phone_config.00000000000000cc.exposure" in text and "must be in [64" in text
    # a model of another layout than hub.layout_id is not applied
    cfg2 = config_from_dict({"hub": {"layout_id": 2}, "phones": {"model_id": "rtmpose-m-halpe26"}}, tmp_path)
    DashboardSettings(model_id="rtmw-l-256").apply_to(cfg2)
    assert cfg2.phones.model_id == "rtmpose-m-halpe26"
    # hand edits of the wrong type load as "not set"
    p.write_text('{"model_id": 5, "phone_config": [1]}')
    assert DashboardSettings.load(p) == DashboardSettings()
    p.write_text('{"model_id": " ", "phone_config": {"00000000000000AA": {"fps": 24}, "x": 3}}')
    s3 = DashboardSettings.load(p)
    assert s3.model_id is None and s3.phone_config == {a: {"fps": 24}}
