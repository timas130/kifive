"""HTTP / WebSocket server of the hub (SPEC 5), built on aiohttp.

=====================================  =========================================================
``GET /``                              dashboard (``kifive_hub/web/index.html``)
``GET /static/...``                    dashboard assets
``GET /ws``                            WebSocket: server sends ``{"type": "hello"}`` (skeleton for
                                       the 3D view) then ``status`` at ``web.status_hz`` and
                                       ``pose`` at ``web.pose_hz``; the client sends
                                       ``{"type": "command", "id": n, "cmd": ...}`` and gets
                                       ``{"type": "result", "id": n, ...}``
``POST /api/phones/{id}/frame``        JPEG upload (``X-KF-*`` headers), 204
``GET /api/phones/{id}/preview.jpg``   latest JPEG of a phone
``GET /api/state``                     full hub state
``GET /api/skeleton``                  bones, parents, keypoint names and overlay edges
``POST /api/command``                  the WebSocket commands as JSON over HTTP
``GET /api/calibration``               wizard progress + calibration in use
``POST /api/calibration/{action}``     wizard actions: ``step`` (``{"step": ...}``),
                                       ``intrinsics``, ``extrinsics``, ``floor`` (board),
                                       ``feet``, ``refine``, ``cancel_capture``, ``apply``,
                                       ``save``, ``revert``, ``reset``, ``load``
                                       (``{"calibration": {...}}`` or ``{"file": name}``,
                                       optional ``"save": true``)
``GET /api/calibration/overlay/{id}``  ChArUco corners of a phone's latest detection
``GET /api/calibration/file``          the calibration in use as ``calibration.json``
``GET /api/calibration/files``         ``calibration.json`` and its backups (newest first),
                                       the names ``load`` accepts as ``file``
``GET /api/recordings``                ``.kfrec`` files in the recordings directory
``GET /api/config``                    effective configuration (read only)
``GET /models/index.json``             model catalogue of the models present (SPEC 5.2)
``GET /models/{model_id}/{file}``      ``pose.onnx``, ``det.onnx``, ``meta.json``
=====================================  =========================================================

The API has no authentication (a trusted LAN), but a web page in the operator's browser must not
drive it: every request that changes state (all ``POST`` and the ``/ws`` upgrade) is refused with
403 when it carries an ``Origin`` other than the hub's own (browsers always send one; phones and
scripts send none), and ``POST /api/command`` / ``/api/calibration/*`` bodies must be
``application/json`` (415), which a cross-site "simple" request cannot send. Dashboard commands
run as hub tasks: closing the dashboard does not cancel a running calibration step.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import WSMsgType, web
from yarl import URL

from .. import models as M
from ..config import config_to_dict

if TYPE_CHECKING:  # pragma: no cover
    from ..app import HubApp

__all__ = ["WEB_DIR", "create_app", "same_origin", "start_http"]

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
HUB_KEY: web.AppKey = web.AppKey("hub", object)

_NO_STORE = {"Cache-Control": "no-store"}
#: Seconds in-flight requests (model downloads, captures) get when the hub stops.
SHUTDOWN_TIMEOUT_S = 2.0


def _hub(request: web.Request) -> HubApp:
    return request.app[HUB_KEY]  # type: ignore[return-value]


def _json(data: Any, status: int = 200) -> web.Response:
    return web.Response(text=json.dumps(data, separators=(",", ":")), status=status,
                        content_type="application/json", headers=_NO_STORE)


def same_origin(request: web.Request) -> bool:
    """``True`` without an ``Origin`` header (phones, scripts) or when it names this server."""
    origin = request.headers.get("Origin")
    if origin is None:
        return True
    try:
        o = URL(origin)
        here = request.url
        return (o.scheme in ("http", "https") and (o.host or "").lower() == (here.host or "").lower()
                and o.port == here.port)
    except ValueError:
        return False


@web.middleware
async def guard_state_changes(request: web.Request, handler: Any) -> web.StreamResponse:
    """Cross-site protection (see module docstring)."""
    if request.method == "POST" or request.path == "/ws":
        if not same_origin(request):
            raise web.HTTPForbidden(text="cross-origin request refused")
        if request.method == "POST" and request.path.startswith(("/api/command", "/api/calibration/")) \
                and request.can_read_body and request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(text="the body must be application/json")
    return await handler(request)


async def _body_json(request: web.Request) -> dict:
    if not request.can_read_body:
        return {}
    try:
        data = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        raise web.HTTPBadRequest(text="body is not valid JSON") from None
    if not isinstance(data, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    return data


# ---------------------------------------------------------------------------------- dashboard
async def index(request: web.Request) -> web.StreamResponse:
    p = WEB_DIR / "index.html"
    if not p.is_file():
        return web.Response(text="dashboard files are missing", status=500)
    return web.FileResponse(p, headers={"Cache-Control": "no-cache"})


async def favicon(request: web.Request) -> web.StreamResponse:
    p = WEB_DIR / "favicon.svg"
    if p.is_file():
        return web.FileResponse(p)
    raise web.HTTPNotFound()


async def ws_handler(request: web.Request) -> web.StreamResponse:
    hub = _hub(request)
    ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=1 << 20)
    await ws.prepare(request)
    hub.ws_clients.add(ws)

    async def run_command(data: dict) -> None:
        res = await hub.command(data)
        if not ws.closed:
            try:
                await ws.send_str(json.dumps({"type": "result", "id": data.get("id"), "cmd": data.get("cmd"), **res},
                                             separators=(",", ":")))
            except Exception:
                pass

    try:
        await ws.send_str(json.dumps({"type": "hello", **hub.skeleton_info()}, separators=(",", ":")))
        await ws.send_str(json.dumps(hub.state(), separators=(",", ":")))
        if hub.latest_pose is not None:
            await ws.send_str(json.dumps(hub.pose_message(hub.latest_pose), separators=(",", ":")))
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    await ws.send_str(json.dumps({"type": "error", "error": "invalid JSON"}))
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("type", "command") == "command":
                    # a hub task: long commands must not block this reader, and a wizard compute
                    # step finishes (and is applied) even if this dashboard disconnects meanwhile
                    hub.spawn(run_command(data), name="kf-ws-command")
                elif data.get("type") == "ping":
                    await ws.send_str(json.dumps({"type": "pong", "id": data.get("id")}))
            elif msg.type == WSMsgType.ERROR:
                log.debug("websocket error: %s", ws.exception())
    finally:
        hub.ws_clients.discard(ws)
    return ws


# ---------------------------------------------------------------------------------- phones
async def upload_frame(request: web.Request) -> web.Response:
    hub = _hub(request)
    body = await request.read()
    status, msg = hub.handle_upload(request.match_info["device_id"], request.headers, body)
    if status == 204:
        return web.Response(status=204)
    return web.Response(status=status, text=msg)


async def preview(request: web.Request) -> web.Response:
    hub = _hub(request)
    did = request.match_info["device_id"].lower()
    pv = hub.previews.get(did)
    if pv is None:
        raise web.HTTPNotFound(text="no image from this phone yet")
    return web.Response(body=pv.jpeg, content_type="image/jpeg",
                        headers={**_NO_STORE, "X-KF-Kind": pv.kind, "X-KF-Seq": str(pv.seq)})


# ---------------------------------------------------------------------------------- API
async def api_state(request: web.Request) -> web.Response:
    return _json(_hub(request).state())


async def api_skeleton(request: web.Request) -> web.Response:
    return _json(_hub(request).skeleton_info())


async def api_command(request: web.Request) -> web.Response:
    data = await _body_json(request)
    if "cmd" not in data:
        raise web.HTTPBadRequest(text="missing 'cmd'")
    res = await _hub(request).command(data)
    return _json(res, status=200 if res.get("ok", False) else 400)


async def api_calibration(request: web.Request) -> web.Response:
    hub = _hub(request)
    wiz = hub.calib.status()
    wiz["busy"] = hub.calib_busy
    return _json({**wiz, "in_use": hub.calibration_summary()})


async def api_calibration_action(request: web.Request) -> web.Response:
    data = await _body_json(request)
    res = await _hub(request).calibration_action(request.match_info["action"], data)
    return _json(res, status=200 if res.get("ok", False) else 400)


async def api_calibration_files(request: web.Request) -> web.Response:
    from ..app import jsonable

    hub = _hub(request)
    files = await asyncio.get_running_loop().run_in_executor(None, hub.calibration_files)
    return _json(jsonable({"path": str(hub.cfg.calibration_path), "files": files}))


async def api_calibration_overlay(request: web.Request) -> web.Response:
    from ..app import jsonable

    return _json(jsonable(_hub(request).calib.overlay(request.match_info["device_id"].lower())))


async def api_calibration_file(request: web.Request) -> web.Response:
    calib = _hub(request).calibration
    if calib is None:
        raise web.HTTPNotFound(text="no calibration in use")
    return web.Response(text=json.dumps(calib.to_json(), indent=2) + "\n", content_type="application/json",
                        headers={**_NO_STORE, "Content-Disposition": 'attachment; filename="calibration.json"'})


async def api_recordings(request: web.Request) -> web.Response:
    return _json({"recordings": _hub(request).recordings()})


async def api_config(request: web.Request) -> web.Response:
    return _json(config_to_dict(_hub(request).cfg))


# ---------------------------------------------------------------------------------- models
async def models_index(request: web.Request) -> web.Response:
    return _json(_hub(request).models_index())


async def model_file(request: web.Request) -> web.StreamResponse:
    hub = _hub(request)
    p = M.model_file(hub.data_dir, request.match_info["model_id"], request.match_info["file"])
    if p is None:
        raise web.HTTPNotFound(text="unknown model or file")
    ctype = "application/json" if p.suffix == ".json" else "application/octet-stream"
    return web.FileResponse(p, headers={"Content-Type": ctype})


# ---------------------------------------------------------------------------------- app
def create_app(hub: HubApp) -> web.Application:
    """The aiohttp application serving ``hub``."""
    app = web.Application(client_max_size=int(hub.cfg.web.upload_max_mb * (1 << 20)),
                          middlewares=[guard_state_changes])
    app[HUB_KEY] = hub
    r = app.router
    r.add_get("/", index)
    r.add_get("/index.html", index)
    r.add_get("/favicon.ico", favicon)
    if WEB_DIR.is_dir():
        r.add_static("/static/", WEB_DIR, show_index=False)
    r.add_get("/ws", ws_handler)
    r.add_post("/api/phones/{device_id}/frame", upload_frame)
    r.add_get("/api/phones/{device_id}/preview.jpg", preview)
    r.add_get("/api/state", api_state)
    r.add_get("/api/skeleton", api_skeleton)
    r.add_post("/api/command", api_command)
    r.add_get("/api/calibration", api_calibration)
    r.add_get("/api/calibration/file", api_calibration_file)
    r.add_get("/api/calibration/files", api_calibration_files)
    r.add_get("/api/calibration/overlay/{device_id}", api_calibration_overlay)
    r.add_post("/api/calibration/{action}", api_calibration_action)
    r.add_get("/api/recordings", api_recordings)
    r.add_get("/api/config", api_config)
    r.add_get("/models/index.json", models_index)
    r.add_get("/models/{model_id}/{file}", model_file)
    return app


async def start_http(hub: HubApp, host: str, port: int) -> tuple[web.AppRunner, int]:
    """Start the server; returns the runner (``await runner.cleanup()`` to stop) and the bound port."""
    runner = web.AppRunner(create_app(hub), access_log=None, handle_signals=False,
                           shutdown_timeout=SHUTDOWN_TIMEOUT_S)
    await runner.setup()
    site = web.TCPSite(runner, host, int(port), reuse_address=True)
    await site.start()
    bound = int(port)
    for addr in runner.addresses:
        if isinstance(addr, tuple) and len(addr) >= 2:
            bound = int(addr[1])
            break
    log.info("HTTP listening on %s:%d", host, bound)
    return runner, bound
