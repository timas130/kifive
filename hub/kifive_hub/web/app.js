/* kifive hub dashboard.
 *
 * One WebSocket (/ws): the hub sends "hello" (skeleton), "status" (4 Hz, the same JSON as
 * GET /api/state), "pose" (30 Hz) and "result" (replies to commands). Commands are
 * {"type": "command", "id": n, "cmd": ..., ...}; see kifive_hub/app.py HubApp._command.
 */
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 1, unit = "") => (v == null || Number.isNaN(v) ? "-" : Number(v).toFixed(d) + unit);
const THERMAL = ["none", "light", "moderate", "severe", "critical", "emergency", "shutdown"];

let ws = null, wsBackoff = 500, nextId = 1, lastStatusAt = 0;
const pending = new Map();
let skeleton = null, lastStatus = null;
const view = new View3D($("view3d"));

// ------------------------------------------------------------------------------- connection
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => { wsBackoff = 500; lastStatusAt = Date.now(); $("conn").classList.add("on"); };
  ws.onclose = () => {
    $("conn").classList.remove("on");
    for (const [, p] of pending) p.reject(new Error("disconnected"));
    pending.clear();
    setTimeout(connect, wsBackoff); wsBackoff = Math.min(5000, wsBackoff * 2);
  };
  ws.onmessage = (ev) => {
    let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
    if (m.type === "hello") { skeleton = m; view.setSkeleton(m.bones, m.parents); }
    else if (m.type === "status") { lastStatusAt = Date.now(); onStatus(m); }
    else if (m.type === "pose") onPose(m);
    else if (m.type === "result") { const p = pending.get(m.id); if (p) { pending.delete(m.id); p.resolve(m); } }
  };
}

// the hub pushes a status 4 times a second: a connection that stays silent is stale (e.g. a stalled
// network the hub gave up on), so close it and reconnect instead of showing old values as live
setInterval(() => {
  if (ws && ws.readyState === 1 && Date.now() - lastStatusAt > 3000) ws.close();
}, 1000);

function send(cmd, args = {}) {
  return new Promise((resolve, reject) => {
    if (!ws || ws.readyState !== 1) { reject(new Error("not connected")); return; }
    const id = nextId++;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ type: "command", id, cmd, ...args }));
  });
}

async function run(cmd, args = {}, okText = null) {
  try {
    const r = await send(cmd, args);
    if (!r.ok) toast(r.error || `${cmd} failed`, true);
    else if (okText) toast(typeof okText === "function" ? okText(r) : okText);
    return r;
  } catch (e) { toast(String(e.message || e), true); return { ok: false }; }
}

function toast(text, err = false) {
  const d = document.createElement("div");
  d.textContent = text; if (err) d.className = "err";
  $("toast").appendChild(d);
  setTimeout(() => d.remove(), err ? 7000 : 3500);
}

// ------------------------------------------------------------------------------- status
function onStatus(s) {
  lastStatus = s;
  const h = s.hub;
  $("hubname").textContent = `${h.name} (${h.id}) - v${h.version} - up ${fmtDur(h.uptime_s)}`;
  document.querySelectorAll("#modes button").forEach((b) => b.classList.toggle("active", b.dataset.mode === h.mode));
  renderRecording(s.recording, s.recording_error);
  renderEngine(s.engine);
  renderOutputs(s.outputs);
  renderModels(s.models);
  renderPhones(s.phones);
  renderPreviews(s.phones);
  renderCalibration(s.wizard, s.calibration, s.phones);
  view.setCameras(s.calibration && s.calibration.cameras ? s.calibration.cameras : []);
}

function fmtDur(sec) {
  sec = Math.max(0, Math.round(sec || 0));
  const hh = Math.floor(sec / 3600), mm = Math.floor((sec % 3600) / 60), ss = sec % 60;
  return hh ? `${hh}h${String(mm).padStart(2, "0")}m` : `${mm}:${String(ss).padStart(2, "0")}`;
}

function renderRecording(r, err) {
  const b = $("rec");
  b.classList.toggle("active", !!r);
  b.textContent = r ? "Stop recording" : "Record";
  const info = $("recinfo");
  info.textContent = r ? `${r.name}  ${fmtDur(r.duration_s)}  ${(r.bytes / 1e6).toFixed(1)} MB`
    : err ? `recording ${err.name} stopped: ${err.error}` : "";
  info.classList.toggle("bad", !r && !!err);
}

function setIfIdle(el, value, prop = "value") {
  if (document.activeElement === el || el.dataset.dirty === "1") return;
  if (el[prop] !== value) el[prop] = value;
}

function renderEngine(e) {
  const kv = [
    ["Fusion", `${fmt(e.tick_hz, 1)} Hz, ${e.calibrated ? (e.cameras.length + " cameras") : "not calibrated"}`],
    ["Step time", `${fmt(e.step_ms_p50, 2)} ms (p95 ${fmt(e.step_ms_p95, 2)})`],
    ["Delay", `${fmt(e.delay_ms, 1)} ms (target ${fmt(e.delay_target_ms, 1)}; p90 latency + p90 frame interval + 5 ms${e.delay_limited ? `, limited: needs ${fmt(e.delay_need_ms, 0)}` : ""})`],
    ["Latency", `${fmt(e.latency_ms_p50, 1)} ms (p95 ${fmt(e.latency_ms_p95, 1)}) capture to output`],
    ["Proportions", e.proportions ? (e.proportions.frozen ? "frozen" : `${e.proportions.frames || 0} frames`) : "-"],
  ];
  $("engine-stats").innerHTML = kv.map(([k, v]) => `<div>${esc(k)}</div><div class="mono">${esc(v)}</div>`).join("");
  $("engine-warnings").innerHTML = (e.warnings || []).map((w) => `<div class="pw ${esc(w.level)}">${esc(w.text)}</div>`).join("");
  const st = e.settings || {};
  setIfIdle($("delay-auto"), st.delay_ms == null, "checked");
  setIfIdle($("delay-ms"), String(st.delay_ms == null ? Math.round(e.delay_ms || 40) : st.delay_ms));
  $("delay-ms").disabled = $("delay-auto").checked;
  $("delay-val").textContent = `${$("delay-ms").value} ms`;
  const fs = st.filter_strength == null ? 1 : st.filter_strength;
  setIfIdle($("filter"), String(Math.log2(fs)));
  $("filter-val").textContent = `x${Math.pow(2, Number($("filter").value)).toFixed(2)}`;
  setIfIdle($("prop-mode"), st.proportions_mode || "standard");
  const pose = view.pose;
  $("view-overlay").textContent =
    `fusion ${fmt(e.tick_hz, 1)} Hz   delay ${fmt(e.delay_ms, 0)} ms   latency ${fmt(e.latency_ms_p50, 0)} ms\n` +
    (pose ? `pose age ${fmt(e.pose_age_ms, 0)} ms   contacts L ${pose.contacts[0] ? "x" : "-"} R ${pose.contacts[1] ? "x" : "-"}` : "no pose (needs calibration + 2 phones tracking)");
}

function renderOutputs(o) {
  const ll = o.livelink, vm = o.vmc;
  setIfIdle($("ll-en"), !!ll.enabled, "checked");
  setIfIdle($("ll-host"), ll.host); setIfIdle($("ll-port"), String(ll.port));
  setIfIdle($("ll-subject"), ll.subject); setIfIdle($("ll-face"), ll.face_subject || "");
  $("ll-stats").textContent = outStats(ll.stats);
  setIfIdle($("vmc-en"), !!vm.enabled, "checked");
  setIfIdle($("vmc-host"), vm.host); setIfIdle($("vmc-port"), String(vm.port));
  setIfIdle($("vmc-ps"), !!vm.perfect_sync, "checked");
  $("vmc-stats").textContent = outStats(vm.stats);
}

function outStats(st) {
  if (!st) return "off";
  const to = st.resolved ? ` -> ${st.resolved}` : st.resolve_error ? ` (${st.resolve_error})` : " (resolving)";
  return `${st.packets} pkts${st.errors ? ", " + st.errors + " errors" : ""}${to}`;
}

// ------------------------------------------------------------------------------- keyed tables
// Each row is created once per key and only the cells whose HTML changed are rewritten, so the
// buttons stay the same elements across the 4 Hz status pushes: a click whose mousedown and
// mouseup straddle a push still reaches its button (a rebuilt row would swallow it).
function syncRows(tbody, rows) {
  const keep = new Set(rows.map((r) => r.key));
  for (const tr of Array.from(tbody.children)) if (!keep.has(tr.dataset.key)) tr.remove();
  const have = new Map(Array.from(tbody.children).map((tr) => [tr.dataset.key, tr]));
  rows.forEach((r, i) => {
    let tr = have.get(r.key);
    if (!tr) { tr = document.createElement("tr"); tr.dataset.key = r.key; }
    if (tbody.children[i] !== tr) tbody.insertBefore(tr, tbody.children[i] || null);
    if (tr.className !== r.cls) tr.className = r.cls;
    while (tr.cells.length < r.cells.length) tr.insertCell();
    while (tr.cells.length > r.cells.length) tr.deleteCell(-1);
    r.cells.forEach(([html, cls], j) => {
      const td = tr.cells[j];
      if (td._html !== html) { td.innerHTML = html; td._html = html; }
      if (td.className !== cls) td.className = cls;
    });
  });
}

// a table that shows one message row while it has no data rows
function syncTable(tbody, rows, emptyHtml) {
  if (rows.length) {
    if (tbody._empty) { tbody.innerHTML = ""; tbody._empty = false; }
    syncRows(tbody, rows);
  } else if (!tbody._empty) {
    tbody.innerHTML = emptyHtml; tbody._empty = true;
  }
}

// ------------------------------------------------------------------------------- phones
function pill(text, cls = "") { return `<span class="pill ${cls}">${esc(text)}</span>`; }

// Tooltip of a phone's timing line (p.timing): everything its STATUS reports about where the time
// goes (newer apps; older apps report only infer_ms / det_ms).
function timingTitle(p) {
  const t = p.timings_ms || {}, iv = p.phone_interval_ms || {}, m = p.model || {};
  const ms = (v) => (v == null ? null : `${fmt(v, v < 10 ? 1 : 0)} ms`);
  const det = t.det_ms ? `${ms(t.det_ms)}${t.det_run_ms != null ? ` (input ${ms(t.det_input_ms) || "-"}, run ${ms(t.det_run_ms)})` : ""}` +
    `${p.det_per_s != null ? `, ${fmt(p.det_per_s, 1)} runs/s` : ""}${t.pose_ms != null ? ", own thread" : ""}` : null;
  const rows = [
    ["frame (processing thread)", ms(t.frame_ms)], ["copy", ms(t.copy_ms)], ["crop", ms(t.sample_ms)],
    ["pose model", ms(t.pose_ms)], ["decode", ms(t.decode_ms)], ["person detector", det],
    ["processed / camera", p.camera_fps != null ? `${fmt(p.phone_fps, 1)} / ${fmt(p.camera_fps, 1)} fps` : null],
    ["frame gaps p50 / p90 / max", iv.max != null ? `${fmt(iv.p50, 0)} / ${fmt(iv.p90, 0)} / ${fmt(iv.max, 0)} ms` : null],
    ["thermal headroom", p.thermal_headroom != null ? fmt(p.thermal_headroom, 2) : null],
    ["sustained performance", p.sustained_perf != null ? (p.sustained_perf ? "on" : "off") : null],
    ["debuggable build", p.debuggable ? "yes" : null],
    ["model", m.detail || null],
  ];
  return rows.filter(([, v]) => v).map(([k, v]) => `${k}: ${v}`).join("\n");
}

function phoneRow(p) {
  const state = p.state || "?";
  const want = p.desired_mode;
  const stateCls = !p.online ? "bad" : state === want ? (state === "track" ? "ok" : "info") : "warn";
  const c = p.clock || {};
  const clock = c.ready
    ? `${fmt(c.offset_now_ms / 1000, 3)} s / ${fmt(c.rtt_ms, 1)} ms / ${fmt(c.drift_ppm, 1)} ppm <span class="muted">&plusmn;${fmt(c.uncertainty_ms, 2)}</span>`
    : `<span class="warn">syncing (${fmt(c.samples || 0, 0)})</span>`;
  const th = p.thermal_status == null ? "-" : (THERMAL[p.thermal_status] || p.thermal_status);
  const thCls = p.thermal_status >= 3 ? "bad" : p.thermal_status >= 2 ? "warn" : "";
  const bat = p.battery_pct == null ? "-" : `${fmt(p.battery_pct, 0, "%")}${p.charging ? " +" : ""} ${p.battery_temp_c == null ? "" : fmt(p.battery_temp_c, 0, "&deg;C")}`;
  const lat = p.latency_ms || {};
  const cal = { ok: pill("calibrated", "ok"), missing: pill("not calibrated", "warn"), size_mismatch: pill("needs calibration", "bad") }[p.calibration] || "";
  const m = p.model || {};
  const running = m.id ? `${esc(m.id)} <span class="muted">${esc(m.backend || "")}${m.precision && m.precision !== "fp32" ? " " + esc(m.precision) : ""}${m.loaded === false ? " not loaded" : ""}</span>` : "-";
  const model = `<select class="pm" data-pm title="Model of this phone (overrides the model of all phones; kept in dashboard.json)">` +
    modelOptions(models ? models.choices : [], p.model_override || "", ["", `all phones (${models ? models.model_id : "?"})`]) +
    `</select><div class="small"${m.detail ? ` title="${esc(m.detail)}"` : ""}>running: ${running}</div>`;
  const age = p.last_frame_age_ms == null ? "-" : p.last_frame_age_ms > 10000 ? ">10 s" : fmt(p.last_frame_age_ms, 0, " ms");
  const cam = p.camera || {};
  const id = esc(p.device_id);
  const size = p.image_size ? p.image_size.map((v) => fmt(v, 0)).join("x") : "";
  const rot = cam.upright_rotation_deg ? ` &#8635;${fmt(cam.upright_rotation_deg, 0, "&deg;")}` : "";
  const warns = (p.warnings || []).map((w) => `<div class="pw ${esc(w.level)}">${esc(w.text)}</div>`).join("");
  const timing = p.timing ? `<div class="small muted pt" title="${esc(timingTitle(p))}">${esc(p.timing)}</div>` : "";
  const focus = cam.focus_locked, expo = cam.exposure_locked;
  return {
    key: p.device_id, cls: p.online ? "" : "offline",
    cells: [
      [`<b>${esc(p.name)}</b> <span class="muted mono small">${id.slice(-6)}</span><br>
        <span class="muted small">${esc(p.device_model || "")} ${size}${rot}${p.addr ? " - " + esc(p.addr) : ""}${p.app_version ? " - app " + esc(p.app_version) : ""}</span>${timing}${warns}`, ""],
      [`${pill(p.online ? state : "offline", stateCls)}${want && want !== state && p.online ? ` <span class="muted small">&rarr; ${esc(want)}</span>` : ""}`, ""],
      [fmt(p.fps, 1), "num"],
      [fmt(p.infer_ms, 1), "num"],
      [fmt(p.loss_pct, 1, "%"), `num ${p.loss_pct > 2 ? "warn" : ""}`],
      [`${fmt(lat.p50, 0)} / ${fmt(lat.p90, 0)} ms`, "num"],
      [clock, "num"],
      [esc(th), thCls],
      [bat, ""],
      [model, ""],
      [age, "num"],
      [cal, ""],
      [`<div class="actions">
        <button class="tiny" data-pa="identify" title="Flash the phone's screen / torch for 2 s">Identify</button>
        <button class="tiny ${focus ? "on" : ""}" data-pa="${focus ? "unlock_focus" : "lock_focus"}" title="${focus ? "Focus is locked: click to unlock" : "Focus is free: click to lock"}">AF ${focus ? "locked" : "free"}</button>
        <button class="tiny ${expo ? "on" : ""}" data-pa="${expo ? "unlock_exposure" : "lock_exposure"}" title="${expo ? "Exposure is locked: click to unlock" : "Exposure is automatic: click to lock"}">AE ${expo ? "locked" : "auto"}</button>
        <button class="tiny" data-pa="snapshot" title="Upload one full-size JPEG (saved in the data dir)">Snap</button>
        <button class="tiny" data-pa="set_name">Rename</button>
      </div>`, ""],
    ],
  };
}

// ------------------------------------------------------------------------------- models
// status.models: the models in the hub's store (choices, with a label noting a16w8 variants and
// models of another keypoint layout, which cannot be chosen), the model of all phones, warnings.
let models = null;

function modelOptions(choices, selected, first = null) {
  const opt = (value, label, title = "", disabled = false) =>
    `<option value="${esc(value)}"${value === selected ? " selected" : ""}${disabled ? " disabled" : ""}${title ? ` title="${esc(title)}"` : ""}>${esc(label)}</option>`;
  return (first ? opt(first[0], first[1]) : "") + choices.map((c) => opt(c.id, c.label, c.name || "", !c.usable)).join("");
}

function renderModels(m) {
  if (!m) return;
  models = m;
  const sel = $("model-all");
  const html = modelOptions(m.choices, m.model_id);
  if (sel._html !== html) { sel.innerHTML = html; sel._html = html; }
  const warns = (m.warnings || []).map((w) => `<div class="pw ${esc(w.level)}">${esc(w.text)}</div>`).join("");
  const box = $("model-warnings");
  if (box._html !== warns) { box.innerHTML = warns; box._html = warns; }
}

$("model-all").addEventListener("change", async (ev) => {
  const sel = ev.target;
  const r = await run("set_model", { model_id: sel.value },
    (r) => `model of all phones: ${r.model_id}${r.warning ? " - " + r.warning : ""}`);
  if (!r.ok) { sel._html = null; renderModels(models); }
});

function renderPhones(phones) {
  syncRows($("phones"), phones.map(phoneRow));
  $("phones-empty").classList.toggle("hidden", phones.length > 0);
  const online = phones.filter((p) => p.online).length;
  $("phones-summary").textContent = phones.length ? `${online} online / ${phones.length}` : "";
}

$("phones").addEventListener("change", async (ev) => {
  const sel = ev.target.closest("select[data-pm]"); if (!sel) return;
  const tr = sel.closest("tr"), id = tr.dataset.key;
  const name = (lastStatus.phones.find((p) => p.device_id === id) || {}).name || id;
  // "" removes the phone's own model: it gets the model of all phones again
  const r = await run("set_phone_config", { device_id: id, model_id: sel.value },
    (r) => `${name}: ${sel.value || "model of all phones"}${r.warning ? " - " + r.warning : ""}`);
  if (!r.ok) { sel.closest("td")._html = null; renderPhones(lastStatus.phones); }
});

$("phones").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-pa]"); if (!btn) return;
  const id = btn.closest("tr").dataset.key, action = btn.dataset.pa;
  const args = { device_id: id, action };
  if (action === "set_name") {
    const cur = (lastStatus.phones.find((p) => p.device_id === id) || {}).name || "";
    const name = prompt("Phone name", cur); if (!name) return; args.name = name;
  }
  await run("phone", args, `${action} sent`);
});

// ------------------------------------------------------------------------------- previews
// Each tile draws the JPEG and its overlay (2D keypoints of the FRAME captured with that image,
// or the detected ChArUco corners) on one canvas. Images are in the raw sensor orientation (SPEC
// 2.1); with "upright" on, they are rotated by the phone's upright_rotation_deg for display.
const tiles = new Map();
let upright = true;

function renderPreviews(phones) {
  const box = $("previews");
  let any = false;
  for (const p of phones) {
    if (!p.preview) continue;
    any = true;
    let t = tiles.get(p.device_id);
    if (!t) {
      const el = document.createElement("div"); el.className = "tile";
      el.innerHTML = `<div class="img"><canvas></canvas></div><div class="cap"><span class="n"></span><span class="k"></span></div>`;
      box.appendChild(el);
      t = { el, img: new Image(), canvas: el.querySelector("canvas"), seq: -1, meta: null, loading: false, rot: 0 };
      t.img.onload = () => { t.loading = false; t.meta = t.next; drawTile(t); };
      t.img.onerror = () => { t.loading = false; };
      tiles.set(p.device_id, t);
    }
    t.el.querySelector(".n").textContent = p.name;
    t.rot = upright ? (Math.round(((p.camera && p.camera.upright_rotation_deg) || 0) / 90) * 90 + 360) % 360 : 0;
    const pv = p.preview;
    t.el.querySelector(".k").textContent = `${pv.kind}${pv.corners ? `, ${pv.corners.length} corners` : ""}${pv.kpts ? ", keypoints" : ""}`;
    if (pv.seq !== t.seq && !t.loading) {
      t.seq = pv.seq; t.next = pv; t.loading = true;
      t.img.src = `/api/phones/${p.device_id}/preview.jpg?seq=${pv.seq}`;
    } else if (t.meta && pv.seq === t.meta.seq && ((pv.corners && !t.meta.corners) || (pv.kpts && !t.meta.kpts))) {
      t.meta = pv; drawTile(t);                     // keypoints / corners matched after the image arrived
    }
  }
  $("previews-empty").classList.toggle("hidden", any);
}

function drawTile(t) {
  const img = t.img, cv = t.canvas, m = t.meta;
  if (!img.naturalWidth || !m) return;
  const box = cv.parentElement, dpr = window.devicePixelRatio || 1;
  const iw = img.naturalWidth, ih = img.naturalHeight, quarter = t.rot % 180 !== 0;
  const dw = quarter ? ih : iw, dh = quarter ? iw : ih;                       // displayed (rotated) size
  const s = Math.min(box.clientWidth / dw, box.clientHeight / dh);
  cv.style.width = `${Math.round(dw * s)}px`; cv.style.height = `${Math.round(dh * s)}px`;
  cv.width = Math.round(dw * s * dpr); cv.height = Math.round(dh * s * dpr);
  const g = cv.getContext("2d");
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, cv.width, cv.height);
  // rotate clockwise by t.rot about the canvas centre, then draw in image pixels (scaled)
  g.translate(cv.width / 2, cv.height / 2); g.rotate(t.rot * Math.PI / 180);
  const k = s * dpr; g.scale(k, k); g.translate(-iw / 2, -ih / 2);
  g.drawImage(img, 0, 0);
  const full = m.image_size || [iw, ih];
  g.scale(iw / full[0], ih / full[1]);                                          // keypoints are in full-res pixels
  const px = 1 / (k * iw / full[0]);                                            // one screen pixel in full-res px
  if (m.corners) {
    g.fillStyle = "#f2b84b";
    for (const [x, y] of m.corners) { g.beginPath(); g.arc(x, y, 2.5 * dpr * px, 0, 2 * Math.PI); g.fill(); }
  }
  const kp = m.kpts;
  if (kp && skeleton) {
    g.lineWidth = 1.6 * dpr * px;
    const edge = (a, b, col) => {
      if (!kp[a] || !kp[b] || kp[a][2] < 0.3 || kp[b][2] < 0.3) return;
      g.strokeStyle = col; g.beginPath(); g.moveTo(kp[a][0], kp[a][1]); g.lineTo(kp[b][0], kp[b][1]); g.stroke();
    };
    for (const [a, b] of skeleton.body_edges) edge(a, b, "rgba(74,163,255,.9)");
    for (const [a, b] of skeleton.hand_edges) edge(a, b, "rgba(60,207,122,.85)");
    for (let i = 0; i < kp.length; i++) {
      const [x, y, c] = kp[i]; if (c < 0.3) continue;
      const face = skeleton.face0 != null && i >= skeleton.face0 && i < skeleton.face0 + 68;
      g.fillStyle = `hsl(${Math.round(120 * c)},80%,60%)`;
      g.beginPath(); g.arc(x, y, (face ? 1 : 2.2) * dpr * px, 0, 2 * Math.PI); g.fill();
    }
  }
}

// ------------------------------------------------------------------------------- calibration
function covGrid(grid) {
  if (!grid) return "";
  const cells = grid.flat().map((v) => `<i class="${v >= 2 ? "c2" : v >= 1 ? "c1" : ""}"></i>`).join("");
  return `<span class="cov">${cells}</span>`;
}

function renderCalibration(wz, inUse, phones) {
  if (!wz) return;
  const b = wz.board;
  $("calib-board").textContent = b ? `ChArUco ${b.cols}x${b.rows}, ${(b.square_m * 1000).toFixed(1)} mm squares, ${(b.marker_m * 1000).toFixed(1)} mm markers, ${b.dictionary}` : "";
  const ext = wz.extrinsics || {};
  const cams = wz.cameras || {};
  const ids = Object.keys(cams);
  const intrDone = ids.length > 0 && ids.every((d) => cams[d].intrinsics);
  document.querySelectorAll(".step").forEach((el) => {
    const s = el.dataset.step;
    el.classList.toggle("active", s === wz.step);
    el.classList.toggle("done", (s === "intrinsics" && intrDone) || (s === "extrinsics" && ext.ok) ||
      (s === "floor" && wz.floor && wz.floor.ok) || (s === "save" && wz.saved_path));
  });
  $("ext-groups").textContent = `${fmt(ext.groups_available || 0, 0)} synchronised board views (${fmt(ext.slot_groups || 0, 0)} slot, ${fmt(ext.static_groups || 0, 0)} still)` +
    (ext.ok ? ` - solved: RMS ${fmt(ext.rms_px, 2)} px over ${fmt(ext.groups_used, 0)} views` : ext.error ? ` - ${ext.error}` : "") +
    (ext.warning ? ` - ${ext.warning}` : "") +
    (ext.stale ? " - intrinsics changed: compute the extrinsics again" : "");
  renderConfirm(wz, ext);
  const cap = wz.capture;
  $("capture-info").textContent = cap ? `${cap.kind}: ${cap.finished ? "finished" : Math.round(100 * cap.progress) + " %"}, ${cap.samples} samples${cap.result ? (cap.result.ok ? " - ok" : " - " + cap.result.error) : ""}` : "";
  const fl = wz.floor;
  const names = Object.fromEntries((phones || []).map((p) => [p.device_id, p.name]));
  const rows = ids.map((d) => {
    const c = cams[d], f = c.frames || {};
    const target = c.views_target || 25, v = c.views_selected || 0;
    const prog = `<span class="progress ${v >= target ? "done" : ""}"><i style="width:${Math.min(100, 100 * v / target)}%"></i></span> ${fmt(v, 0)}/${fmt(target, 0)}`;
    const intr = c.intrinsics;
    const hints = (c.hints || []).concat(c.intrinsics_error ? [c.intrinsics_error] : [])
      .concat(c.intrinsics_not_in_result ? ["new intrinsics are not in the result yet: compute the extrinsics again"] : [])
      .concat(c.messages || []);
    return {
      key: d, cls: "",
      cells: [
        [`<b>${esc(names[d] || c.name)}</b> <span class="muted mono small">${esc(d.slice(-6))}</span>`, ""],
        [c.image_size ? c.image_size.map((x) => fmt(x, 0)).join("x") : "-", "num"],
        [`${fmt(c.received, 0)} / ${fmt(c.detected, 0)}${c.dropped ? ` <span class="warn">(${fmt(c.dropped, 0)} dropped)</span>` : ""}`, "num"],
        [`${fmt(f.intrinsics || 0, 0)} / ${fmt(f.extrinsics || 0, 0)} / ${fmt(f.floor || 0, 0)}`, "num"],
        [prog, ""],
        [`${covGrid(c.coverage_grid)} <span class="muted small">${fmt(100 * (c.coverage || 0), 0)}%</span>`, ""],
        [intr ? fmt(intr.rms_px, 3, " px") : "-", "num"],
        [intr ? fmt(intr.fx, 1) : "-", `num ${c.intrinsics_not_in_result ? "warn" : ""}`],
        [c.extrinsics_rms_px == null ? "-" : fmt(c.extrinsics_rms_px, 3, " px"), "num"],
        [hints.map(esc).join("<br>"), "hint"],
        [`<button class="tiny" data-act="intrinsics" data-dev="${esc(d)}">Compute</button>`, ""],
      ],
    };
  });
  syncTable($("calib-cams"), rows,
    `<tr><td colspan="11" class="empty">Press "Start capture" in step 1: the phones switch to Calibrate mode and upload JPEGs.</td></tr>`);
  // while the hub computes, the compute / save buttons are disabled (the hub would answer "busy");
  // "Save & use" also waits for extrinsics that include recomputed intrinsics
  document.querySelectorAll('#calib-card button[data-act]').forEach((el) => {
    if (["intrinsics", "extrinsics", "floor", "save"].includes(el.dataset.act)) {
      el.disabled = !!wz.busy || (el.dataset.act === "save" && !!ext.stale);
    }
  });
  $("calib-save").title = ext.stale ? "Recomputed intrinsics are not in the result yet: compute the extrinsics again (or reset step 1)" : "";
  let msg = [];
  if (wz.busy) msg.push(`computing ${wz.busy} ...`);
  if (fl) {
    msg.push(fl.ok ? `floor: ${fl.method}${fl.rms_px != null ? ", RMS " + fmt(fl.rms_px, 2) + " px" : ""}` +
      (fl.views_total != null ? `, ${fmt(fl.views_used, 0)} of ${fmt(fl.views_total, 0)} views` : "") +
      (fl.placements > 1 ? `, board seen in ${fmt(fl.placements, 0)} places` : "") +
      (fl.warning ? " - " + fl.warning : "") : `floor: ${fl.error}`);
  }
  if (wz.refine) msg.push(wz.refine.ok ? `refined from keypoints` : `refine: ${wz.refine.error}`);
  if (wz.error) msg.push(`last error: ${wz.error}`);
  $("calib-msg").textContent = msg.join("\n");
  if (inUse) {
    const saved = inUse.source === "file" ? "saved"
      : inUse.source === "loaded" ? `NOT saved (loaded from ${inUse.loaded_from})`
      : inUse.source === "uploaded" ? "NOT saved (sent by kifive-hub sim --install-gt or the API; Revert reloads the saved file)"
      : "NOT saved";
    $("calib-inuse").textContent = inUse.calibrated
      ? `in use: ${inUse.cameras.length} cameras, world ${inUse.world.method}, ${saved}${inUse.saved_path ? "\n" + inUse.saved_path : ""}`
      : "no calibration in use" + (inUse.error ? ` (${inUse.error})` : "");
  }
  $("calib-load").disabled = !!wz.busy || !calibFiles.some((f) => !f.error);
}

// calibration.json and its backups (GET /api/calibration/files), for the Load control
let calibFiles = [];

async function loadCalibFiles() {
  try {
    const r = await (await fetch("/api/calibration/files")).json();
    calibFiles = r.files || [];
  } catch (e) { return; /* hub restarting */ }
  const sel = $("calib-files");
  const html = calibFiles.length ? calibFiles.map((f) => {
    const t = f.created || f.modified;
    const when = t ? new Date(t).toLocaleString() : "unknown time";
    const label = `${f.kind === "current" ? f.name : "backup"}: ` + (f.error ? `unreadable (${f.error})`
      : `${f.cameras} camera${f.cameras === 1 ? "" : "s"}, saved ${when}${f.world ? ", world " + f.world : ""}`);
    return `<option value="${esc(f.name)}" title="${esc(f.name)}"${f.error ? " disabled" : ""}>${esc(label)}</option>`;
  }).join("") : `<option value="">no saved calibration</option>`;
  if (sel._html !== html) {
    const keep = sel.value;
    sel.innerHTML = html; sel._html = html;
    if (calibFiles.some((f) => f.name === keep && !f.error)) sel.value = keep;
  }
  $("calib-load").disabled = !calibFiles.some((f) => !f.error) || !!(lastStatus && lastStatus.wizard && lastStatus.wizard.busy);
}

$("calib-load").addEventListener("click", async () => {
  const name = $("calib-files").value;
  const f = calibFiles.find((x) => x.name === name);
  if (!f || f.error) return;
  if (!confirm(`Use ${name} now?\nThe frames captured in the calibration wizard are discarded. ` +
    (f.kind === "current" ? "" : "It is not saved: Save & use makes it the hub's calibration file."))) return;
  const btn = $("calib-load");
  btn.disabled = true;
  try {
    await run("calibration", { action: "load", file: name },
      (r) => `loaded ${name}: ${r.cameras.length} cameras${f.kind === "current" ? "" : " (not saved)"}`);
  } finally { btn.disabled = false; loadCalibFiles(); }
});

// An extrinsics result the hub did not apply (it would drop phones of the calibration in use, or
// replace its floor world by a provisional one): show what changes and let the operator apply it.
function renderConfirm(wz, ext) {
  const box = $("ext-confirm");
  const last = wz.last;
  const show = !!(ext.ok && ext.needs_confirm && last && last.action === "extrinsics" && last.needs_confirm);
  box.classList.toggle("hidden", !show);
  if (!show) return;
  const list = (label, a) => (a && a.length ? `${label}: ${a.map((d) => d.slice(-6)).join(", ")}` : "");
  box.querySelector(".text").textContent = [ext.warning || "the new extrinsics change the calibration in use",
    list("dropped", ext.cameras_dropped), list("moved", ext.cameras_moved),
    list("carried over", ext.cameras_carried_over), list("added", ext.cameras_added)].filter(Boolean).join("\n");
}

$("calib-card").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-act]"); if (!btn) return;
  const action = btn.dataset.act, args = { action };
  if (action === "step") args.step = btn.dataset.arg;
  if (action === "reset" && btn.dataset.arg) args.step = btn.dataset.arg;
  if (btn.dataset.dev) args.device_id = btn.dataset.dev;
  if (action === "feet" || action === "refine") toast(action === "feet" ? "Recording foot positions: walk around the volume (Track mode)" : "Recording 30 s of tracking for the refinement");
  btn.disabled = true;
  if (["intrinsics", "extrinsics", "floor", "save"].includes(action)) $("calib-msg").textContent = `computing ${action} ...`;
  try {
    await run("calibration", args, (r) => {
      if (action === "intrinsics") return "intrinsics: " + Object.entries(r.cameras || {}).map(([d, c]) => `${d.slice(-4)} ${c.error ? c.error : fmt(c.rms_px, 3) + " px"}`).join(", ");
      if (action === "extrinsics") {
        return `extrinsics: RMS ${fmt(r.rms_px, 3)} px over ${r.groups_used} views` +
          (r.needs_confirm ? " - NOT applied: check the changes and press Apply" : "") +
          (r.warning ? ` - ${r.warning}` : "") +
          (r.floor ? (r.floor.ok ? ", floor set" : ", floor: " + r.floor.error) : "");
      }
      if (action === "floor") return `floor: ${r.method || "ok"}${r.warning ? " - " + r.warning : ""}`;
      if (action === "save") return `saved ${r.path}`;
      return `${action}: ok`;
    });
  } finally {
    btn.disabled = false;
    if (action === "save") loadCalibFiles();
  }
});

// ------------------------------------------------------------------------------- pose + curves
const curveEls = new Map();
function onPose(p) {
  view.setPose(p);
  const box = $("curves");
  for (const [k, v] of Object.entries(p.curves || {})) {
    let el = curveEls.get(k);
    if (!el) {
      el = document.createElement("div"); el.className = "curve";
      el.innerHTML = `<span>${esc(k)}</span><span class="bar"><i></i></span><span class="v"></span>`;
      box.appendChild(el); curveEls.set(k, el);
    }
    el.querySelector("i").style.width = `${Math.round(100 * Math.max(0, Math.min(1, v)))}%`;
    el.querySelector(".v").textContent = v.toFixed(2);
  }
}

// ------------------------------------------------------------------------------- controls
document.querySelectorAll("#modes button").forEach((b) => b.addEventListener("click", () => run("set_mode", { mode: b.dataset.mode })));
$("rec").addEventListener("click", () => run(lastStatus && lastStatus.recording ? "record_stop" : "record_start", {},
  (r) => (r.recording && r.recording.open ? `recording to ${r.recording.name}` : `saved ${r.recording.name}`)).then(loadRecordings));
$("delay-auto").addEventListener("change", (e) => run("set_delay", { ms: e.target.checked ? null : Number($("delay-ms").value) }));
$("delay-ms").addEventListener("input", (e) => { $("delay-val").textContent = `${e.target.value} ms`; });
$("delay-ms").addEventListener("change", (e) => run("set_delay", { ms: Number(e.target.value) }));
$("filter").addEventListener("input", (e) => { $("filter-val").textContent = `x${Math.pow(2, Number(e.target.value)).toFixed(2)}`; });
$("filter").addEventListener("change", (e) => run("set_filter", { strength: Math.pow(2, Number(e.target.value)) }));
$("prop-mode").addEventListener("change", (e) => run("set_proportions_mode", { mode: e.target.value }));
$("capture-props").addEventListener("click", () => run("capture_proportions", {}, "Hold an A/T-pose for 3 s"));
$("neutral-face").addEventListener("click", () => run("neutral_face", {}, "Keep a relaxed face for 1 s"));
$("reset-engine").addEventListener("click", () => run("reset_engine", {}, "tracking reset"));
for (const id of ["ll-host", "ll-port", "ll-subject", "ll-face", "vmc-host", "vmc-port"]) $(id).addEventListener("input", (e) => { e.target.dataset.dirty = "1"; });
$("ll-apply").addEventListener("click", async () => {
  const r = await run("set_output", { output: "livelink", enabled: $("ll-en").checked, host: $("ll-host").value, port: Number($("ll-port").value),
    subject: $("ll-subject").value, face_subject: $("ll-face").value }, "Live Link output updated");
  if (r.ok) for (const id of ["ll-host", "ll-port", "ll-subject", "ll-face"]) $(id).dataset.dirty = "";
});
$("ll-en").addEventListener("change", () => $("ll-apply").click());
$("vmc-apply").addEventListener("click", async () => {
  const r = await run("set_output", { output: "vmc", enabled: $("vmc-en").checked, host: $("vmc-host").value, port: Number($("vmc-port").value),
    perfect_sync: $("vmc-ps").checked }, "VMC output updated");
  if (r.ok) for (const id of ["vmc-host", "vmc-port"]) $(id).dataset.dirty = "";
});
$("vmc-en").addEventListener("change", () => $("vmc-apply").click());
$("opt-joints").addEventListener("change", (e) => view.setOption("joints", e.target.checked));
$("opt-frusta").addEventListener("change", (e) => view.setOption("frusta", e.target.checked));
$("opt-follow").addEventListener("change", (e) => view.setOption("follow", e.target.checked));
$("view-reset").addEventListener("click", () => view.reset());

async function loadRecordings() {
  try {
    const r = await (await fetch("/api/recordings")).json();
    const list = r.recordings || [];
    $("rec-list").innerHTML = list.length ? list.slice(0, 8).map((x) =>
      `<div class="row"><span class="mono">${esc(x.name)}</span><span class="muted">${(x.bytes / 1e6).toFixed(1)} MB</span></div>`).join("")
      : `<div class="muted">No recordings yet.</div>`;
  } catch (e) { /* hub restarting */ }
}

connect();
loadRecordings();
loadCalibFiles();
setInterval(() => { loadRecordings(); loadCalibFiles(); }, 15000);
window.addEventListener("resize", () => { for (const t of tiles.values()) drawTile(t); });
$("opt-upright").addEventListener("change", (e) => { upright = e.target.checked; for (const t of tiles.values()) t.seq = -1; });
