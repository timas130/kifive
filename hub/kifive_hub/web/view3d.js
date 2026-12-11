/* kifive hub - canvas 3D view (no WebGL, no libraries).
 *
 * World frame = hub world W: right-handed, Z up, metres. A perspective orbit camera looks at
 * `target` from yaw/pitch/distance. Drawn: floor grid (z = 0) with axes, camera frusta from the
 * calibration, the solved skeleton (bone segments coloured by confidence, unobserved bones grey and
 * dashed), triangulated keypoints and foot-contact markers.
 */
"use strict";

class View3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.bones = []; this.parents = [];
    this.pose = null;
    this.cameras = [];
    this.opts = { joints: true, frusta: true, follow: false };
    this.reset();
    this.dirty = true;
    this._drag = null;
    canvas.addEventListener("mousedown", (e) => this._down(e));
    window.addEventListener("mousemove", (e) => this._move(e));
    window.addEventListener("mouseup", () => { this._drag = null; });
    canvas.addEventListener("wheel", (e) => { e.preventDefault(); this.dist = Math.min(30, Math.max(0.5, this.dist * Math.exp(e.deltaY * 0.001))); this.dirty = true; }, { passive: false });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("dblclick", () => this.reset());
    new ResizeObserver(() => { this.dirty = true; }).observe(canvas);
    const loop = () => { if (this.dirty) { this.dirty = false; this.draw(); } requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  reset() { this.yaw = -1.25; this.pitch = 0.32; this.dist = 6.5; this.target = [0, 0, 0.9]; this.dirty = true; }
  setSkeleton(bones, parents) { this.bones = bones; this.parents = parents; this.dirty = true; }
  setPose(p) { this.pose = p; if (this.opts.follow && p && p.bones) { const pel = p.bones[1]; this.target = [pel[0], pel[1], 0.9]; } this.dirty = true; }
  setCameras(cams) { this.cameras = cams || []; this.dirty = true; }
  setOption(k, v) { this.opts[k] = v; this.dirty = true; }

  _down(e) { this._drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 || e.button === 1 }; }
  _move(e) {
    const d = this._drag; if (!d) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y; d.x = e.clientX; d.y = e.clientY;
    if (d.pan) {
      const b = this._basis(); const s = this.dist * 0.0015;
      for (let i = 0; i < 3; i++) this.target[i] += (-dx * b.r[i] + dy * b.u[i]) * s;
    } else {
      this.yaw -= dx * 0.006;
      this.pitch = Math.max(-1.4, Math.min(1.5, this.pitch + dy * 0.006));
    }
    this.dirty = true;
  }

  _basis() {
    const cp = Math.cos(this.pitch), t = this.target;
    const eye = [t[0] + this.dist * cp * Math.cos(this.yaw), t[1] + this.dist * cp * Math.sin(this.yaw), t[2] + this.dist * Math.sin(this.pitch)];
    const f = norm(sub(t, eye));
    let r = cross(f, [0, 0, 1]); if (len(r) < 1e-6) r = [1, 0, 0]; r = norm(r);
    const u = cross(r, f);
    return { eye, f, r, u };
  }

  draw() {
    const c = this.canvas, dpr = window.devicePixelRatio || 1;
    const W = Math.max(1, Math.round(c.clientWidth * dpr)), H = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const g = this.ctx;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = "#0b0e12"; g.fillRect(0, 0, W, H);
    const b = this._basis();
    const focal = 0.5 * H / Math.tan(25 * Math.PI / 180), cx = W / 2, cy = H / 2, near = 0.05;
    const toCam = (p) => { const d = sub(p, b.eye); return [dot(d, b.r), dot(d, b.u), dot(d, b.f)]; };
    const toScr = (q) => [cx + focal * q[0] / q[2], cy - focal * q[1] / q[2]];
    const proj = (p) => { const q = toCam(p); return q[2] > near ? toScr(q) : null; };
    const line = (p0, p1) => {           // clipped against the near plane
      let a = toCam(p0), e = toCam(p1);
      if (a[2] <= near && e[2] <= near) return false;
      if (a[2] <= near) { const s = (near - a[2]) / (e[2] - a[2]); a = lerp(a, e, s); }
      if (e[2] <= near) { const s = (near - e[2]) / (a[2] - e[2]); e = lerp(e, a, s); }
      const A = toScr(a), E = toScr(e); g.moveTo(A[0], A[1]); g.lineTo(E[0], E[1]); return true;
    };
    g.lineCap = "round";

    // floor grid
    g.lineWidth = 1 * dpr;
    for (let k = -6; k <= 6; k++) {
      const v = k * 0.5;
      g.strokeStyle = k === 0 ? "#2f3844" : "#1c232c"; g.beginPath();
      line([v, -3, 0], [v, 3, 0]); line([-3, v, 0], [3, v, 0]); g.stroke();
    }
    const axes = [[[1, 0, 0], "#d65050"], [[0, 1, 0], "#4fc06a"], [[0, 0, 1], "#4a8ff0"]];
    g.lineWidth = 2 * dpr;
    for (const [ax, col] of axes) { g.strokeStyle = col; g.beginPath(); line([0, 0, 0], scale(ax, 0.5)); g.stroke(); }

    // cameras
    if (this.opts.frusta) {
      g.font = `${11 * dpr}px system-ui, sans-serif`;
      for (const cam of this.cameras) {
        const C = cam.center, R = cam.R, K = cam.K, [w, h] = cam.image_size, depth = 0.45;
        const corners = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]].map(([u, v]) => {
          const n = [(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1];
          const d = [R[0][0] * n[0] + R[1][0] * n[1] + R[2][0] * n[2], R[0][1] * n[0] + R[1][1] * n[1] + R[2][1] * n[2], R[0][2] * n[0] + R[1][2] * n[1] + R[2][2] * n[2]];
          return add(C, scale(norm(d), depth));
        });
        g.strokeStyle = "#7aa7d8"; g.lineWidth = 1.2 * dpr; g.beginPath();
        for (let i = 0; i < 4; i++) { line(C, corners[i]); line(corners[i], corners[(i + 1) % 4]); }
        g.stroke();
        g.strokeStyle = "#f2b84b"; g.beginPath(); line(corners[0], corners[1]); g.stroke();   // first sensor row
        const s = proj(C);
        if (s) { g.fillStyle = "#a9c6e8"; g.fillText(cam.name || cam.device_id.slice(-4), s[0] + 6 * dpr, s[1] - 6 * dpr); }
      }
    }

    // skeleton
    const p = this.pose;
    if (p && p.bones && this.parents.length) {
      const conf = p.bone_conf || [], obs = p.observed || [];
      for (let i = 1; i < p.bones.length; i++) {
        const par = this.parents[i]; if (par <= 0) continue;
        const name = this.bones[i] || "";
        const finger = /thumb|index|middle|ring|pinky/.test(name);
        const cf = conf[i] == null ? 0 : conf[i];
        const observed = obs.length ? obs[i] : 1;
        g.setLineDash(observed ? [] : [4 * dpr, 4 * dpr]);
        g.strokeStyle = observed ? `hsl(${Math.round(120 * Math.max(0, Math.min(1, cf)))},75%,55%)` : "#5a6472";
        g.lineWidth = (finger ? 1.5 : 4) * dpr;
        g.beginPath(); line(p.bones[par], p.bones[i]); g.stroke();
      }
      g.setLineDash([]);
      if (this.opts.joints && p.joints) {
        for (let k = 0; k < p.joints.length; k++) {
          const j = p.joints[k]; if (!j) continue;
          const s = proj(j); if (!s) continue;
          const cf = p.jconf ? p.jconf[k] : 1;
          g.fillStyle = `hsla(${Math.round(120 * Math.max(0, Math.min(1, cf)))},80%,70%,0.9)`;
          g.beginPath(); g.arc(s[0], s[1], (k >= 23 && k < 91 ? 1.2 : 2.2) * dpr, 0, 2 * Math.PI); g.fill();
        }
      }
      if (p.contacts) {
        const feet = [this.bones.indexOf("foot_l"), this.bones.indexOf("foot_r")];
        feet.forEach((fi, k) => {
          if (fi < 0 || !p.contacts[k]) return;
          const f = p.bones[fi]; const s = proj([f[0], f[1], 0]); if (!s) return;
          g.strokeStyle = "#f2b84b"; g.lineWidth = 2 * dpr; g.beginPath(); g.arc(s[0], s[1], 7 * dpr, 0, 2 * Math.PI); g.stroke();
        });
      }
    }
  }
}

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function len(a) { return Math.sqrt(dot(a, a)); }
function norm(a) { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
function lerp(a, b, s) { return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s]; }

window.View3D = View3D;
