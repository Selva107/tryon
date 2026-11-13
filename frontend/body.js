/* Body analysis: landmark filtering, posture, outline widths and size estimation. Pure functions, no DOM. */
(function (root) {
  "use strict";
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const deg = (r) => (r * 180) / Math.PI;

  /* ---- One-Euro filter: steady when you stand still, responsive when you move ---- */
  class OneEuro {
    constructor(minCut = 1.4, beta = 0.015, dCut = 1.0) { this.minCut = minCut; this.beta = beta; this.dCut = dCut; this.x = null; this.dx = 0; this.t = null; }
    static alpha(cut, dt) { const tau = 1 / (2 * Math.PI * cut); return 1 / (1 + tau / dt); }
    apply(v, t) {
      if (this.x == null) { this.x = v; this.t = t; return v; }
      const dt = Math.max((t - this.t) / 1000, 1e-3); this.t = t;
      const d = (v - this.x) / dt; this.dx += OneEuro.alpha(this.dCut, dt) * (d - this.dx);
      const cut = this.minCut + this.beta * Math.abs(this.dx);
      this.x += OneEuro.alpha(cut, dt) * (v - this.x); return this.x;
    }
  }
  class LandmarkFilter {
    constructor(opts) { this.o = opts || {}; this.f = []; }
    reset() { this.f = []; }
    /* pts: [{x,y,z,v}] in pixels -> filtered copy. Low-visibility joints are smoothed harder (they jitter most). */
    apply(pts, t) {
      return pts.map((p, i) => {
        const f = this.f[i] || (this.f[i] = { x: new OneEuro(this.o.minCut, this.o.beta), y: new OneEuro(this.o.minCut, this.o.beta), z: new OneEuro(0.8, 0.002) });
        const weak = p.v < 0.5;
        f.x.minCut = f.y.minCut = weak ? 0.5 : (this.o.minCut || 1.4);
        return { x: f.x.apply(p.x, t), y: f.y.apply(p.y, t), z: f.z.apply(p.z || 0, t), v: p.v };
      });
    }
  }

  /* ---- posture / framing ---- pts in pixels (mirrored or not, both work) ---- */
  function analyzePosture(pts, W, H) {
    const vis = (i) => pts[i] && pts[i].v > 0.5, hints = [];
    if (!vis(11) || !vis(12)) return { ok: false, hints: ["Move back so both shoulders are visible."], quality: 0 };
    const S1 = pts[11], S2 = pts[12], sw = Math.hypot(S2.x - S1.x, S2.y - S1.y);
    const l = S1.x < S2.x ? S1 : S2, r = S1.x < S2.x ? S2 : S1;
    const tilt = deg(Math.atan2(r.y - l.y, r.x - l.x));                                  // + = canvas-right shoulder lower
    const Sm = { x: (S1.x + S2.x) / 2, y: (S1.y + S2.y) / 2, z: (S1.z + S2.z) / 2 };
    const hips = vis(23) && vis(24), legs = vis(25) && vis(26), feet = vis(27) && vis(28);
    let lean = 0, torsoLen = null;
    if (hips) {
      const Hm = { x: (pts[23].x + pts[24].x) / 2, y: (pts[23].y + pts[24].y) / 2, z: (pts[23].z + pts[24].z) / 2 };
      lean = deg(Math.atan2(Hm.x - Sm.x, Hm.y - Sm.y)); torsoLen = Math.hypot(Hm.x - Sm.x, Hm.y - Sm.y);
    }
    // facing direction: depth difference between the shoulders against their on-screen distance
    const dz = (r.z || 0) - (l.z || 0), yaw = deg(Math.atan2(dz, Math.max(sw, 1)));
    const fwd = vis(0) && torsoLen ? clamp((Sm.y - pts[0].y) / torsoLen, 0, 2) : null;        // head height over torso: <0.45 = slouching / leaning in
    const shoulderFrac = sw / W;
    let distance = "ok";
    if (shoulderFrac > 0.55) { distance = "close"; hints.push("Step back a little."); }
    else if (shoulderFrac < 0.14) { distance = "far"; hints.push("Step a little closer."); }
    if (Math.abs(tilt) > 12) hints.push("Level your shoulders.");
    if (Math.abs(yaw) > 28) hints.push("Face the camera for the best fit.");
    if (Math.abs(lean) > 12) hints.push("Stand upright.");
    const edge = 0.02, clipped = pts[11].x < edge * W || pts[12].x > (1 - edge) * W || pts[11].y < edge * H;
    if (clipped) hints.push("Keep your shoulders inside the frame.");
    const q = clamp(1 - Math.abs(tilt) / 40 - Math.abs(yaw) / 90 - Math.abs(lean) / 50 - (distance === "ok" ? 0 : 0.2) - (clipped ? 0.2 : 0), 0, 1);
    return { ok: true, tilt, lean, yaw, distance, hips, legs, feet, torsoLen, headOverTorso: fwd, quality: q, hints, facing: Math.abs(yaw) < 28 ? "front" : (yaw > 0 ? "turned right" : "turned left") };
  }

  /* ---- outline widths from a segmentation mask (mask values 0..1, unmirrored, lm normalised) ----
   * Returns half widths and centre offsets in units of shoulder width, MIRRORED to match the on-screen picture.
   * Arms hanging against the body merge with the torso in a silhouette, so widths are capped at 0.95 shoulder widths. */
  function outlineWidths(mask, mw, mh, lm) {
    const v = (i) => lm[i] && (lm[i].visibility == null ? 1 : lm[i].visibility) > 0.5;
    if (!v(11) || !v(12)) return null;
    const px = (p) => ({ x: p.x * mw, y: p.y * mh }), S1 = px(lm[11]), S2 = px(lm[12]);
    const Sm = { x: (S1.x + S2.x) / 2, y: (S1.y + S2.y) / 2 }, sw = Math.hypot(S1.x - S2.x, S1.y - S2.y);
    if (sw < mw * 0.08) return null;
    const hipsOk = v(23) && v(24);
    let Hm = { x: Sm.x + 0, y: Sm.y + sw * 1.3 };
    if (hipsOk) { const a = px(lm[23]), b = px(lm[24]); Hm = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; }
    const torso = Math.max(Hm.y - Sm.y, sw * 0.6), cap = 0.95 * sw;
    const run = (y) => {
      const row = Math.round(y); if (row < 0 || row >= mh) return null;
      const ax = Sm.x + ((Hm.x - Sm.x) * (y - Sm.y)) / torso; let x0 = Math.round(ax);
      const at = (x) => mask[row * mw + clamp(x, 0, mw - 1)] >= 0.5;
      if (!at(x0)) { let f = false; for (let d = 1; d < sw * 0.25 && !f; d++) for (const s of [-1, 1]) if (at(x0 + s * d)) { x0 += s * d; f = true; break; } if (!f) return null; }
      let l = x0, r = x0;
      while (l > ax - cap && l > 0 && at(l - 1)) l--;
      while (r < ax + cap && r < mw - 1 && at(r + 1)) r++;
      return { l, r, ax };
    };
    const avg = (y) => {
      let n = 0, l = 0, r = 0, a = 0;
      for (let d = -2; d <= 2; d++) { const q = run(y + d); if (q) { n++; l += q.l; r += q.r; a += q.ax; } }
      return n >= 3 ? { half: (r - l) / n / 2 / sw, off: ((l + r) / 2 / n - a / n) / sw } : null;
    };
    const c = avg(Sm.y + 0.16 * torso), h = hipsOk ? avg(Hm.y + 0.02 * torso) : null;
    if (!c) return null;
    return { chestHalf: c.half, chestOff: -c.off, hipHalf: h ? h.half : null, hipOff: h ? -h.off : 0 };
  }
  /* smooth successive outline samples so the garment width does not pulse */
  function blendOutline(prev, cur, k) {
    if (!cur) return prev; if (!prev) return cur; k = k || 0.25;
    const m = (a, b) => (a == null ? b : b == null ? a : a + (b - a) * k);
    return { chestHalf: m(prev.chestHalf, cur.chestHalf), chestOff: m(prev.chestOff, cur.chestOff), hipHalf: m(prev.hipHalf, cur.hipHalf), hipOff: m(prev.hipOff, cur.hipOff) };
  }

  /* ---- sizes ---- */
  const TOP_SIZES = [["XS", 0, 86], ["S", 86, 94], ["M", 94, 102], ["L", 102, 110], ["XL", 110, 118], ["XXL", 118, 1e9]];
  const topSize = (chest) => (TOP_SIZES.find((s) => chest >= s[1] && chest < s[2]) || TOP_SIZES[2])[0];
  const bottomSize = (waistCm) => { const inch = Math.round(waistCm / 2.54 / 2) * 2; return { inch: clamp(inch, 26, 46), label: "W" + clamp(inch, 26, 46) }; };
  const ellipse = (wf, wd) => { const a = wf / 2, b = wd / 2; return Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b))); };

  /* Full estimate from ONE posture sample. Widths are corrected for body turn (1/cos yaw) and thickness uses the saved
   * scan's depth ratio when there is one. Accuracy is a statistical +-4-6 cm; a scan or tape measure beats it. */
  function estimateSize(pts, heightCm, opts) {
    opts = opts || {};
    const need = { 0: "head", 11: "shoulders", 12: "shoulders", 23: "hips", 24: "hips", 27: "feet", 28: "feet" };
    for (const i in need) if (!pts[i] || pts[i].v < 0.5) return { ok: false, reason: "Step back so your head, shoulders, hips and feet are all visible (" + need[i] + " missing)." };
    const d = (a, b) => Math.hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y);
    const ground = (pts[29] && pts[30] && pts[29].v > 0.4 && pts[30].v > 0.4) ? Math.max(pts[29].y, pts[30].y) : Math.max(pts[27].y, pts[28].y) + 0.04 * (Math.max(pts[27].y, pts[28].y) - pts[0].y);
    const hpx = (ground - pts[0].y) / 0.93;
    if (!(hpx > 120)) return { ok: false, reason: "Stand upright and a little further from the camera." };
    const post = analyzePosture(pts, opts.W || 640, opts.H || 480);
    if (Math.abs(post.yaw) > 35 || Math.abs(post.tilt) > 15) return { ok: false, reason: "Face the camera squarely and level your shoulders." };
    const k = heightCm / hpx, turn = 1 / Math.max(Math.cos((post.yaw * Math.PI) / 180), 0.8);
    const sh = d(11, 12) * k * turn, hip = d(23, 24) * k * turn;
    if (sh / hip < 0.9 || sh / heightCm < 0.17) return { ok: false, reason: "Face the camera squarely (arms slightly away from your body)." };
    const mid = (a, b) => ({ x: (pts[a].x + pts[b].x) / 2, y: (pts[a].y + pts[b].y) / 2 });
    const dist = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
    const arm = (a, e, w) => (pts[e].v > 0.4 && pts[w].v > 0.4 ? (d(a, e) + d(e, w)) * k : null);
    const arms = [arm(11, 13, 15), arm(12, 14, 16)].filter((v) => v != null);
    const depth = clamp(opts.depthRatio || 0.66, 0.45, 0.95);
    const chest = ellipse(sh * 0.88, sh * 0.88 * depth), waist = ellipse(hip * 1.5, hip * 1.5 * depth * 0.92), hipC = ellipse(hip * 1.75, hip * 1.75 * depth);
    const inseam = dist(mid(23, 24), mid(27, 28)) * k, torso = dist(mid(11, 12), mid(23, 24)) * k;
    const legLen = (Math.max(pts[27].y, pts[28].y) - Math.max(pts[23].y, pts[24].y)) * k;
    return { ok: true, size: topSize(chest), bottom: bottomSize(waist), cm: { height: heightCm, shoulder: sh, hip, torso, arm: arms.length ? arms.reduce((a, b) => a + b) / arms.length : null, inseam, leg: legLen, chest, waist, hipCirc: hipC }, posture: post };
  }
  function medianEstimate(samples) {
    const ok = samples.filter((s) => s.ok); if (!ok.length) return null;
    const med = (xs) => { xs = xs.filter((x) => x != null).sort((a, b) => a - b); return xs.length ? xs[xs.length >> 1] : null; };
    const cm = {}; for (const key of Object.keys(ok[0].cm)) cm[key] = med(ok.map((s) => s.cm[key]));
    // spread of the chest estimate over the samples tells how steady the reading was
    const cs = ok.map((s) => s.cm.chest).sort((a, b) => a - b), spread = cs[Math.floor(cs.length * 0.9)] - cs[Math.floor(cs.length * 0.1)];
    return { ok: true, size: topSize(cm.chest), bottom: bottomSize(cm.waist), cm, n: ok.length, confidence: spread < 4 ? "high" : spread < 8 ? "medium" : "low" };
  }

  const api = { OneEuro, LandmarkFilter, analyzePosture, outlineWidths, blendOutline, estimateSize, medianEstimate, topSize, bottomSize, ellipse };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.BodyAnalysis = api;
})(typeof window !== "undefined" ? window : globalThis);
