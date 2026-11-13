/* Garment fitting + rendering for the live camera mode.
 *
 * The garment is split into PIECES, each a grid mesh with its own skeleton:
 *   - TORSO  : quad from shoulders + hips (tilt, width, lean), loose-fit bulge, cloth lag
 *   - SLEEVE : one per arm. The flat sleeve in the photo is "straightened" into a tube
 *              and laid along shoulder -> elbow -> wrist, so it bends at the elbow,
 *              matches arm length and thickness, and moves independently of the torso.
 * Realism: secondary motion (hem / cuffs lag behind the body), fold shading where the cloth
 * is compressed, ambient occlusion at the armpits / sides / elbow bends, and in index.html a
 * light match + contact shadow, and the user's hands/forearms/head drawn back over the cloth.
 *
 * Geometry is pure functions (no DOM) so it can be unit-tested in Node.
 */
(function (root) {
  "use strict";

  const LONG = ["dress", "saree", "kurta", "gown", "coat"];
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const add = (a, b) => ({ x: a.x + b.x, y: a.y + b.y });
  const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y });
  const mul = (a, k) => ({ x: a.x * k, y: a.y * k });
  const len = (a) => Math.hypot(a.x, a.y);
  const unit = (a) => { const l = len(a) || 1; return { x: a.x / l, y: a.y / l }; };
  const lerp = (a, b, t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
  const dot = (a, b) => a.x * b.x + a.y * b.y;
  const rot = (a, ang) => { const c = Math.cos(ang), s = Math.sin(ang); return { x: a.x * c - a.y * s, y: a.x * s + a.y * c }; };
  const smooth01 = (a, b, x) => { const t = clamp((x - a) / (b - a || 1), 0, 1); return t * t * (3 - 2 * t); };
  const gauss = (x, s) => Math.exp(-(x * x) / (2 * s * s));

  const TC = 14, TRW = 18;      // torso grid
  const SU = 10, SV = 6;        // sleeve grid (along arm x across arm)

  /* ================= 1. understand the garment image ================= */
  function analyzeGarment(alpha, w, h, opts) {
    const minX = new Int32Array(h).fill(-1), maxX = new Int32Array(h).fill(-1);
    for (let y = 0; y < h; y++) {
      let a = -1, b = -1; const row = y * w;
      for (let x = 0; x < w; x++) if (alpha[row + x] > 128) { if (a < 0) a = x; b = x; }
      minX[y] = a; maxX[y] = b;
    }
    const med = (arr) => { const v = Array.from(arr).filter((x) => x >= 0).sort((p, q) => p - q); return v.length ? v[v.length >> 1] : -1; };
    const y0 = Math.floor(h * 0.62), y1 = Math.floor(h * 0.90);
    const bl = med(minX.slice(y0, y1)), br = med(maxX.slice(y0, y1));
    let sL = 0, sR = 1, ts = 0.3, sleeves = false;
    if (bl >= 0 && br > bl) {
      const bodyW = br - bl + 1;
      let tl = 1e9, tr = -1;
      for (let y = Math.floor(h * 0.08); y < Math.floor(h * 0.30); y++)
        if (minX[y] >= 0) { tl = Math.min(tl, minX[y]); tr = Math.max(tr, maxX[y]); }
      if (tr > 0 && tr - tl + 1 > bodyW * 1.18 && bl / w > 0.04 && (br + 1) / w < 0.96) {
        sleeves = true; sL = bl / w; sR = (br + 1) / w;
        let last = 0;
        for (let y = 0; y < h * 0.6; y++) if (minX[y] >= 0 && maxX[y] - minX[y] + 1 > bodyW * 1.10) last = y;
        ts = clamp((last + 1) / h, 0.12, 0.55);
      }
    }
    const ext = (ya, yb) => {
      let a = 1e9, b = -1;
      for (let y = Math.floor(h * ya); y < Math.floor(h * yb); y++) if (minX[y] >= 0) { a = Math.min(a, minX[y]); b = Math.max(b, maxX[y]); }
      return b >= 0 ? [a / w, (b + 1) / w] : [0, 1];
    };
    let tL = sL, tR = sR, bL = sL, bR = sR;
    if (!sleeves) {
      [tL, tR] = ext(0.12, 0.25); [bL, bR] = ext(0.90, 0.99);
      if (tR - tL < 0.15 || bR - bL < 0.15) { tL = bL = 0; tR = bR = 1; }
    }
    let isModel = false;
    if (opts && opts.model) {          // a person wearing the garment: shoulders are known, arms hang beside the torso
      isModel = true; sleeves = false; tL = opts.model.tL; tR = opts.model.tR;
      [bL, bR] = ext(0.90, 0.99); if (bR - bL < 0.15) { bL = tL; bR = tR; }
    }
    const alphaAt = (x, y) => alpha[clamp(Math.round(y), 0, h - 1) * w + clamp(Math.round(x), 0, w - 1)];
    const cellOcc = (pt, C, R) => {
      const occ = new Uint8Array(C * R), W1 = C + 1;
      for (let j = 0; j < R; j++) for (let i = 0; i < C; i++) {
        const k = (a, b) => (b * W1 + a) * 2;
        const pts = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(([a, b]) => [pt[k(a, b)], pt[k(a, b) + 1]]);
        const cx = (pts[0][0] + pts[2][0]) / 2, cy = (pts[0][1] + pts[2][1]) / 2;
        occ[j * C + i] = (alphaAt(cx, cy) > 10 || pts.some(([x, y]) => alphaAt(x, y) > 10)) ? 1 : 0;
      }
      return occ;
    };

    // --- torso piece source grid ---
    const ta = sleeves ? sL * w : 0, tb = sleeves ? sR * w : w;
    const tsrc = new Float32Array((TC + 1) * (TRW + 1) * 2);
    for (let j = 0; j <= TRW; j++) for (let i = 0; i <= TC; i++) {
      const k = (j * (TC + 1) + i) * 2; tsrc[k] = ta + ((tb - ta) * i) / TC; tsrc[k + 1] = (h * j) / TRW;
    }
    const torso = { cols: TC, rows: TRW, src: tsrc, occ: cellOcc(tsrc, TC, TRW) };

    // silhouette profile of the torso part (centre + width per row): drives the 3D loft
    const SK = 24, scx = new Float32Array(SK + 1), swd = new Float32Array(SK + 1);
    let lc = (ta + tb) / 2, lw = tb - ta;
    for (let j = 0; j <= SK; j++) {
      const y = clamp(Math.round((h * j) / SK), 0, h - 1);
      let a = minX[y], b = maxX[y];
      if (a >= 0) { a = Math.max(a, ta); b = Math.min(b, tb); }
      if (a >= 0 && b > a) { lc = (a + b + 1) / 2; lw = b - a + 1; }
      scx[j] = lc; swd[j] = lw;
    }
    for (let pass = 0; pass < 2; pass++) for (let j = 1; j < SK; j++) { swd[j] = (swd[j - 1] + 2 * swd[j] + swd[j + 1]) / 4; scx[j] = (scx[j - 1] + 2 * scx[j] + scx[j + 1]) / 4; }
    const silo = { K: SK, cx: scx, wd: swd, ta, tb };

    // --- sleeve pieces: straighten each flat sleeve into (along-arm x across-arm) ---
    const sl = [];
    if (sleeves) {
      const yMax = Math.min(h, Math.ceil(h * Math.min(ts * 1.35 + 0.05, 0.85)));   // sleeves live in the upper part only
      const colRange = (x) => {
        x = clamp(Math.round(x), 0, w - 1); let a = -1, b = -1;
        for (let y = 0; y < yMax; y++) if (alpha[y * w + x] > 128) { if (a < 0) a = y; b = y; }
        return a < 0 ? null : [a, b + 1];
      };
      const make = (side, edgePx, endPx) => {
        if (Math.abs(endPx - edgePx) < w * 0.03) return null;
        const xs = [], top = [], bot = []; let lt = h * 0.1, lb = h * 0.3;
        for (let k = 0; k <= SU; k++) {
          const x = edgePx + (endPx - edgePx) * (k / SU) * 0.985 + (k === 0 ? side * 1.5 : 0);   // root column sits just OUTSIDE the torso edge
          const r = colRange(x); if (r) { lt = r[0]; lb = r[1]; }
          xs.push(x); top.push(lt); bot.push(lb);
        }
        for (let pass = 0; pass < 2; pass++) for (let k = 1; k < SU; k++) {
          top[k] = (top[k - 1] + 2 * top[k] + top[k + 1]) / 4; bot[k] = (bot[k - 1] + 2 * bot[k] + bot[k + 1]) / 4;
        }
        const cen = (k) => (top[k] + bot[k]) / 2;
        let arc = 0; const wN = [];
        for (let k = 1; k <= SU; k++) arc += Math.hypot(xs[k] - xs[k - 1], cen(k) - cen(k - 1));
        for (let k = 0; k <= SU; k++) {
          const k0 = Math.max(0, k - 1), k1 = Math.min(SU, k + 1);
          const dxx = Math.abs(xs[k1] - xs[k0]), dc = cen(k1) - cen(k0);
          wN.push(Math.max(bot[k] - top[k], 2) * clamp(dxx / (Math.hypot(dxx, dc) || 1), 0.35, 1));
        }
        const src = new Float32Array((SU + 1) * (SV + 1) * 2);
        for (let j = 0; j <= SV; j++) for (let i = 0; i <= SU; i++) {
          const k = (j * (SU + 1) + i) * 2; src[k] = xs[i]; src[k + 1] = top[i] + (j / SV) * (bot[i] - top[i]);
        }
        return { side, cols: SU, rows: SV, src, occ: new Uint8Array(SU * SV).fill(1), arc: Math.max(arc, 1), wN, xs, top, bot };
      };
      let xl = 1e9, xr = -1;
      for (let y = 0; y < h; y++) if (minX[y] >= 0) { xl = Math.min(xl, minX[y]); xr = Math.max(xr, maxX[y]); }
      const L = make(-1, sL * w, xl), R = make(1, sR * w, xr);
      if (L && R) sl.push(L, R); else sleeves = false;
    }
    return { sL, sR, tL, tR, bL, bR, ts, sleeves, w, h, torso, sl, silo, model: isModel, alpha };
  }

  /* ================= 2. understand the body ================= */
  function bodyModel(pts, cat, opts) {
    opts = opts || {};
    let L = [11, 13, 23, 25], R = [12, 14, 24, 26];          // shoulder, elbow, hip, knee
    if (pts[11].x > pts[12].x) { const t = L; L = R; R = t; } // L = whoever is on the canvas-left
    const S1 = pts[L[0]], S2 = pts[R[0]];
    const sw = Math.max(len(sub(S2, S1)), 20);
    const across = unit(sub(S2, S1));
    let down = { x: -across.y, y: across.x };
    const hipsOk = pts[L[2]].v > 0.5 && pts[R[2]].v > 0.5;
    let H1, H2;
    if (hipsOk) {
      H1 = pts[L[2]]; H2 = pts[R[2]];
      const d = unit(sub(lerp(H1, H2, 0.5), lerp(S1, S2, 0.5)));
      if (dot(d, down) > 0.5) down = d;
    } else {
      H1 = add(add(S1, mul(down, sw * 1.3)), mul(across, sw * 0.08));
      H2 = sub(add(S2, mul(down, sw * 1.3)), mul(across, sw * 0.08));
    }
    const Sm = lerp(S1, S2, 0.5), Hm = lerp(H1, H2, 0.5);
    const torsoLen = Math.max(dot(sub(Hm, Sm), down), sw * 0.8);
    const up = mul(down, -1);

    const long = LONG.includes(cat);
    const kneesOk = pts[L[3]].v > 0.5 && pts[R[3]].v > 0.5;
    let hem;
    if (long) hem = kneesOk ? Math.max(dot(sub(lerp(pts[L[3]], pts[R[3]], 0.5), Hm), down), 0) * 0.95 : torsoLen * 0.95;
    else hem = torsoLen * (cat === "jacket" || cat === "hoodie" || cat === "blazer" ? 0.22 : 0.14);

    const ext = sw * 0.12;
    let TL = add(add(S1, mul(across, -ext)), mul(up, torsoLen * 0.10));
    let TR = add(add(S2, mul(across, ext)), mul(up, torsoLen * 0.10));
    let BL = add(add(H1, mul(across, -sw * 0.10)), mul(down, hem));
    let BR = add(add(H2, mul(across, sw * 0.10)), mul(down, hem));
    // measured outline (see body.js outlineWidths): half widths / centre offsets in units of shoulder width, already mirrored
    const ol = opts.outline;
    if (ol && ol.chestHalf) {
      const half = clamp(ol.chestHalf, 0.56, 0.78) * sw, c = add(Sm, mul(across, clamp(ol.chestOff || 0, -0.12, 0.12) * sw));
      TL = add(add(c, mul(across, -half)), mul(up, torsoLen * 0.10)); TR = add(add(c, mul(across, half)), mul(up, torsoLen * 0.10));
    }
    if (ol && ol.hipHalf && hipsOk) {
      const half = clamp(ol.hipHalf, 0.5, 0.85) * sw, c = add(Hm, mul(across, clamp(ol.hipOff || 0, -0.12, 0.12) * sw));
      BL = add(add(c, mul(across, -half)), mul(down, hem)); BR = add(add(c, mul(across, half)), mul(down, hem));
    }

    // arm chain: elbow, wrist, hand (fall back to a relaxed arm hanging down if not tracked)
    const joint = (i, base, dir, f) => (pts[i].v > 0.4 ? { x: pts[i].x, y: pts[i].y } : add(base, mul(dir, f)));
    const E1 = joint(L[1], S1, down, sw * 0.75), E2 = joint(R[1], S2, down, sw * 0.75);
    const W1 = joint(L[1] + 2, E1, unit(sub(E1, S1)), sw * 0.7), W2 = joint(R[1] + 2, E2, unit(sub(E2, S2)), sw * 0.7);
    const hand = (i, Wr, E) => (pts[i].v > 0.4 ? { x: pts[i].x, y: pts[i].y } : add(Wr, mul(sub(Wr, E), 0.35)));
    const Hd1 = hand(L[1] + 6, W1, E1), Hd2 = hand(R[1] + 6, W2, E2);

    let head = null;
    if (pts[7].v > 0.4 && pts[8].v > 0.4) {
      const e = len(sub(pts[7], pts[8]));
      head = { c: add(lerp(pts[7], pts[8], 0.5), mul(down, e * 0.15)), r: e * 0.64 };
    }
    const real = { E1, E2, W1, W2, Hd1, Hd2, head };

    // ---- depth (MediaPipe z, already converted to "pixels toward the camera" by the caller) ----
    const Zp = (i) => (pts[i] && pts[i].z) || 0, zOf = (i, fallback) => (pts[i].v > 0.4 ? Zp(i) : fallback);
    const zS1 = Zp(L[0]), zS2 = Zp(R[0]), zSm = (zS1 + zS2) / 2;
    const zHm = hipsOk ? (Zp(L[2]) + Zp(R[2])) / 2 : zSm;
    const A3 = { x: S2.x - S1.x, y: S2.y - S1.y, z: zS2 - zS1 }, D3 = { x: Hm.x - Sm.x, y: Hm.y - Sm.y, z: zHm - zSm };
    let F3 = { x: A3.y * D3.z - A3.z * D3.y, y: A3.z * D3.x - A3.x * D3.z, z: A3.x * D3.y - A3.y * D3.x };   // A x D = forward
    const fl = Math.hypot(F3.x, F3.y, F3.z) || 1; F3 = { x: F3.x / fl, y: F3.y / fl, z: F3.z / fl };
    if (F3.z < 0) F3 = { x: -F3.x, y: -F3.y, z: -F3.z };                                                       // always facing the camera
    const ze1 = zOf(L[1], zS1), ze2 = zOf(R[1], zS2);
    const zw1 = zOf(L[1] + 2, ze1), zw2 = zOf(R[1] + 2, ze2);
    const z3 = {
      S1: zS1, S2: zS2, Sm: zSm, Hm: zHm, E1: ze1, E2: ze2, W1: zw1, W2: zw2,
      Hd1: zOf(L[1] + 6, zw1), Hd2: zOf(R[1] + 6, zw2), head: (Zp(7) + Zp(8)) / 2 || Zp(0), F: F3,
    };

    // user tweaks: scale about the quad centre, shift vertically (garment points only)
    const C = mul(add(add(TL, TR), add(BL, BR)), 0.25), k = opts.scale || 1, dy = opts.dy || 0;
    const T = (p) => add(add(C, mul(sub(p, C), k)), { x: 0, y: dy });
    return {
      T, TL: T(TL), TR: T(TR), BL: T(BL), BR: T(BR), S1: T(S1), S2: T(S2), H1: T(H1), H2: T(H2), hipsOk, torsoLen: torsoLen * k,
      E1: T(E1), E2: T(E2), W1: T(W1), W2: T(W2), sw: sw * k, across, down, real, z3, tracked: true,
    };
  }

  /* ================= 3. build the deformed pieces ================= */
  function torsoQuad(an, body) {
    const { tL, tR, bL, bR, w, h } = an;
    const tw = tR - tL, bw = bR - bL;
    let { TL, TR, BL, BR } = body;
    const topW = len(sub(TR, TL));
    const flare = clamp(bw / tw, 0.8, 1.9);
    if (flare > 1.05) {                                        // dress / skirt: hem as wide as in the photo
      const Bm = lerp(BL, BR, 0.5), half = Math.max(len(sub(BR, BL)), topW * flare) / 2, ax = unit(sub(TR, TL));
      BL = sub(Bm, mul(ax, half)); BR = add(Bm, mul(ax, half));
    }
    const dv = unit(add(sub(BL, TL), sub(BR, TR)));            // keep believable proportions
    const natH = (topW * (h / w)) / tw;
    const curH = (dot(sub(BL, TL), dv) + dot(sub(BR, TR), dv)) / 2;
    const shift = mul(dv, clamp(curH, natH * (an.model ? 0.97 : 0.55), natH * (an.model ? 1.03 : 1.6)) - curH);   // photos of a model keep their real proportions
    BL = add(BL, shift); BR = add(BR, shift);
    const Tq = (s, t) => lerp(lerp(TL, TR, (s - tL) / tw), lerp(BL, BR, (s - bL) / (bw || 1)), t);
    return { TL, TR, BL, BR, Tq, sc: topW / (tw * w), topW };
  }

  /* cloth lag: points lower on the garment follow the body with a delay */
  function lagged(state, id, tgt, cols, rows, rate) {
    const prev = state && state[id];
    const out = new Float32Array(tgt.length);
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
      const k = (j * (cols + 1) + i) * 2, a = prev ? rate(i, j) : 1;
      out[k] = prev ? prev[k] + (tgt[k] - prev[k]) * a : tgt[k];
      out[k + 1] = prev ? prev[k + 1] + (tgt[k + 1] - prev[k + 1]) * a : tgt[k + 1];
    }
    if (state) state[id] = out;
    return out;
  }

  /* compression (>0 = cloth bunched up vs where the body wants it) from the lag displacement */
  function compression(cols, rows, dst, tgt) {
    const out = new Float32Array((cols + 1) * (rows + 1));
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
      let r = 0, n = 0;
      for (const [di, dj] of [[1, 0], [0, 1]]) {
        const i2 = i + di > cols ? i - di : i + di, j2 = j + dj > rows ? j - dj : j + dj;
        const a = (j * (cols + 1) + i) * 2, b = (j2 * (cols + 1) + i2) * 2;
        const d1 = Math.hypot(dst[a] - dst[b], dst[a + 1] - dst[b + 1]), d0 = Math.hypot(tgt[a] - tgt[b], tgt[a + 1] - tgt[b + 1]);
        r += d1 / Math.max(d0, 1e-3); n++;
      }
      out[j * (cols + 1) + i] = clamp(1 - r / n, -0.4, 0.5);
    }
    return out;
  }

  function torsoPiece(an, q, body, state) {
    const { torso, w, h, ts } = an, { cols, rows, src } = torso;
    const ax = unit(sub(q.TR, q.TL)), mid = (an.tL + an.tR) / 2, tw = an.tR - an.tL;
    const tgt = new Float32Array((cols + 1) * (rows + 1) * 2);
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
      const k = (j * (cols + 1) + i) * 2, s = src[k] / w, t = src[k + 1] / h;
      let p = q.Tq(s, t);
      p = add(p, mul(ax, ((s - mid) / tw) * 2 * q.topW * 0.035 * Math.sin(Math.PI * t)));   // loose-fit billow
      tgt[k] = p.x; tgt[k + 1] = p.y;
    }
    const dst = lagged(state, "torso", tgt, cols, rows, (i, j) => 1 - 0.55 * (j / rows));
    const comp = compression(cols, rows, dst, tgt), shade = new Float32Array((cols + 1) * (rows + 1));
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
      const k = j * (cols + 1) + i, s = i / cols, t = j / rows;
      const side = Math.pow(Math.abs(2 * s - 1), 3);
      const ao = 1 - 0.22 * side * (0.5 + 0.5 * gauss(t - ts, 0.18));          // dark at sides, darkest at the armpits
      const hem = 1 - 0.10 * smooth01(0.8, 1, t);
      const fold = Math.max(comp[k], 0) * 1.7 * (0.6 + 0.4 * Math.sin(i * 1.9 + j * 1.3 + 0.5));
      shade[k] = clamp(ao * hem * (1 - fold), 0.55, 1);
    }
    return { id: "torso", cols, rows, src, dst, occ: torso.occ, shade };
  }

  function sleevePiece(sl, an, body, sc, state) {
    const left = sl.side < 0, sw = body.sw;
    const S = left ? body.S1 : body.S2, E = left ? body.E1 : body.E2, Wr = left ? body.W1 : body.W2;
    const root = lerp(S, left ? body.TL : body.TR, 0.55);
    const l1 = Math.max(len(sub(E, root)), sw * 0.35), l2 = Math.max(len(sub(Wr, E)), sw * 0.3);
    const u1 = unit(sub(E, root)), u2 = unit(sub(Wr, E));
    // sleeve length: natural size from the photo, but a long sleeve is snapped to the wearer's wrist
    const natural = sl.arc * sc, isLong = sl.arc / ((an.tR - an.tL) * an.w) > 0.85;
    const Ld = clamp(isLong ? (l1 + l2) * 0.97 : natural, sw * 0.25, (l1 + l2) * 0.98);
    const tangent = (d) => unit(lerp(u1, u2, smooth01(l1 * 0.88, l1 * 1.12, d)));
    const posAt = (d) => (d <= l1 ? add(root, mul(u1, d)) : add(E, mul(u2, d - l1)));
    const bendAng = Math.atan2(u1.x * u2.y - u1.y * u2.x, dot(u1, u2));            // signed elbow bend
    const armW = 0.30 * sw;
    const { cols, rows } = sl, tgt = new Float32Array((cols + 1) * (rows + 1) * 2);
    const nSign = left ? Math.PI / 2 : -Math.PI / 2;
    for (let i = 0; i <= cols; i++) {
      const d = (Ld * i) / cols, P = posAt(d), n = rot(tangent(d), nSign);
      const u = i / cols;                                    // sleeve hugs the arm: loose at the shoulder, narrower at the cuff
      const wd = clamp(sl.wN[i] * sc, armW * 1.1, armW * (1.75 - 0.4 * u));
      for (let j = 0; j <= rows; j++) {
        const p = add(P, mul(n, (0.5 - j / rows) * wd)), k = (j * (cols + 1) + i) * 2;
        tgt[k] = p.x; tgt[k + 1] = p.y;
      }
    }
    const id = left ? "slL" : "slR";
    const dst = lagged(state, id, tgt, cols, rows, (i) => 1 - 0.3 * (i / cols));
    const comp = compression(cols, rows, dst, tgt), shade = new Float32Array((cols + 1) * (rows + 1));
    const elbowU = clamp(l1 / Ld, 0, 1);
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
      const k = j * (cols + 1) + i, u = i / cols, v = j / rows;
      const edge = 1 - 0.20 * Math.pow(Math.abs(2 * v - 1), 2) - 0.10 * v;       // round tube, underside darker
      const innerSide = bendAng * (left ? 1 : -1) > 0 ? v : 1 - v;                // inside of the elbow crease
      const crease = 0.30 * clamp(Math.abs(bendAng) / 1.2, 0, 1) * gauss(u - elbowU, 0.12) * (0.35 + 0.65 * innerSide);
      const root_ = 1 - 0.18 * gauss(u, 0.14);                                    // armpit
      const fold = Math.max(comp[k], 0) * 1.7 * (0.6 + 0.4 * Math.sin(i * 2.3 + j * 1.1));
      shade[k] = clamp(edge * root_ * (1 - crease) * (1 - fold), 0.5, 1);
    }
    return { id, cols, rows, src: sl.src, dst, occ: sl.occ, shade, cuff: { p: posAt(Ld), onForearm: Ld > l1 } };
  }

  /* state: pass the same object every frame (enables cloth lag); {} again to reset */
  function buildPieces(an, body, state) {
    const q = torsoQuad(an, body), pieces = [];
    if (an.sleeves) for (const s of an.sl) pieces.push(sleevePiece(s, an, body, q.sc, state));
    pieces.push(torsoPiece(an, q, body, state));
    return pieces;
  }

  /* ================= 4. draw ================= */
  function drawTri(ctx, img, sx0, sy0, sx1, sy1, sx2, sy2, d0, d1, d2) {
    const u1x = sx1 - sx0, u1y = sy1 - sy0, u2x = sx2 - sx0, u2y = sy2 - sy0;
    const det = u1x * u2y - u2x * u1y;
    if (Math.abs(det) < 1e-6) return;
    const v1x = d1.x - d0.x, v1y = d1.y - d0.y, v2x = d2.x - d0.x, v2y = d2.y - d0.y;
    const a = (v1x * u2y - v2x * u1y) / det, c = (v2x * u1x - v1x * u2x) / det;
    const b = (v1y * u2y - v2y * u1y) / det, d = (v2y * u1x - v1y * u2x) / det;
    const e = d0.x - a * sx0 - c * sy0, f = d0.y - b * sx0 - d * sy0;
    const cx = (d0.x + d1.x + d2.x) / 3, cy = (d0.y + d1.y + d2.y) / 3;
    const grow = (p) => { const dx = p.x - cx, dy = p.y - cy, l = Math.hypot(dx, dy) || 1; return { x: p.x + (dx / l) * 0.7, y: p.y + (dy / l) * 0.7 }; };
    const g0 = grow(d0), g1 = grow(d1), g2 = grow(d2);
    ctx.save();
    ctx.beginPath(); ctx.moveTo(g0.x, g0.y); ctx.lineTo(g1.x, g1.y); ctx.lineTo(g2.x, g2.y); ctx.closePath(); ctx.clip();
    ctx.transform(a, b, c, d, e, f);
    ctx.drawImage(img, 0, 0);
    ctx.restore();
  }

  function drawPiece(ctx, img, p, kx, ky, srcOffset) {
    const { cols, rows, src, dst, occ } = p, W1 = cols + 1;
    const o = srcOffset || 0;
    const S = (i, j) => { const k = (j * W1 + i) * 2; return [src[k] * kx + o, src[k + 1] * ky + o]; };
    const D = (i, j) => { const k = (j * W1 + i) * 2; return { x: dst[k], y: dst[k + 1] }; };
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      if (!occ[j * cols + i]) continue;
      const a = S(i, j), b = S(i + 1, j), c = S(i + 1, j + 1), d = S(i, j + 1);
      drawTri(ctx, img, a[0], a[1], b[0], b[1], c[0], c[1], D(i, j), D(i + 1, j), D(i + 1, j + 1));
      drawTri(ctx, img, a[0], a[1], c[0], c[1], d[0], d[1], D(i, j), D(i + 1, j + 1), D(i, j + 1));
    }
  }

  /* env = {layer:{canvas,ctx}, shade:{canvas,ctx}, tinies:{}, noise:CanvasPattern|null}
   * Draws pieces (each may carry its own tex/kx/ky) with fold / occlusion shading into env.layer. */
  function renderPieces(env, pieces, tex, kx, ky) {
    const { layer, shade } = env, W = layer.canvas.width, H = layer.canvas.height;
    layer.ctx.setTransform(1, 0, 0, 1, 0, 0); layer.ctx.globalCompositeOperation = "source-over"; layer.ctx.globalAlpha = 1;
    layer.ctx.clearRect(0, 0, W, H); shade.ctx.clearRect(0, 0, W, H);
    for (const p of pieces) drawPiece(layer.ctx, p.tex || tex, p, p.kx || kx, p.ky || ky, 0);

    // shading: one grey pixel per vertex, smoothly interpolated across each cell, clipped to the cloth
    for (const p of pieces) {
      let t = env.tinies[p.id];
      if (!t || t.width !== p.cols + 1 || t.height !== p.rows + 1) {
        t = document.createElement("canvas"); t.width = p.cols + 1; t.height = p.rows + 1; env.tinies[p.id] = t;
      }
      const tc = t.getContext("2d"), img = tc.createImageData(t.width, t.height);
      for (let i = 0; i < p.shade.length; i++) { const g = Math.round(p.shade[i] * 255); img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = g; img.data[i * 4 + 3] = 255; }
      tc.putImageData(img, 0, 0);
      const { cols, rows, dst, occ } = p, W1 = cols + 1;
      const D = (i, j) => { const k = (j * W1 + i) * 2; return { x: dst[k], y: dst[k + 1] }; };
      for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
        if (!occ[j * cols + i]) continue;
        drawTri(shade.ctx, t, i + .5, j + .5, i + 1.5, j + .5, i + 1.5, j + 1.5, D(i, j), D(i + 1, j), D(i + 1, j + 1));
        drawTri(shade.ctx, t, i + .5, j + .5, i + 1.5, j + 1.5, i + .5, j + 1.5, D(i, j), D(i + 1, j + 1), D(i, j + 1));
      }
    }
    shade.ctx.globalCompositeOperation = "destination-in"; shade.ctx.drawImage(layer.canvas, 0, 0);
    shade.ctx.globalCompositeOperation = "source-over";
    layer.ctx.globalCompositeOperation = "multiply"; layer.ctx.drawImage(shade.canvas, 0, 0);
    if (env.noise) {                                           // faint sensor grain so the cloth doesn't look too clean
      layer.ctx.globalCompositeOperation = "source-atop"; layer.ctx.globalAlpha = 0.08;
      layer.ctx.fillStyle = env.noise; layer.ctx.fillRect(0, 0, W, H);
    }
    layer.ctx.globalCompositeOperation = "source-over"; layer.ctx.globalAlpha = 1;
    return pieces;
  }
  function renderGarment(env, tex, an, body, state) {
    return renderPieces(env, buildPieces(an, body, state), tex, tex.width / an.w, tex.height / an.h);
  }

  /* ================= 5. body measurements (approximate) ================= */
  const SIZES = [["XS", 0, 86], ["S", 86, 94], ["M", 94, 102], ["L", 102, 110], ["XL", 110, 118], ["XXL", 118, 1e9]];

  function measureBody(pts, heightCm) {
    const need = { 0: "head", 11: "shoulders", 12: "shoulders", 23: "hips", 24: "hips", 27: "feet", 28: "feet" };
    for (const i in need) if (!pts[i] || pts[i].v < 0.5) return { ok: false, reason: "Step back so your head, shoulders, hips and feet are all visible (" + need[i] + " missing)." };
    const d = (a, b) => len(sub(pts[a], pts[b]));
    const ground = (pts[29] && pts[30] && pts[29].v > 0.4 && pts[30].v > 0.4)
      ? Math.max(pts[29].y, pts[30].y)
      : Math.max(pts[27].y, pts[28].y) + 0.04 * (Math.max(pts[27].y, pts[28].y) - pts[0].y);
    const hpx = (ground - pts[0].y) / 0.93;
    if (!(hpx > 120)) return { ok: false, reason: "Stand upright and a little further from the camera." };
    const k = heightCm / hpx;
    const sh = d(11, 12) * k, hip = d(23, 24) * k;
    if (sh / hip < 0.9 || sh / heightCm < 0.17) return { ok: false, reason: "Face the camera squarely (arms slightly away from your body)." };
    const mid = (a, b) => lerp(pts[a], pts[b], 0.5);
    const torso = len(sub(mid(11, 12), mid(23, 24))) * k;
    const arm = (a, e, w) => (pts[e].v > 0.4 && pts[w].v > 0.4 ? (d(a, e) + d(e, w)) * k : null);
    const arms = [arm(11, 13, 15), arm(12, 14, 16)].filter((v) => v != null);
    const inseam = len(sub(mid(23, 24), mid(27, 28))) * k;
    const chest = sh * 2.3, waist = hip * 2.1;
    const size = (SIZES.find((s) => chest >= s[1] && chest < s[2]) || SIZES[2])[0];
    return { ok: true, size, cm: { height: heightCm, shoulder: sh, hip, torso, arm: arms.length ? arms.reduce((a, b) => a + b) / arms.length : null, inseam, chest, waist } };
  }

  function medianMeasure(samples) {
    const ok = samples.filter((s) => s.ok);
    if (!ok.length) return null;
    const med = (xs) => { xs = xs.filter((x) => x != null).sort((a, b) => a - b); return xs.length ? xs[xs.length >> 1] : null; };
    const cm = {};
    for (const key of Object.keys(ok[0].cm)) cm[key] = med(ok.map((s) => s.cm[key]));
    const size = (SIZES.find((s) => cm.chest >= s[1] && cm.chest < s[2]) || SIZES[2])[0];
    return { ok: true, size, cm, n: ok.length };
  }

  /* ================= 6. silhouette scan (front + side -> circumferences) =================
   * mask: segmentation values (0..1, mw x mh); lm: NORMALISED landmarks (x,y 0..1, visibility), unmirrored.
   * Widths are measured on the silhouette row that contains the torso axis, so arms held away from the
   * body (a small gap) are not counted. cm/px comes from the user's real height. */
  const sizeFromChest = (chest) => (SIZES.find((s) => chest >= s[1] && chest < s[2]) || SIZES[2])[0];
  const ellipseCirc = (wf, wd) => { const a = wf / 2, b = wd / 2; return Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b))); };   // Ramanujan

  function scanLevels(mask, mw, mh, lm, heightCm) {
    for (const i of [0, 11, 12, 23, 24, 27, 28]) if (!lm[i] || (lm[i].visibility == null ? 1 : lm[i].visibility) < 0.5) return { ok: false, reason: "Step back so your whole body is visible." };
    const px = (p) => ({ x: p.x * mw, y: p.y * mh });
    const nose = px(lm[0]), S1 = px(lm[11]), S2 = px(lm[12]), H1 = px(lm[23]), H2 = px(lm[24]);
    const heels = lm[29] && lm[30] && (lm[29].visibility || 1) > 0.4 && (lm[30].visibility || 1) > 0.4;
    const ankleY = Math.max(lm[27].y, lm[28].y) * mh;
    const ground = heels ? Math.max(lm[29].y, lm[30].y) * mh : ankleY + 0.04 * (ankleY - nose.y);
    const hpx = (ground - nose.y) / 0.93;
    if (!(hpx > mh * 0.5)) return { ok: false, reason: "Stand further from the camera so your body fills the frame." };
    const k = heightCm / hpx, Sm = lerp(S1, S2, 0.5), Hm = lerp(H1, H2, 0.5), torso = Hm.y - Sm.y;
    if (torso < hpx * 0.18) return { ok: false, reason: "Stand upright." };
    const swPx = Math.max(len(sub(S1, S2)), hpx * 0.08);
    const run = (y) => {
      const row = Math.round(y); if (row < 0 || row >= mh) return null;
      const ax = Sm.x + ((Hm.x - Sm.x) * (y - Sm.y)) / torso;
      let x0 = Math.round(ax);
      if (mask[row * mw + clamp(x0, 0, mw - 1)] < 0.5) {                  // axis can fall in a gap: look nearby
        let found = false;
        for (let d = 1; d < swPx * 0.25 && !found; d++) for (const s of [-1, 1]) { const xx = clamp(x0 + s * d, 0, mw - 1); if (mask[row * mw + xx] >= 0.5) { x0 = xx; found = true; break; } }
        if (!found) return null;
      }
      let l = x0, r = x0;
      while (l > 0 && mask[row * mw + l - 1] >= 0.5) l--;
      while (r < mw - 1 && mask[row * mw + r + 1] >= 0.5) r++;
      return (r - l + 1) * k;
    };
    const avg = (y) => { const v = []; for (let d = -2; d <= 2; d++) { const w = run(y + d); if (w != null) v.push(w); } return v.length >= 3 ? v.reduce((a, b) => a + b) / v.length : null; };
    const w = { chest: avg(Sm.y + 0.2 * torso), waist: avg(Sm.y + 0.62 * torso), hip: avg(Hm.y + 0.05 * torso) };
    for (const key in w) if (w[key] == null || w[key] < 12 || w[key] > 75) return { ok: false, reason: "Could not see a clean outline. Use a plain background and good light, and keep your arms slightly away from your body." };
    return { ok: true, w };
  }

  function medianScan(samples) {
    const ok = samples.filter((s) => s.ok); if (ok.length < 8) return null;
    const med = (xs) => { xs = xs.slice().sort((a, b) => a - b); return xs[xs.length >> 1]; };
    return { chest: med(ok.map((s) => s.w.chest)), waist: med(ok.map((s) => s.w.waist)), hip: med(ok.map((s) => s.w.hip)) };
  }

  /* front/side: results of medianScan; lengths: medianMeasure(...).cm (or null) */
  function buildProfile(heightCm, front, side, lengths) {
    const chest = ellipseCirc(front.chest, side.chest), waist = ellipseCirc(front.waist, side.waist), hip = ellipseCirc(front.hip, side.hip);
    const L = lengths || {};
    return {
      height_cm: heightCm, chest_cm: chest, waist_cm: waist, hip_cm: hip,
      shoulder_cm: L.shoulder || null, torso_cm: L.torso || null, arm_cm: L.arm || null, inseam_cm: L.inseam || null,
      depth_ratio: clamp(side.chest / front.chest, 0.4, 1.0), size: sizeFromChest(chest),
    };
  }

  const api = { analyzeGarment, bodyModel, buildPieces, renderGarment, renderPieces, torsoQuad, lagged, compression, unit, lerp, sub, add, mul, dot, clamp, smooth01, gauss, measureBody, medianMeasure, scanLevels, medianScan, buildProfile, ellipseCirc, sizeFromChest, LONG };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.TryFit = api;
})(typeof window !== "undefined" ? window : globalThis);
