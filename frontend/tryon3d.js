/* 3D garment try-on (no external libraries).
 *
 *   pose landmarks (x, y, z)  ->  3D body frame + arm chains
 *   garment photo             ->  3D shirt: a lofted torso tube + one tube per sleeve
 *   software rasteriser       ->  z-buffer, textured + lit, with invisible body parts
 *                                 (arms, hands, head, neck) that hide the cloth behind them
 *
 * Why it looks right where the 2D warp did not:
 *   - sleeves are real tubes laid along shoulder -> elbow -> wrist (no flat "wings"),
 *   - the torso has depth, so shading, turning and side/back views come for free,
 *   - an arm or the head in front of the shirt hides it (true depth test, not a 2D mask).
 *
 * Coordinates: x right, y UP, z toward the camera, in canvas pixels. The video is mirrored
 * like a selfie, so image x is flipped. Pure functions + typed arrays: runs in Node for tests.
 */
(function (root) {
  "use strict";

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const V = (x, y, z) => ({ x, y, z });
  const add = (a, b) => V(a.x + b.x, a.y + b.y, a.z + b.z);
  const sub = (a, b) => V(a.x - b.x, a.y - b.y, a.z - b.z);
  const mul = (a, k) => V(a.x * k, a.y * k, a.z * k);
  const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  const cross = (a, b) => V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
  const len = (a) => Math.hypot(a.x, a.y, a.z);
  const unit = (a) => { const l = len(a) || 1; return V(a.x / l, a.y / l, a.z / l); };
  const lerp = (a, b, t) => V(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
  const smooth01 = (a, b, x) => { const t = clamp((x - a) / (b - a || 1), 0, 1); return t * t * (3 - 2 * t); };
  const gauss = (x, s) => Math.exp(-(x * x) / (2 * s * s));
  const LONG = ["dress", "saree", "kurta", "gown", "coat"];
  const M_TORSO = 32, M_SLEEVE = 20;

  /* ---------- pose -> 3D points ---------- */
  // lm: MediaPipe landmarks (normalised x,y,z + visibility). prev: previous smoothed points or null.
  function toPoints(lm, W, H, prev, zScale) {
    const zs = zScale == null ? 0.8 : zScale;
    return lm.map((p, i) => {
      const n = { x: W - p.x * W, y: -p.y * H, z: -(p.z || 0) * W * zs, v: p.visibility == null ? 1 : p.visibility };
      if (!prev) return n;
      const q = prev[i];
      return { x: q.x * 0.45 + n.x * 0.55, y: q.y * 0.45 + n.y * 0.55, z: q.z * 0.75 + n.z * 0.25, v: n.v };
    });
  }

  /* ---------- body frame ---------- */
  function bodyFrame(P, cat) {
    const pt = (i) => V(P[i].x, P[i].y, P[i].z), vis = (i) => P[i].v;
    const swap = P[11].x > P[12].x;
    const A = swap ? [12, 14, 16, 20, 24, 26, 8] : [11, 13, 15, 19, 23, 25, 7];   // canvas-left side
    const B = swap ? [11, 13, 15, 19, 23, 25, 7] : [12, 14, 16, 20, 24, 26, 8];   // canvas-right side
    const S1 = pt(A[0]), S2 = pt(B[0]);
    const sw = Math.max(len(sub(S2, S1)), 20);
    let r = unit(sub(S2, S1));
    let up0 = unit(V(-r.y, r.x, 0));
    const midS = lerp(S1, S2, 0.5);
    const hipsOk = vis(A[4]) > 0.5 && vis(B[4]) > 0.5;
    let up = up0, midH, rH = r;
    if (hipsOk) {
      const H1 = pt(A[4]), H2 = pt(B[4]);
      midH = lerp(H1, H2, 0.5);
      const u = unit(sub(midS, midH));
      if (dot(u, up0) > 0.3) up = u;
      rH = unit(sub(H2, H1));
    } else midH = sub(midS, mul(up, sw * 1.3));
    let f = unit(cross(r, up)); up = unit(cross(f, r));
    let fH = unit(cross(rH, up)); if (dot(fH, f) < 0) fH = mul(fH, -1);
    const L = Math.max(len(sub(midS, midH)), sw * 0.8);
    const long = LONG.includes(cat);
    const kneesOk = vis(A[5]) > 0.5 && vis(B[5]) > 0.5;
    let bottom;
    if (long) bottom = kneesOk ? lerp(midH, lerp(pt(A[5]), pt(B[5]), 0.5), 0.95) : sub(midH, mul(up, L * 0.95));
    else bottom = sub(midH, mul(up, L * (cat === "jacket" || cat === "hoodie" ? 0.22 : 0.14)));
    const top = add(midS, mul(up, L * 0.10));

    const joint = (i, base, dir, k) => (vis(i) > 0.4 ? pt(i) : add(base, mul(dir, k)));
    const down = mul(up, -1);
    const E1 = joint(A[1], S1, down, sw * 0.75), E2 = joint(B[1], S2, down, sw * 0.75);
    const W1 = joint(A[2], E1, unit(sub(E1, S1)), sw * 0.7), W2 = joint(B[2], E2, unit(sub(E2, S2)), sw * 0.7);
    const hand = (i, Wr, E) => (vis(i) > 0.4 ? pt(i) : add(Wr, mul(unit(sub(Wr, E)), sw * 0.18)));
    const Hd1 = hand(A[3], W1, E1), Hd2 = hand(B[3], W2, E2);

    let head = null;
    if (vis(7) > 0.4 && vis(8) > 0.4) {
      const e = len(sub(pt(7), pt(8)));
      head = { c: add(lerp(pt(7), pt(8), 0.5), mul(down, e * 0.15)), r: e * 0.64 };
    }
    return { S1, S2, midS, midH, top, bottom, r, rH, up, f, fH, sw, E1, E2, W1, W2, Hd1, Hd2, head, L };
  }

  /* ---------- garment meshes ---------- */
  function newMesh(nV, tris) { return { pos: new Float32Array(nV * 3), ctr: new Float32Array(nV * 3), uv: new Float32Array(nV * 2), shade: new Float32Array(nV), nrm: new Float32Array(nV * 3), idx: tris, orient: 1 }; }
  function quadIndex(rows, cols) {                                   // (rows+1) x (cols+1) grid -> triangles
    const idx = new Uint32Array(rows * cols * 6); let n = 0, W1 = cols + 1;
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      const a = j * W1 + i, b = a + 1, c = a + W1 + 1, d = a + W1;
      idx[n++] = a; idx[n++] = b; idx[n++] = c; idx[n++] = a; idx[n++] = c; idx[n++] = d;
    }
    return idx;
  }
  const setV = (arr, i, p) => { arr[i * 3] = p.x; arr[i * 3 + 1] = p.y; arr[i * 3 + 2] = p.z; };

  function torsoMesh(an, F, sc, k, cat, cache) {
    const si = an.silo, K = si.K, M = M_TORSO, tw = (an.tR - an.tL) * an.w, mid = (si.ta + si.tb) / 2;
    const m = cache.torso || (cache.torso = newMesh((K + 1) * (M + 1), quadIndex(K, M)));
    const staticUV = !cache.torsoUV;
    for (let kk = 0; kk <= K; kk++) {
      const t = kk / K, C = lerp(F.top, F.bottom, t);
      const rk = unit(lerp(F.r, F.rH, t)), fk = unit(lerp(F.f, F.fH, t));
      const wd = Math.max(si.wd[kk], an.sleeves ? 0.88 * tw : 0.4 * tw);
      const a = (wd * sc * k) / 2, b = a * (0.30 + 0.12 * smooth01(0, 0.2, t)), off = (si.cx[kk] - mid) * sc * k;
      for (let mm = 0; mm <= M; mm++) {
        const th = -Math.PI + (2 * Math.PI * mm) / M, s = Math.sin(th), c = Math.cos(th), vi = kk * (M + 1) + mm;
        setV(m.pos, vi, add(add(C, mul(rk, a * s + off)), mul(fk, b * c)));
        setV(m.ctr, vi, C);
        if (staticUV) {
          m.uv[vi * 2] = (si.cx[kk] + 0.5 * wd * s) / an.w; m.uv[vi * 2 + 1] = t;
          const armpit = 1 - 0.20 * Math.pow(Math.abs(s), 3) * gauss(t - an.ts, 0.15);
          m.shade[vi] = (0.80 + 0.20 * smooth01(-0.2, 0.3, c)) * armpit;
        }
      }
    }
    cache.torsoUV = true;
    return m;
  }

  function sleeveMesh(sl, an, F, sc, k, cache) {
    const left = sl.side < 0, sw = F.sw, cols = sl.cols, M = M_SLEEVE;
    const S = left ? F.S1 : F.S2, E = left ? F.E1 : F.E2, Wr = left ? F.W1 : F.W2;
    const out = left ? mul(F.r, -1) : F.r;
    const root = add(add(S, mul(out, 0.08 * sw)), mul(F.up, 0.02 * sw));
    const l1 = Math.max(len(sub(E, root)), sw * 0.35), l2 = Math.max(len(sub(Wr, E)), sw * 0.3);
    const u1 = unit(sub(E, root)), u2 = unit(sub(Wr, E));
    const isLong = sl.arc / ((an.tR - an.tL) * an.w) > 0.85;
    const Ld = clamp(isLong ? (l1 + l2) * 0.97 : sl.arc * sc * k, sw * 0.25, (l1 + l2) * 0.98);
    const tangent = (d) => unit(lerp(u1, u2, smooth01(l1 * 0.88, l1 * 1.12, d)));
    const posAt = (d) => (d <= l1 ? add(root, mul(u1, d)) : add(E, mul(u2, d - l1)));
    const armR = 0.15 * sw, key = left ? "slL" : "slR";
    const m = cache[key] || (cache[key] = newMesh((cols + 1) * (M + 1), quadIndex(cols, M)));
    const staticUV = !cache[key + "UV"];
    const ref = add(out, mul(F.up, 0.5));
    let prevN1 = null;
    for (let i = 0; i <= cols; i++) {
      const d = (Ld * i) / cols, P0 = posAt(d), t = tangent(d);
      let N2 = sub(F.f, mul(t, dot(F.f, t))); N2 = len(N2) < 1e-3 ? F.up : unit(N2);
      let N1 = unit(cross(N2, t));
      if (dot(N1, prevN1 || ref) < 0) N1 = mul(N1, -1);
      prevN1 = N1;
      const R = clamp(sl.wN[i] * sc * k * 0.32, 1.1 * armR, 1.6 * armR);
      for (let mm = 0; mm <= M; mm++) {
        const phi = -Math.PI + (2 * Math.PI * mm) / M, cp = Math.cos(phi), sp = Math.sin(phi), vi = i * (M + 1) + mm;
        setV(m.pos, vi, add(P0, mul(add(mul(N1, cp), mul(N2, sp)), R)));
        setV(m.ctr, vi, P0);
        if (staticUV) {
          const vv = 0.5 - 0.5 * cp, y = sl.top[i] + vv * (sl.bot[i] - sl.top[i]);
          m.uv[vi * 2] = sl.xs[i] / an.w; m.uv[vi * 2 + 1] = y / an.h;
          m.shade[vi] = (0.80 + 0.20 * smooth01(-0.2, 0.3, sp)) * (1 - 0.20 * gauss(i / cols, 0.12));
        }
      }
    }
    cache[key + "UV"] = true;
    m.cuff = posAt(Ld);
    return m;
  }

  /* smooth normals, oriented outward from each vertex's section centre */
  function finishMesh(m) {
    const { pos, ctr, idx, nrm } = m;
    nrm.fill(0);
    let votes = 0;
    for (let t = 0; t < idx.length; t += 3) {
      const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
      const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2];
      const e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2];
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      const cx = (pos[a] + pos[b] + pos[c]) / 3 - (ctr[a] + ctr[b] + ctr[c]) / 3;
      const cy = (pos[a + 1] + pos[b + 1] + pos[c + 1]) / 3 - (ctr[a + 1] + ctr[b + 1] + ctr[c + 1]) / 3;
      const cz = (pos[a + 2] + pos[b + 2] + pos[c + 2]) / 3 - (ctr[a + 2] + ctr[b + 2] + ctr[c + 2]) / 3;
      votes += Math.sign(nx * cx + ny * cy + nz * cz);
      for (const v of [a, b, c]) { nrm[v] += nx; nrm[v + 1] += ny; nrm[v + 2] += nz; }
    }
    m.orient = votes >= 0 ? 1 : -1;
    for (let i = 0; i < nrm.length; i += 3) {
      const l = (Math.hypot(nrm[i], nrm[i + 1], nrm[i + 2]) || 1) * m.orient;
      nrm[i] /= l; nrm[i + 1] /= l; nrm[i + 2] /= l;
    }
  }

  /* cache: pass the same object every frame (keeps static UVs / buffers); {} to reset */
  function buildScene(an, P, cat, o, cache) {
    o = o || {}; cache = cache || {};
    const F = bodyFrame(P, cat), k = o.scale || 1;
    const sc = (1.24 * F.sw) / ((an.tR - an.tL) * an.w);
    // keep believable proportions: clamp garment height to 0.55-1.6x its natural height
    const natH = an.h * sc * k, curH = len(sub(F.top, F.bottom));
    if (curH > 1e-3) F.bottom = add(F.top, mul(sub(F.bottom, F.top), clamp(curH, natH * 0.55, natH * 1.6) / curH));
    const dy = o.dy || 0;
    if (dy) { const sh = V(0, -dy, 0); F.top = add(F.top, sh); F.bottom = add(F.bottom, sh); }

    const meshes = [];
    if (an.sleeves) for (const s of an.sl) meshes.push(sleeveMesh(s, an, F, sc, k, cache));
    meshes.push(torsoMesh(an, F, sc, k, cat, cache));
    for (const m of meshes) finishMesh(m);

    // invisible body parts: they only write depth, so cloth behind them is hidden
    const sw = F.sw, occ = [
      { a: F.S1, b: F.E1, r: 0.14 * sw }, { a: F.E1, b: F.W1, r: 0.12 * sw },
      { a: F.S2, b: F.E2, r: 0.14 * sw }, { a: F.E2, b: F.W2, r: 0.12 * sw },
      { a: lerp(F.W1, F.Hd1, 0.5), b: F.Hd1, r: 0.13 * sw }, { a: lerp(F.W2, F.Hd2, 0.5), b: F.Hd2, r: 0.13 * sw },
    ];
    if (F.head) {
      occ.push({ a: F.head.c, b: F.head.c, r: F.head.r });
      occ.push({ a: F.head.c, b: add(F.midS, mul(F.up, 0.05 * sw)), r: 0.15 * sw });          // neck
    }
    return { meshes, occ, F };
  }

  /* ---------- software rasteriser ---------- */
  const DEFAULT_LIGHT = { amb: 0.62, dif: 0.55, dir: unit(V(-0.35, 0.55, 0.75)) };

  function drawOccluder(zb, W, H, o) {
    const x0 = Math.max(0, Math.floor(Math.min(o.a.x, o.b.x) - o.r)), x1 = Math.min(W - 1, Math.ceil(Math.max(o.a.x, o.b.x) + o.r));
    const y0 = Math.max(0, Math.floor(-Math.max(o.a.y, o.b.y) - o.r)), y1 = Math.min(H - 1, Math.ceil(-Math.min(o.a.y, o.b.y) + o.r));
    const dx = o.b.x - o.a.x, dy = o.b.y - o.a.y, dz = o.b.z - o.a.z, dd = dx * dx + dy * dy, r2 = o.r * o.r;
    for (let py = y0; py <= y1; py++) for (let px = x0; px <= x1; px++) {
      const X = px + 0.5, Y = -(py + 0.5);
      const s = dd > 1e-6 ? clamp(((X - o.a.x) * dx + (Y - o.a.y) * dy) / dd, 0, 1) : 0;
      const ex = X - (o.a.x + s * dx), ey = Y - (o.a.y + s * dy), d2 = ex * ex + ey * ey;
      if (d2 >= r2) continue;
      const z = o.a.z + s * dz + Math.sqrt(r2 - d2), i = py * W + px;
      if (z > zb[i]) zb[i] = z;
    }
  }

  /* tex = {data: Uint8ClampedArray RGBA, w, h}; out = {rgba, zb} sized W*H. Returns nothing. */
  function rasterize(scene, tex, W, H, light, out) {
    const L = light || DEFAULT_LIGHT, { rgba, zb } = out;
    rgba.fill(0); zb.fill(-1e9);
    for (const o of scene.occ) drawOccluder(zb, W, H, o);
    const td = tex.data, tw = tex.w, th = tex.h;
    for (const m of scene.meshes) {
      const { pos, uv, shade, nrm, idx, orient } = m;
      for (let t = 0; t < idx.length; t += 3) {
        const i0 = idx[t], i1 = idx[t + 1], i2 = idx[t + 2];
        const ax = pos[i0 * 3], ay = -pos[i0 * 3 + 1], az = pos[i0 * 3 + 2];
        const bx = pos[i1 * 3], by = -pos[i1 * 3 + 1], bz = pos[i1 * 3 + 2];
        const cx = pos[i2 * 3], cy = -pos[i2 * 3 + 1], cz = pos[i2 * 3 + 2];
        // back-face culling (screen space; y flipped, so the sign flips too)
        const area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if (area * -orient <= 0 || Math.abs(area) < 1e-4) continue;
        const minx = Math.max(0, Math.floor(Math.min(ax, bx, cx))), maxx = Math.min(W - 1, Math.ceil(Math.max(ax, bx, cx)));
        const miny = Math.max(0, Math.floor(Math.min(ay, by, cy))), maxy = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy)));
        const inv = 1 / area;
        for (let py = miny; py <= maxy; py++) for (let px = minx; px <= maxx; px++) {
          const X = px + 0.5, Y = py + 0.5;
          const w0 = ((bx - X) * (cy - Y) - (cx - X) * (by - Y)) * inv;
          const w1 = ((cx - X) * (ay - Y) - (ax - X) * (cy - Y)) * inv;
          const w2 = 1 - w0 - w1;
          if (w0 < -0.002 || w1 < -0.002 || w2 < -0.002) continue;
          const z = w0 * az + w1 * bz + w2 * cz, pi = py * W + px;
          if (z < zb[pi]) continue;                                   // behind the body / other cloth
          const u = (w0 * uv[i0 * 2] + w1 * uv[i1 * 2] + w2 * uv[i2 * 2]) * tw - 0.5;
          const v = (w0 * uv[i0 * 2 + 1] + w1 * uv[i1 * 2 + 1] + w2 * uv[i2 * 2 + 1]) * th - 0.5;
          const xi = Math.floor(u), yi = Math.floor(v), fx = u - xi, fy = v - yi;
          let ar = 0, ag = 0, ab = 0, aa = 0;
          for (let q = 0; q < 4; q++) {
            const sx = clamp(xi + (q & 1), 0, tw - 1), sy = clamp(yi + (q >> 1), 0, th - 1);
            const wgt = ((q & 1) ? fx : 1 - fx) * ((q >> 1) ? fy : 1 - fy), o4 = (sy * tw + sx) * 4, al = td[o4 + 3] * wgt;
            ar += td[o4] * al; ag += td[o4 + 1] * al; ab += td[o4 + 2] * al; aa += al;
          }
          if (aa < 127.5 * 1) continue;                               // alpha test (cut-out edge)
          ar /= aa; ag /= aa; ab /= aa;
          let nx = w0 * nrm[i0 * 3] + w1 * nrm[i1 * 3] + w2 * nrm[i2 * 3];
          let ny = w0 * nrm[i0 * 3 + 1] + w1 * nrm[i1 * 3 + 1] + w2 * nrm[i2 * 3 + 1];
          let nz = w0 * nrm[i0 * 3 + 2] + w1 * nrm[i1 * 3 + 2] + w2 * nrm[i2 * 3 + 2];
          const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
          const diff = Math.max(0, nx * L.dir.x + ny * L.dir.y + nz * L.dir.z);
          const rim = 0.72 + 0.28 * Math.sqrt(Math.max(0, nz));         // edges turn away from the viewer -> darker
          const sh = (w0 * shade[i0] + w1 * shade[i1] + w2 * shade[i2]) * rim * (L.amb + L.dif * diff);
          const o = pi * 4;
          rgba[o] = ar * sh; rgba[o + 1] = ag * sh; rgba[o + 2] = ab * sh; rgba[o + 3] = 255;
          zb[pi] = z;
        }
      }
    }
  }

  const api = { toPoints, bodyFrame, buildScene, rasterize, DEFAULT_LIGHT, LONG };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.TryOn3D = api;
})(typeof window !== "undefined" ? window : globalThis);
