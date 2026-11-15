/* Single-piece outfit fitting: every garment is ONE continuous mesh (no separate sleeve pieces).
 *   top / long : whole photo (sleeves included) warped onto the torso; the parts left/right of the torso
 *                edges are swung toward the arm direction, so sleeves stay attached to the body of the shirt.
 *   bottom     : waist -> hem mapped along the two leg skeletons (hip, knee, ankle); skirts ignore leg spread.
 * Pure geometry (no DOM) except prepare(), so it can be unit-tested in Node. */
(function (root) {
  "use strict";
  const F = (typeof require !== "undefined" && typeof module !== "undefined" && module.exports) ? require("./fit.js") : root.TryFit;
  const { unit, lerp, sub, add, mul, dot, clamp, smooth01, gauss } = F;
  const len = (a) => Math.hypot(a.x, a.y);

  const LONGS = ["dress", "saree", "kurta", "gown", "coat", "jumpsuit"];
  const BOTTOMS = ["pants", "jeans", "trousers", "shorts", "skirt", "leggings", "palazzo"];
  const kindOf = (cat) => { cat = (cat || "").toLowerCase(); return cat === "skirt" ? "skirt" : BOTTOMS.includes(cat) ? "bottom" : LONGS.includes(cat) ? "long" : "top"; };
  const slotOf = (cat) => { const k = kindOf(cat); return k === "bottom" || k === "skirt" ? "bottom" : "top"; };
  const bodyCat = (cat) => { const k = kindOf(cat); return k === "bottom" || k === "skirt" ? "shirt" : (F.LONG.includes((cat || "").toLowerCase()) ? cat : (k === "long" ? "dress" : cat)); };

  const cellOcc = (alpha, w, h, src, C, R) => {
    const at = (x, y) => alpha[clamp(Math.round(y), 0, h - 1) * w + clamp(Math.round(x), 0, w - 1)];
    const occ = new Uint8Array(C * R), W1 = C + 1;
    for (let j = 0; j < R; j++) for (let i = 0; i < C; i++) {
      const k = (a, b) => (b * W1 + a) * 2, P = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(([a, b]) => [src[k(a, b)], src[k(a, b) + 1]]);
      const cx = (P[0][0] + P[2][0]) / 2, cy = (P[0][1] + P[2][1]) / 2;
      occ[j * C + i] = (at(cx, cy) > 10 || P.some(([x, y]) => at(x, y) > 10)) ? 1 : 0;
    }
    return occ;
  };
  const rotToward = (o, a, k) => {
    let ang = Math.atan2(o.x * a.y - o.y * a.x, dot(o, a)); ang = clamp(ang, -1.75, 1.75) * k;
    const c = Math.cos(ang), s = Math.sin(ang); return { x: o.x * c - o.y * s, y: o.x * s + o.y * c };
  };


  /* ---------- real-size dress/top fitting: the garment has its OWN dimensions (size chart cm), the body has its own
   * (profile cm); the drawn width = garment width in the same px/cm as the body, so a big size hangs loose and a
   * small one hugs (stretch fabric) instead of being resized to the person. ---------- */
  const EASE = { slim: 0.03, regular: 0.08, relaxed: 0.16, oversized: 0.28 };
  const flatCm = (circ, dr) => (2 * circ) / (Math.PI * (1 + (dr || 0.7)));      // front-view width of an ellipse of that circumference
  function fitReport(fit, prof) {
    if (!fit || !fit.chart || !prof || !prof.chest_cm) return null;
    const ch = fit.chart, ease = 1 + (EASE[fit.fitType] != null ? EASE[fit.fitType] : 0.08), kap = clamp(fit.elasticity || 0, 0, 0.5);
    const gC = (ch.chest || 0) * ease, gW = (ch.waist || (ch.chest || 0) * 0.85) * ease, gH = (ch.hip || ((ch.chest || 0) * 0.98)) * ease;
    const one = (g, b) => { if (!g || !b) return null; const r = g / b; return { ratio: r, state: r < 1 - 0.02 - kap * 0.5 ? "tight" : r < 1.0 ? "snug" : r > 1.22 ? "loose" : r > 1.08 ? "relaxed" : "fitted" }; };
    return { chest: one(gC, prof.chest_cm), waist: one(gW, prof.waist_cm || prof.chest_cm * 0.82), hip: one(gH, prof.hip_cm || prof.chest_cm * 1.0), g: { gC, gW, gH } };
  }
  const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a || 1), 0, 1); return t * t * (3 - 2 * t); };
  function realFit(g, body, prof, an) {
    const rep = fitReport(g.fit, prof), ch = g.fit.chart;
    if (!rep || !prof.shoulder_cm || !body.sw) return null;
    const pxcm = body.sw / prof.shoulder_cm, dr = prof.depth_ratio || 0.7, tl = body.torsoLen;
    const show = (r) => (r >= 1 ? r : 1 + (r - 1) * 0.12);                          // too small -> stretches to the body (never narrower)
    const bodyHalf = (c) => (pxcm * flatCm(c, dr)) / 2;
    const bW = prof.waist_cm || prof.chest_cm * 0.82, bH = prof.hip_cm || prof.chest_cm;
    const hs = (body.sw / 2) * clamp(ch.shoulder && prof.shoulder_cm ? ch.shoulder / prof.shoulder_cm : 1, 0.95, 1.3);
    const hc = bodyHalf(prof.chest_cm) * show(rep.chest.ratio), hw = bodyHalf(bW) * show(rep.waist.ratio), hh = bodyHalf(bH) * show(rep.hip.ratio);
    const flare = clamp(an.bw / (an.tR - an.tL || 1), 0.8, 1.9);
    const lenPx = ch.length ? ch.length * pxcm : tl * 1.6;
    const hem = flare > 1.1 ? Math.max(hh, hc * flare) : hh * 0.99;
    const knots = [[0, hs], [tl * 0.28, hc], [tl * 0.7, hw], [tl, hh], [Math.max(lenPx, tl + 1), hem]];
    const half = (y) => { for (let i = 1; i < knots.length; i++) if (y <= knots[i][0]) { const a = knots[i - 1], b = knots[i]; return a[1] + (b[1] - a[1]) * smoothstep(a[0], b[0], y); } return knots[knots.length - 1][1]; };
    const loose = clamp(((rep.chest.ratio + rep.waist.ratio + rep.hip.ratio) / 3) - 1, 0, 0.5), tight = clamp(1 - Math.min(rep.chest.ratio, rep.waist.ratio, rep.hip.ratio), 0, 0.4);
    return { half, lenPx, loose, tight, tl, rep };
  }


  /* sleeves follow the real arm (shoulder -> elbow -> wrist) from pose, with the sleeve's own thickness kept */
  const ARM_BEND = false;      // experimental: sleeves along the arm polyline looked like wings on real photos, so it is OFF
  function armPath(S, E, Wr) {
    const l1 = len(sub(E, S)) || 1, u1 = unit(sub(E, S)), W2 = Wr || add(E, mul(u1, l1)), u2 = unit(sub(W2, E));
    return (d) => (d <= l1 ? add(S, mul(u1, d)) : add(E, mul(u2, d - l1)));
  }
  function colExtent(an, xpx) {
    const x = clamp(Math.round(xpx), 0, an.w - 1); let top = -1, bot = -1;
    for (let y = 0; y < an.h; y++) if (an.alpha[y * an.w + x] > 127) { if (top < 0) top = y; bot = y; }
    return top < 0 ? null : (top + bot) / 2;
  }

  /* ---------- tops, dresses, kurtas, jackets: torso + attached sleeves in one mesh ---------- */
  const TCOLS = 20, TROWS = 24;
  function topPiece(g, body, state, prof) {
    const an = g.an, { w, h } = an, q = F.torsoQuad(an, body), W1 = TCOLS + 1;
    const rf = g.fit && prof ? realFit(g, body, prof, an) : null;
    if (rf) {                                              // own-size silhouette: width from the size chart, not from the person's outline
      const ax0 = unit(sub(body.TR, body.TL)), dv = unit(sub(lerp(body.H1, body.H2, 0.5), lerp(body.S1, body.S2, 0.5))), c0 = lerp(body.S1, body.S2, 0.5);
      const c0u = add(c0, mul(dv, -rf.tl * 0.08)), total = rf.lenPx + rf.tl * 0.08, tw0 = an.tR - an.tL;
      q.Tq = (s, t) => { const y = t * total, c = add(c0u, mul(dv, y)); return add(c, mul(ax0, ((s - (an.tL + an.tR) / 2) / tw0) * 2 * rf.half(y))); };
      q.topW = rf.half(0) * 2; q.sc = (rf.half(0) * 2) / (tw0 * w);
      q.BL = q.Tq(an.tL, 1); q.BR = q.Tq(an.tR, 1);
    }
    const tL = an.tL, tR = an.tR, tw = tR - tL, mid = (tL + tR) / 2;
    let nL = tL > 0.02 ? clamp(Math.round(tL * TCOLS * 1.4), 2, 6) : 0, nR = 1 - tR > 0.02 ? clamp(Math.round((1 - tR) * TCOLS * 1.4), 2, 6) : 0;
    const nT = TCOLS - nL - nR, sArr = [];
    for (let i = 0; i < nL; i++) sArr.push((tL * i) / nL);
    for (let i = 0; i <= nT; i++) sArr.push(tL + (tw * i) / nT);
    for (let i = 1; i <= nR; i++) sArr.push(tR + ((1 - tR) * i) / nR);
    const aL = unit(sub(body.E1, body.S1)), aR = unit(sub(body.E2, body.S2));
    const dirL = rotToward(mul(body.across, -1), aL, 0.55), dirR = rotToward(body.across, aR, 0.55);
    const rl = body.real || {}, armL = armPath(body.S1, body.E1, rl.W1), armR = armPath(body.S2, body.E2, rl.W2);
    const lenL = len(sub(body.E1, body.S1)) || 1, lenR = len(sub(body.E2, body.S2)) || 1;
    const cEdgeL = colExtent(an, tL * w), cEdgeR = colExtent(an, tR * w);
    const normal = (a, left) => (left ? { x: a.y, y: -a.x } : { x: -a.y, y: a.x });
    const src = new Float32Array(W1 * (TROWS + 1) * 2), tgt = new Float32Array(src.length), side = new Float32Array(W1 * (TROWS + 1));
    const ax = unit(sub(q.TR, q.TL));
    for (let j = 0; j <= TROWS; j++) for (let i = 0; i <= TCOLS; i++) {
      const k = (j * W1 + i) * 2, s = sArr[i], t = j / TROWS;
      src[k] = s * w; src[k + 1] = t * h;
      let p;
      if (s < tL) {
        const d = (tL - s) * w * q.sc; p = add(q.Tq(tL, t), mul(dirL, d));
        const cm = colExtent(an, s * w);
        if (ARM_BEND && cm != null && cEdgeL != null) {                  // follow the arm: centre-line on shoulder->elbow->wrist, thickness from the sleeve's rows
          const ang = unit(sub(armL(d + 1), armL(d))), n = normal(ang, true), cross = (t * h - cm) * q.sc;
          const pb = add(add(q.Tq(tL, cEdgeL / h), sub(armL(d), body.S1)), mul(n, cross)), wgt = smooth01(0, lenL * 0.45, d);
          p = lerp(p, pb, wgt);
        }
      } else if (s > tR) {
        const d = (s - tR) * w * q.sc; p = add(q.Tq(tR, t), mul(dirR, d));
        const cm = colExtent(an, s * w);
        if (ARM_BEND && cm != null && cEdgeR != null) {
          const ang = unit(sub(armR(d + 1), armR(d))), n = normal(ang, false), cross = (t * h - cm) * q.sc;
          const pb = add(add(q.Tq(tR, cEdgeR / h), sub(armR(d), body.S2)), mul(n, cross)), wgt = smooth01(0, lenR * 0.45, d);
          p = lerp(p, pb, wgt);
        }
      }
      if (!(s < tL) && !(s > tR)) p = add(q.Tq(s, t), mul(ax, ((s - mid) / tw) * 2 * q.topW * (0.03 + (rf ? rf.loose * 0.18 : 0)) * Math.sin(Math.PI * t)));   // loose-fit billow
      tgt[k] = p.x; tgt[k + 1] = p.y;
      side[j * W1 + i] = s < tL ? (tL - s) / (tL || 1) : s > tR ? (s - tR) / ((1 - tR) || 1) : 0;
    }
    const id = "top", dst = F.lagged(state, id, tgt, TCOLS, TROWS, (i, j) => 1 - 0.5 * (j / TROWS));
    const comp = F.compression(TCOLS, TROWS, dst, tgt), shade = new Float32Array(W1 * (TROWS + 1));
    for (let j = 0; j <= TROWS; j++) for (let i = 0; i <= TCOLS; i++) {
      const k = j * W1 + i, s = sArr[i], t = j / TROWS, u = clamp((s - tL) / tw, 0, 1);
      const edge = Math.pow(Math.abs(2 * u - 1), 3), ao = 1 - 0.2 * edge * (0.5 + 0.5 * gauss(t - (an.ts || 0.3), 0.18));
      const sleeve = side[k] > 0 ? 1 - 0.10 * side[k] : 1;
      const fold = Math.max(comp[k], 0) * 1.6 * (0.6 + 0.4 * Math.sin(i * 1.9 + j * 1.3 + 0.5));
      const rfx = rf ? (1 - rf.loose * 0.55 * Math.abs(Math.sin(i * 1.7 + t * 2.5)) * Math.sin(Math.PI * Math.min(1, t * 1.15))) * (1 - rf.tight * 0.9 * gauss(t - 0.62, 0.16) * Math.abs(Math.sin(i * 0.9 + 0.7))) : 1;
      shade[k] = clamp(ao * sleeve * rfx * (1 - 0.10 * smooth01(0.8, 1, t)) * (1 - fold), 0.5, 1);
    }
    return { id, cols: TCOLS, rows: TROWS, src, dst, occ: cellOcc(an.alpha, w, h, src, TCOLS, TROWS), shade, tex: g.tex, kx: g.tex.width / w, ky: g.tex.height / h };
  }

  /* ---------- legs skeleton ---------- */
  function legModel(pts, body) {
    const down = body.down, torso = Math.max(body.torsoLen, body.sw * 0.8), thigh = torso * 0.82, shin = torso * 0.80;
    let a = [23, 25, 27], b = [24, 26, 28]; if (pts[23].x > pts[24].x) { const t = a; a = b; b = t; }
    let est = false;
    const leg = (idx, Hp) => {
      const kv = pts[idx[1]] && pts[idx[1]].v > 0.5, av = pts[idx[2]] && pts[idx[2]].v > 0.5;
      const K = kv ? body.T(pts[idx[1]]) : add(Hp, mul(down, thigh));
      const A = av ? body.T(pts[idx[2]]) : add(K, kv ? mul(sub(K, Hp), shin / (len(sub(K, Hp)) || 1)) : mul(down, shin));
      if (!kv || !av) est = true;
      const Wp = sub(Hp, mul(down, torso * 0.15)), Ae = add(A, mul(unit(sub(A, K)), shin * 0.05));
      const poly = [Wp, Hp, K, Ae], cum = [0];
      for (let i = 1; i < 4; i++) cum.push(cum[i - 1] + len(sub(poly[i], poly[i - 1])));
      return { poly, cum, total: cum[3] };
    };
    const L = leg(a, body.H1), R = leg(b, body.H2);
    const at = (lg, f) => { const d = clamp(f, 0, 1) * lg.total; let i = 1; while (i < 3 && lg.cum[i] < d) i++; const t = (d - lg.cum[i - 1]) / ((lg.cum[i] - lg.cum[i - 1]) || 1); return lerp(lg.poly[i - 1], lg.poly[i], clamp(t, 0, 1)); };
    return { L, R, at, est: est || !body.hipsOk };
  }

  const BCOLS = 16, BROWS = 22;
  function bottomPiece(g, body, pts, state, cat) {
    const { w, h } = g, kind = kindOf(cat), leg = legModel(pts, body), W1 = BCOLS + 1;
    const hipDist = len(sub(body.H2, body.H1)), hipW = Math.max(0.95 * body.sw, 1.45 * hipDist);
    const g0 = hipW / Math.max(g.waistW, 1), xc = g.xc;
    const Ltot = (leg.L.total + leg.R.total) / 2;
    let frac = 1;
    if (kind === "skirt") frac = clamp((h * g0) / Ltot, 0.35, 0.95);
    else if (/short/.test(cat)) frac = clamp((h * g0) / Ltot, 0.38, 0.62);
    const src = new Float32Array(W1 * (BROWS + 1) * 2), tgt = new Float32Array(src.length);
    const d0 = len(sub(leg.at(leg.R, 0), leg.at(leg.L, 0)));
    for (let j = 0; j <= BROWS; j++) {
      const t = j / BROWS, CL = leg.at(leg.L, t * frac), CR = leg.at(leg.R, t * frac), c = lerp(CL, CR, 0.5), d = len(sub(CR, CL));
      const ar = d > 4 ? unit(sub(CR, CL)) : body.across;
      for (let i = 0; i <= BCOLS; i++) {
        const x = (w * i) / BCOLS, k = (j * W1 + i) * 2, sgn = clamp((x - xc) / (0.1 * w), -1, 1);
        const off = (x - xc) * g0 + (kind === "skirt" ? 0 : sgn * (d - d0) * 0.5);
        const p = add(c, mul(ar, off));
        src[k] = x; src[k + 1] = t * h; tgt[k] = p.x; tgt[k + 1] = p.y;
      }
    }
    const id = "bottom", dst = F.lagged(state, id, tgt, BCOLS, BROWS, (i, j) => 1 - 0.5 * (j / BROWS));
    const comp = F.compression(BCOLS, BROWS, dst, tgt), shade = new Float32Array(W1 * (BROWS + 1));
    for (let j = 0; j <= BROWS; j++) for (let i = 0; i <= BCOLS; i++) {
      const k = j * W1 + i, u = i / BCOLS, t = j / BROWS, edge = Math.pow(Math.abs(2 * u - 1), 3);
      const fold = Math.max(comp[k], 0) * 1.6 * (0.6 + 0.4 * Math.sin(i * 2.1 + j * 1.2));
      shade[k] = clamp((1 - 0.14 * edge) * (1 - 0.08 * gauss(u - 0.5, 0.05) * smooth01(0.1, 0.5, t)) * (1 - 0.08 * smooth01(0.85, 1, t)) * (1 - fold), 0.55, 1);
    }
    return { piece: { id, cols: BCOLS, rows: BROWS, src, dst, occ: cellOcc(g.alpha, w, h, src, BCOLS, BROWS), shade, tex: g.tex, kx: g.tex.width / w, ky: g.tex.height / h }, est: leg.est };
  }

  /* ---------- analysis of a garment canvas for a given category (DOM) ---------- */
  function prepare(tex, cat, model) {
    const k = Math.min(1, 300 / tex.width), cw = Math.max(1, Math.round(tex.width * k)), ch = Math.max(1, Math.round(tex.height * k));
    const small = document.createElement("canvas"); small.width = cw; small.height = ch;
    const sx = small.getContext("2d", { willReadFrequently: true }); sx.drawImage(tex, 0, 0, cw, ch);
    const px = sx.getImageData(0, 0, cw, ch).data, alpha = new Uint8Array(cw * ch);
    for (let i = 0; i < alpha.length; i++) alpha[i] = px[i * 4 + 3];
    const td = tex.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, tex.width, tex.height);
    return fromAlpha(tex, alpha, cw, ch, cat, model, { data: td.data, w: tex.width, h: tex.height });
  }
  function fromAlpha(tex, alpha, cw, ch, cat, model, texData) {
    const kind = kindOf(cat), g = { tex, texData, cat, kind, slot: slotOf(cat), prepped: !!model, w: cw, h: ch, alpha };
    if (kind === "bottom" || kind === "skirt") {
      let a = 1e9, b = -1, wa = 1e9, wb = -1;
      const rowsTop = Math.max(2, Math.round(ch * 0.06));
      for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) if (alpha[y * cw + x] > 128) {
        if (x < a) a = x; if (x > b) b = x;
        if (y < rowsTop) { if (x < wa) wa = x; if (x > wb) wb = x; }
      }
      g.xc = b > a ? (a + b) / 2 : cw / 2; g.waistW = wb > wa ? wb - wa + 1 : cw;
      g.an = null;
    } else g.an = F.analyzeGarment(alpha, cw, ch, model ? { model } : undefined);
    return g;
  }

  /* slots = {top, bottom}; returns {pieces, legsEstimated}. state = same object every frame. */
  function build(slots, pts, body, state, prof) {
    const pieces = []; let est = false;
    if (slots.bottom) { const r = bottomPiece(slots.bottom, body, pts, state, slots.bottom.cat); pieces.push(r.piece); est = r.est; }
    if (slots.top) pieces.push(topPiece(slots.top, body, state, prof));
    return { pieces, legsEstimated: est };
  }

  const api = { fitReport, kindOf, slotOf, bodyCat, prepare, fromAlpha, build, topPiece, bottomPiece, legModel, LONGS, BOTTOMS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.Outfit = api;
})(typeof window !== "undefined" ? window : globalThis);
