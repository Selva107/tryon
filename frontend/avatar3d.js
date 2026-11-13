/* 3D garment volume + tiny WebGL renderer (no dependencies, works offline, light enough for phones).
 *
 * Takes the 2D fitted pieces from fit.js (torso mesh + one mesh per sleeve) and "inflates" them:
 *   - torso  -> elliptical tube whose depth axis follows the body's 3D forward direction
 *   - sleeve -> round tube along shoulder -> elbow -> wrist
 * Each piece gets a front and a back surface, real depth (MediaPipe z) and smooth normals, so:
 *   * lighting gives real volume (round shoulders, shaded sides, creased elbows)
 *   * the arm in front of the chest is drawn in front, and a turned body turns the garment
 * Invisible "occluder" capsules (forearms, hands, head) write depth only, so your real hands
 * and head stay in front of the cloth.
 *
 * Geometry is pure (Node-testable). The WebGL part is only created in a browser.
 */
(function (root) {
  "use strict";

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const add3 = (a, b) => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
  const sub3 = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
  const mul3 = (a, k) => ({ x: a.x * k, y: a.y * k, z: a.z * k });
  const dot3 = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  const cross3 = (a, b) => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
  const len3 = (a) => Math.hypot(a.x, a.y, a.z);
  const unit3 = (a, fb) => { const l = len3(a); return l < 1e-9 ? (fb || { x: 0, y: 0, z: 1 }) : mul3(a, 1 / l); };

  /* ---------- generic grid -> two-sided mesh ---------- */
  function normalsFor(G, refs, cols, rows) {
    const W1 = cols + 1, out = new Float32Array(G.length);
    const P = (i, j) => { const k = (clamp(j, 0, rows) * W1 + clamp(i, 0, cols)) * 3; return { x: G[k], y: G[k + 1], z: G[k + 2] }; };
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
      const k = (j * W1 + i) * 3, ref = { x: refs[k], y: refs[k + 1], z: refs[k + 2] };
      let n = cross3(sub3(P(i + 1, j), P(i - 1, j)), sub3(P(i, j + 1), P(i, j - 1)));
      if (dot3(n, ref) < 0) n = mul3(n, -1);
      n = unit3(n, unit3(ref));
      out[k] = n.x; out[k + 1] = n.y; out[k + 2] = n.z;
    }
    return out;
  }

  /* front/back are Float32Array(n*3) grids; frefs/brefs: outward direction per vertex */
  function assemble(front, back, frefs, brefs, uv, cols, rows, occ) {
    const n = (cols + 1) * (rows + 1), W1 = cols + 1;
    const pos = new Float32Array(n * 2 * 3), nor = new Float32Array(n * 2 * 3), uvs = new Float32Array(n * 2 * 2), side = new Float32Array(n * 2);
    pos.set(front, 0); pos.set(back, n * 3);
    nor.set(normalsFor(front, frefs, cols, rows), 0); nor.set(normalsFor(back, brefs, cols, rows), n * 3);
    uvs.set(uv, 0); uvs.set(uv, n * 2);
    side.fill(1, n);
    const idx = [];
    for (let s = 0; s < 2; s++) for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      if (!occ[j * cols + i]) continue;
      const a = s * n + j * W1 + i, b = a + 1, c = a + W1 + 1, d = a + W1;
      idx.push(a, b, c, a, c, d);
    }
    return { pos, nor, uv: uvs, side, idx: new Uint16Array(idx) };
  }

  /* ---------- torso ---------- */
  function torsoVolume(p, body, an, opts) {
    const { cols, rows, dst, src, occ } = p, W1 = cols + 1, n = W1 * (rows + 1);
    const F = body.z3.F, z3 = body.z3;
    const Tm = { x: (body.TL.x + body.TR.x) / 2, y: (body.TL.y + body.TR.y) / 2 }, Bm = { x: (body.BL.x + body.BR.x) / 2, y: (body.BL.y + body.BR.y) / 2 };
    const dxs = body.S2.x - body.S1.x, gx = Math.abs(dxs) > 1 ? (z3.S2 - z3.S1) / dxs : 0;
    const dyb = Bm.y - Tm.y, zB = z3.Sm + (z3.Hm - z3.Sm) * 1.3, gy = Math.abs(dyb) > 1 ? (zB - z3.Sm) / dyb : 0;
    const zPlane = (x, y) => z3.Sm + gx * (x - Tm.x) + gy * (y - Tm.y);
    const front = new Float32Array(n * 3), back = new Float32Array(n * 3), fr = new Float32Array(n * 3), br = new Float32Array(n * 3), uv = new Float32Array(n * 2);
    const ratio = opts.depthRatio;
    for (let j = 0; j <= rows; j++) {
      const a = (j * W1) * 2, b = (j * W1 + cols) * 2, halfW = Math.hypot(dst[b] - dst[a], dst[b + 1] - dst[a + 1]) / 2;
      for (let i = 0; i <= cols; i++) {
        const q = j * W1 + i, px = dst[q * 2], py = dst[q * 2 + 1], s = i / cols;
        const bul = ratio * halfW * Math.sqrt(Math.max(0, 1 - (2 * s - 1) * (2 * s - 1))), z0 = zPlane(px, py);
        front.set([px + F.x * bul, py + F.y * bul, z0 + F.z * bul], q * 3); back.set([px - F.x * bul, py - F.y * bul, z0 - F.z * bul], q * 3);
        fr.set([F.x, F.y, F.z], q * 3); br.set([-F.x, -F.y, -F.z], q * 3);
        uv[q * 2] = src[q * 2] / an.w; uv[q * 2 + 1] = src[q * 2 + 1] / an.h;
      }
    }
    return assemble(front, back, fr, br, uv, cols, rows, occ);
  }

  /* ---------- sleeves ---------- */
  function sleeveVolume(p, body, an) {
    const { cols, rows, dst, src, occ } = p, W1 = cols + 1, n = W1 * (rows + 1), left = p.id === "slL";
    const S = left ? body.S1 : body.S2, E = left ? body.E1 : body.E2, Wr = left ? body.W1 : body.W2;
    const zS = left ? body.z3.S1 : body.z3.S2, zE = left ? body.z3.E1 : body.z3.E2, zW = left ? body.z3.W1 : body.z3.W2;
    const Fb = body.z3.F;
    const proj = (P, A, B) => { const ab = { x: B.x - A.x, y: B.y - A.y }, l2 = ab.x * ab.x + ab.y * ab.y || 1; const t = clamp(((P.x - A.x) * ab.x + (P.y - A.y) * ab.y) / l2, 0, 1); return { t, d: Math.hypot(P.x - A.x - ab.x * t, P.y - A.y - ab.y * t) }; };
    const zAlong = (P) => { const a = proj(P, S, E), b = proj(P, E, Wr); return a.d <= b.d ? zS + (zE - zS) * a.t : zE + (zW - zE) * b.t; };
    const Pc = [], zc = [];
    for (let i = 0; i <= cols; i++) { const A = { x: dst[i * 2], y: dst[i * 2 + 1] }, B = { x: dst[(rows * W1 + i) * 2], y: dst[(rows * W1 + i) * 2 + 1] }; const c = { x: (A.x + B.x) / 2, y: (A.y + B.y) / 2 }; Pc.push(c); zc.push(zAlong(c)); }
    const front = new Float32Array(n * 3), back = new Float32Array(n * 3), fr = new Float32Array(n * 3), br = new Float32Array(n * 3), uv = new Float32Array(n * 2);
    for (let i = 0; i <= cols; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(cols, i + 1);
      const A = { x: dst[i * 2], y: dst[i * 2 + 1] }, B = { x: dst[(rows * W1 + i) * 2], y: dst[(rows * W1 + i) * 2 + 1] };
      const a2 = { x: A.x - B.x, y: A.y - B.y }, halfw = Math.hypot(a2.x, a2.y) / 2;
      const T = unit3({ x: Pc[i1].x - Pc[i0].x, y: Pc[i1].y - Pc[i0].y, z: zc[i1] - zc[i0] }, { x: 0, y: 1, z: 0 });
      let N = unit3({ x: a2.x, y: a2.y, z: 0 }, { x: 1, y: 0, z: 0 });
      N = unit3(sub3(N, mul3(T, dot3(N, T))), N);
      const Fp = unit3(sub3(sub3(Fb, mul3(T, dot3(Fb, T))), mul3(N, dot3(Fb, N))), Fb);
      for (let j = 0; j <= rows; j++) {
        const q = j * W1 + i, v = j / rows, c = 1 - 2 * v, sn = Math.sqrt(Math.max(0, 1 - c * c)) * halfw;
        const bx = dst[q * 2], by = dst[q * 2 + 1], bz = zc[i] + N.z * halfw * c;
        front.set([bx + Fp.x * sn, by + Fp.y * sn, bz + Fp.z * sn], q * 3); back.set([bx - Fp.x * sn, by - Fp.y * sn, bz - Fp.z * sn], q * 3);
        fr.set([Fp.x, Fp.y, Fp.z], q * 3); br.set([-Fp.x, -Fp.y, -Fp.z], q * 3);
        uv[q * 2] = src[q * 2] / an.w; uv[q * 2 + 1] = src[q * 2 + 1] / an.h;
      }
    }
    return assemble(front, back, fr, br, uv, cols, rows, occ);
  }

  /* ---------- occluders: capsules / spheres that write depth only ---------- */
  function tube(A, B, rA, rB, seg) {
    seg = seg || 8;
    const T = unit3(sub3(B, A), { x: 0, y: 1, z: 0 }), helper = Math.abs(T.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
    const U = unit3(cross3(T, helper)), V = cross3(T, U);
    const rings = [[A, -rA, 0], [A, -rA * 0.7, rA * 0.71], [A, 0, rA], [B, 0, rB], [B, rB * 0.7, rB * 0.71], [B, rB, 0]];
    const pos = [], idx = [];
    for (const [C, off, r] of rings) for (let s = 0; s < seg; s++) {
      const a = (s / seg) * Math.PI * 2, c = Math.cos(a) * r, d = Math.sin(a) * r;
      pos.push(C.x + T.x * off + U.x * c + V.x * d, C.y + T.y * off + U.y * c + V.y * d, C.z + T.z * off + U.z * c + V.z * d);
    }
    for (let r = 0; r < rings.length - 1; r++) for (let s = 0; s < seg; s++) {
      const a = r * seg + s, b = r * seg + ((s + 1) % seg), c = (r + 1) * seg + s, d = (r + 1) * seg + ((s + 1) % seg);
      idx.push(a, b, d, a, d, c);
    }
    return { pos: new Float32Array(pos), idx: new Uint16Array(idx) };
  }

  function occluders(pieces, body, opts) {
    const out = [], rl = body.real, z3 = body.z3, sw = body.sw, rf = 0.105 * sw, rh = 0.10 * sw;
    const P3 = (p, z) => ({ x: p.x, y: p.y, z });
    for (const p of pieces) {
      if (!p.cuff) continue;
      const left = p.id === "slL", E = left ? rl.E1 : rl.E2, Wr = left ? rl.W1 : rl.W2, Hd = left ? rl.Hd1 : rl.Hd2;
      const zE = left ? z3.E1 : z3.E2, zW = left ? z3.W1 : z3.W2, zH = left ? z3.Hd1 : z3.Hd2;
      const cuff = P3(p.cuff.p, p.cuff.onForearm ? (zE + zW) / 2 : zE);
      const chain = p.cuff.onForearm ? [cuff, P3(Wr, zW), P3(Hd, zH)] : [cuff, P3(E, zE), P3(Wr, zW), P3(Hd, zH)];
      for (let i = 0; i < chain.length - 1; i++) out.push(tube(chain[i], chain[i + 1], i === chain.length - 2 ? rf * 0.8 : rf, i === chain.length - 2 ? rh : rf * 0.9));
    }
    if (rl.head) out.push(tube(P3(rl.head.c, z3.head), P3(rl.head.c, z3.head + 1), rl.head.r, rl.head.r, 10));
    return out;
  }

  /* pieces: from TryFit.buildPieces; body: TryFit.bodyModel (with z3); an: TryFit.analyzeGarment */
  function buildScene(pieces, body, an, opts) {
    opts = Object.assign({ depthRatio: 0.62 }, opts || {});
    const meshes = pieces.map((p) => (p.id === "torso" ? torsoVolume(p, body, an, opts) : sleeveVolume(p, body, an)));
    return { meshes, occluders: occluders(pieces, body, opts) };
  }

  /* ================= WebGL renderer (browser only) ================= */
  const VS = `attribute vec3 aPos; attribute vec3 aNor; attribute vec2 aUV; attribute float aSide;
uniform vec2 uRes; uniform float uZr;
varying vec3 vNor; varying vec2 vUV; varying float vSide;
void main(){ gl_Position = vec4(aPos.x/uRes.x*2.0-1.0, 1.0-aPos.y/uRes.y*2.0, -aPos.z/uZr, 1.0); vNor=aNor; vUV=aUV; vSide=aSide; }`;
  const FS = `precision mediump float; uniform sampler2D uTex; uniform float uGain; uniform float uBack; uniform vec3 uTint; uniform float uLift;
varying vec3 vNor; varying vec2 vUV; varying float vSide;
void main(){
  vec4 t = texture2D(uTex, vUV);
  if (t.a < 0.01) discard;
  vec3 n = normalize(vNor);
  vec3 L = normalize(vec3(-0.35, -0.55, 0.75));
  float diff = max(dot(n, L), 0.0);
  float hemi = 0.5 + 0.5 * (-n.y);
  float rim = pow(1.0 - max(n.z, 0.0), 2.0);
  float shade = 0.56 + 0.40 * diff + 0.10 * hemi - 0.18 * rim;
  shade *= mix(1.0, uBack, vSide);
  vec3 rgb = t.rgb * shade * uGain * uTint;                       // room light + colour cast
  float l = dot(rgb, vec3(0.299, 0.587, 0.114));
  rgb = mix(rgb, vec3(l), 0.08);                                  // webcams are slightly desaturated
  rgb = rgb * (1.0 - uLift) + uLift * 0.14 * t.a;                 // ...and have lifted blacks (low contrast)
  gl_FragColor = vec4(rgb, t.a);
}`;
  const FS_DEPTH = `precision mediump float; uniform sampler2D uTex; varying vec2 vUV; varying vec3 vNor; varying float vSide;
void main(){ if (texture2D(uTex, vUV).a < 0.5) discard; gl_FragColor = vec4(0.0); }`;
  const VS_OCC = VS, FS_OCC = `precision mediump float; void main(){ gl_FragColor = vec4(0.0); }`;

  function createRenderer(canvas) {
    let gl = null;
    try { gl = canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: true, depth: true }); } catch (_) { /* ignore */ }
    if (!gl) return null;
    const prog = (vs, fs) => {
      const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
      const p = gl.createProgram(); gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return p;
    };
    const pG = prog(VS, FS), pO = prog(VS_OCC, FS_OCC), pD = prog(VS, FS_DEPTH), buf = () => gl.createBuffer();
    const bPos = buf(), bNor = buf(), bUV = buf(), bSide = buf(), bIdx = buf(), tex = gl.createTexture();
    const attr = (p, name, b, size, data) => {
      const loc = gl.getAttribLocation(p, name); if (loc < 0) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    };
    const resetAttribs = () => { for (let i = 0; i < 8; i++) gl.disableVertexAttribArray(i); };
    const common = (p, W, H) => { gl.useProgram(p); gl.uniform2f(gl.getUniformLocation(p, "uRes"), W, H); gl.uniform1f(gl.getUniformLocation(p, "uZr"), W * 3); };
    const drawIdx = (idx) => { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bIdx); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.DYNAMIC_DRAW); gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_SHORT, 0); };

    return {
      gl,
      setTexture(source) {
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);              // premultiplied: no dark fringes when filtering
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      },
      /* logical size (W,H) = coordinate system of the scene; the canvas itself may be smaller (mobile) */
      render(scene, W, H, gain, opt) {
        opt = opt || {}; const tint = opt.tint || [1, 1, 1], lift = opt.lift == null ? 0.05 : opt.lift;
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
        // 0) invisible occluders (hands, forearms, head) write depth only
        gl.colorMask(false, false, false, false);
        common(pO, W, H);
        for (const o of scene.occluders) { resetAttribs(); attr(pO, "aPos", bPos, 3, o.pos); drawIdx(o.idx); }
        const meshes = (p) => { for (const m of scene.meshes) { resetAttribs(); attr(p, "aPos", bPos, 3, m.pos); attr(p, "aNor", bNor, 3, m.nor); attr(p, "aUV", bUV, 2, m.uv); attr(p, "aSide", bSide, 1, m.side); drawIdx(m.idx); } };
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
        // 1) depth of the cloth (hard edge), pushed back a hair so the colour pass always passes
        common(pD, W, H); gl.uniform1i(gl.getUniformLocation(pD, "uTex"), 0);
        gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1); meshes(pD); gl.disable(gl.POLYGON_OFFSET_FILL);
        // 2) colour with SOFT alpha edges; only the nearest surface survives LEQUAL, so nothing is drawn twice
        gl.colorMask(true, true, true, true); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthFunc(gl.LEQUAL); gl.depthMask(false);
        common(pG, W, H); gl.uniform1i(gl.getUniformLocation(pG, "uTex"), 0);
        gl.uniform1f(gl.getUniformLocation(pG, "uGain"), gain || 1); gl.uniform1f(gl.getUniformLocation(pG, "uBack"), 0.82);
        gl.uniform3f(gl.getUniformLocation(pG, "uTint"), tint[0], tint[1], tint[2]); gl.uniform1f(gl.getUniformLocation(pG, "uLift"), lift);
        meshes(pG);
        gl.depthMask(true); gl.depthFunc(gl.LESS);
      },
    };
  }

  const api = { buildScene, createRenderer, tube };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.Avatar3D = api;
})(typeof window !== "undefined" ? window : globalThis);
