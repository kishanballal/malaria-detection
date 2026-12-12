// Malaria whole-photo pipeline in JavaScript, for running ON THE PHONE (offline).
// Same steps as server/pipeline.py (which copies classify_photo.m / v2_classify_photo.m):
//   1. find dark stained spots   2. cut 96x96 patches + Reinhard colour normalisation
//   3. EfficientNet-b0 (ONNX) scores every patch   4. count sure parasites -> diagnosis
// Works in the browser (window.MalariaPipeline) and in Node (module.exports) for testing.
(function (root) {
  "use strict";

  // ---------------------------------------------------------------- helpers
  const GRAY = [0.298936021293775, 0.587043074451121, 0.114020904255103];
  const WP = [0.9504, 1.0, 1.0888];                       // MATLAB whitepoint('d65')
  const M = [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]];
  const Minv = inv3(M);
  // half-widths of each row of OpenCV's 31x31 ellipse (same erosion as the Python server)
  const ELLIPSE_HW = [0, 5, 7, 9, 10, 11, 12, 13, 13, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 13, 13, 12, 11, 10, 9, 7, 5, 0];

  function inv3(m) {
    const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
            [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
            [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
  }
  const round = (x) => Math.floor(x + 0.5);
  const clip8 = (x) => (x < 0 ? 0 : x > 255 ? 255 : x);
  const LIN = new Float64Array(256);
  for (let i = 0; i < 256; i++) { const c = i / 255; LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
  const E = Math.pow(6 / 29, 3), K = 3 * Math.pow(6 / 29, 2);
  const fLab = (t) => (t > E ? Math.cbrt(t) : t / K + 4 / 29);

  function rgb2lab(r, g, b, out, o) {           // r,g,b uint8 -> out[o..o+2] = L,a,b
    const R = LIN[r], G = LIN[g], B = LIN[b];
    const X = fLab((M[0][0] * R + M[0][1] * G + M[0][2] * B) / WP[0]);
    const Y = fLab((M[1][0] * R + M[1][1] * G + M[1][2] * B) / WP[1]);
    const Z = fLab((M[2][0] * R + M[2][1] * G + M[2][2] * B) / WP[2]);
    out[o] = 116 * Y - 16; out[o + 1] = 500 * (X - Y); out[o + 2] = 200 * (Y - Z);
  }
  function lab2rgb(L, A, Bv, out, o) {          // -> uint8 r,g,b
    const fy = (L + 16) / 116, fx = fy + A / 500, fz = fy - Bv / 200, d = 6 / 29;
    const inv = (f) => (f > d ? f * f * f : 3 * d * d * (f - 4 / 29));
    const X = inv(fx) * WP[0], Y = inv(fy) * WP[1], Z = inv(fz) * WP[2];
    for (let k = 0; k < 3; k++) {
      let l = Minv[k][0] * X + Minv[k][1] * Y + Minv[k][2] * Z;
      if (l < 0) l = 0;
      const c = l <= 0.0031308 ? 12.92 * l : 1.055 * Math.pow(l, 1 / 2.4) - 0.055;
      out[o + k] = clip8(round(c * 255));
    }
  }

  // ------------------------------------------------ 1. resize to half (PIL bicubic, antialiased)
  function bicubicWeights(src, dst) {
    const scale = src / dst, support = 2 * Math.max(scale, 1), fs = Math.max(scale, 1);
    const cub = (x) => { x = Math.abs(x); const a = -0.5;
      return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0; };
    const res = [];
    for (let i = 0; i < dst; i++) {
      const c = (i + 0.5) * scale;
      const x0 = Math.max(0, Math.floor(c - support + 0.5)), x1 = Math.min(src, Math.floor(c + support + 0.5));
      const w = []; let s = 0;
      for (let x = x0; x < x1; x++) { const v = cub((x - c + 0.5) / fs); w.push(v); s += v; }
      res.push({ x0, w: w.map((v) => v / s) });
    }
    return res;
  }
  function halfGray(img) {                       // RGB -> gray image at half size (uint8 values)
    const { data, width: W, height: H } = img;
    const w2 = Math.ceil(W / 2), h2 = Math.ceil(H / 2);
    const wx = bicubicWeights(W, w2), wy = bicubicWeights(H, h2);
    const tmp = new Uint8Array(w2 * H * 3);       // horizontal pass, rounded to uint8 like PIL
    for (let y = 0; y < H; y++) {
      const row = y * W * 3;
      for (let i = 0; i < w2; i++) {
        const { x0, w } = wx[i]; let r = 0, g = 0, b = 0;
        for (let k = 0; k < w.length; k++) { const p = row + (x0 + k) * 3; r += w[k] * data[p]; g += w[k] * data[p + 1]; b += w[k] * data[p + 2]; }
        const o = (y * w2 + i) * 3; tmp[o] = clip8(round(r)); tmp[o + 1] = clip8(round(g)); tmp[o + 2] = clip8(round(b));
      }
    }
    const g = new Float32Array(w2 * h2);
    for (let j = 0; j < h2; j++) {
      const { x0, w } = wy[j];
      for (let i = 0; i < w2; i++) {
        let r = 0, gg = 0, b = 0;
        for (let k = 0; k < w.length; k++) { const p = ((x0 + k) * w2 + i) * 3; r += w[k] * tmp[p]; gg += w[k] * tmp[p + 1]; b += w[k] * tmp[p + 2]; }
        r = clip8(round(r)); gg = clip8(round(gg)); b = clip8(round(b));
        g[j * w2 + i] = round(GRAY[0] * r + GRAY[1] * gg + GRAY[2] * b);
      }
    }
    return { g, w: w2, h: h2 };
  }

  // ------------------------------------------------ 1. detector
  function findCandidates(img, det) {
    const { g, w, h } = halfGray(img);
    const n = w * h;
    // field of view: g > 25, holes filled, eroded with a 31x31 ellipse
    const fill = new Uint8Array(n);               // 1 = background reachable from the border
    const stack = [];
    const push = (i) => { if (!fill[i] && !(g[i] > 25)) { fill[i] = 1; stack.push(i); } };
    for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); }
    for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
    while (stack.length) {
      const i = stack.pop(), x = i % w;
      if (x > 0) push(i - 1); if (x < w - 1) push(i + 1); if (i >= w) push(i - w); if (i < n - w) push(i + w);
    }
    // horizontal distance to the nearest 0 of the filled mask (0 = outside)
    const hd = new Int32Array(n), BIG = 1 << 20;
    for (let y = 0; y < h; y++) {
      let last = -BIG;
      for (let x = 0; x < w; x++) { const i = y * w + x; if (fill[i]) last = x; hd[i] = x - last; }
      last = BIG;
      for (let x = w - 1; x >= 0; x--) { const i = y * w + x; if (fill[i]) last = x; hd[i] = Math.min(hd[i], last - x); }
    }
    const fov = new Uint8Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let ok = 1;
      for (let dy = -15; dy <= 15 && ok; dy++) {
        const yy = y + dy; if (yy < 0 || yy >= h) continue;     // outside the image counts as inside the FOV
        if (hd[yy * w + x] <= ELLIPSE_HW[dy + 15]) ok = 0;
      }
      fov[y * w + x] = ok;
    }
    // local background: Gaussian blur, sigma 25, 101 taps, edge replicate
    const R = 50, ker = new Float32Array(2 * R + 1); let ks = 0;
    for (let k = -R; k <= R; k++) { ker[k + R] = Math.exp(-(k * k) / (2 * 25 * 25)); ks += ker[k + R]; }
    for (let k = 0; k <= 2 * R; k++) ker[k] /= ks;
    const t = new Float32Array(n), bg = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let k = -R; k <= R; k++) { let xx = x + k; xx = xx < 0 ? 0 : xx >= w ? w - 1 : xx; s += ker[k + R] * g[row + xx]; }
        t[row + x] = s;
      }
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0;
      for (let k = -R; k <= R; k++) { let yy = y + k; yy = yy < 0 ? 0 : yy >= h ? h - 1 : yy; s += ker[k + R] * t[yy * w + x]; }
      bg[y * w + x] = s;
    }
    // dark blobs, 8-connected components
    const lab = new Int32Array(n), parent = [0];
    const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    let next = 1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!(fov[i] && bg[i] - g[i] > det.contrast)) continue;
      const nb = [];
      if (x > 0 && lab[i - 1]) nb.push(lab[i - 1]);
      if (y > 0) { if (lab[i - w]) nb.push(lab[i - w]); if (x > 0 && lab[i - w - 1]) nb.push(lab[i - w - 1]); if (x < w - 1 && lab[i - w + 1]) nb.push(lab[i - w + 1]); }
      if (!nb.length) { lab[i] = next; parent.push(next); next++; }
      else { let m = find(nb[0]); for (const q of nb) { const r = find(q); if (r < m) { parent[m] = r; m = r; } else if (r > m) parent[r] = m; } lab[i] = m; }
    }
    const comp = new Map();                        // root -> stats, in raster order of first pixel
    for (let i = 0; i < n; i++) {
      if (!lab[i]) continue;
      const r = find(lab[i]); let c = comp.get(r);
      if (!c) { c = { a: 0, sx: 0, sy: 0, si: 0 }; comp.set(r, c); }
      c.a++; c.sx += i % w; c.sy += Math.floor(i / w); c.si += g[i];
    }
    const list = [];
    for (const c of comp.values()) {
      if (c.a < det.minArea || c.a > det.maxArea) continue;
      list.push({ x: 2 * (c.sx / c.a + 1), y: 2 * (c.sy / c.a + 1), m: c.si / c.a });   // MATLAB 1-based, full resolution
    }
    list.sort((p, q) => p.m - q.m);                // darkest first (stable sort)
    return list.slice(0, det.maxCand);
  }

  // ------------------------------------------------ 2. patches + colour normalisation
  function photoStats(img) {
    const { data, width: W, height: H } = img;
    const lab = [0, 0, 0], sum = [0, 0, 0], sq = [0, 0, 0]; let cnt = 0;
    const pass = (useFov) => {
      sum.fill(0); sq.fill(0); cnt = 0;
      for (let y = 0; y < H; y += 4) for (let x = 0; x < W; x += 4) {
        const p = (y * W + x) * 3;
        if (useFov && !((data[p] + data[p + 1] + data[p + 2]) / 3 > 25)) continue;
        rgb2lab(data[p], data[p + 1], data[p + 2], lab, 0);
        for (let k = 0; k < 3; k++) { sum[k] += lab[k]; sq[k] += lab[k] * lab[k]; }
        cnt++;
      }
    };
    pass(true);
    if (cnt < 100) pass(false);
    const mu = sum.map((s) => s / cnt);
    const sd = sq.map((s, k) => Math.sqrt(Math.max(0, (s - cnt * mu[k] * mu[k]) / (cnt - 1))));
    return { mu, sd };
  }

  function cutPatch(img, cx, cy, ps, norm, ref, st) {   // -> Uint8Array ps*ps*3
    const { data, width: W, height: H } = img, h = ps / 2;
    const x0 = Math.min(Math.max(round(cx), 1), W) - 1 + 1 - h;   // first column (0-based, may be < 0)
    const y0 = Math.min(Math.max(round(cy), 1), H) - 1 + 1 - h;
    const raw = new Uint8Array(ps * ps * 3);
    for (let j = 0; j < ps; j++) for (let i = 0; i < ps; i++) {
      const x = x0 + i, y = y0 + j;
      if (x < 0 || y < 0 || x >= W || y >= H) continue;          // black padding
      const p = (y * W + x) * 3, o = (j * ps + i) * 3;
      raw[o] = data[p]; raw[o + 1] = data[p + 1]; raw[o + 2] = data[p + 2];
    }
    const np = ps * ps, lab = new Float64Array(np * 3);
    for (let k = 0; k < np; k++) rgb2lab(raw[3 * k], raw[3 * k + 1], raw[3 * k + 2], lab, 3 * k);
    let mu, sd;
    if (norm === "photo") { mu = st.mu; sd = st.sd; }
    else {
      mu = [0, 0, 0]; sd = [0, 0, 0];
      for (let k = 0; k < np; k++) for (let c = 0; c < 3; c++) mu[c] += lab[3 * k + c];
      for (let c = 0; c < 3; c++) mu[c] /= np;
      for (let k = 0; k < np; k++) for (let c = 0; c < 3; c++) sd[c] += (lab[3 * k + c] - mu[c]) ** 2;
      for (let c = 0; c < 3; c++) sd[c] = Math.sqrt(sd[c] / (np - 1));
    }
    const out = new Uint8Array(np * 3), eps = 2.220446049250313e-16;
    for (let k = 0; k < np; k++) {
      const v = [0, 1, 2].map((c) => (lab[3 * k + c] - mu[c]) / (sd[c] + eps) * ref.sd[c] + ref.mu[c]);
      lab2rgb(v[0], v[1], v[2], out, 3 * k);
    }
    return out;
  }

  // bilinear 96 -> 224 like MATLAB augmentedImageDatastore, rounded to uint8; written as NCHW floats
  function resizeInto(patch, ps, oh, ow, dst, off) {
    const ax = (src, d) => { const r = [];
      for (let i = 0; i < d; i++) { const u = Math.min(Math.max((i + 0.5) * src / d - 0.5, 0), src - 1);
        const i0 = Math.floor(u); r.push([i0, Math.min(i0 + 1, src - 1), u - i0]); } return r; };
    const ry = ax(ps, oh), rx = ax(ps, ow), plane = oh * ow;
    for (let j = 0; j < oh; j++) {
      const [y0, y1, wy] = ry[j];
      for (let i = 0; i < ow; i++) {
        const [x0, x1, wx] = rx[i];
        for (let c = 0; c < 3; c++) {
          const a = patch[(y0 * ps + x0) * 3 + c], b = patch[(y0 * ps + x1) * 3 + c];
          const d = patch[(y1 * ps + x0) * 3 + c], e = patch[(y1 * ps + x1) * 3 + c];
          const top = a * (1 - wy) + d * wy, bot = b * (1 - wy) + e * wy;   // rows first, as in Python
          dst[off + c * plane + j * ow + i] = round(top * (1 - wx) + bot * wx);
        }
      }
    }
  }

  // ------------------------------------------------ 3 + 4. classify a whole photo
  // runModel(Float32Array NCHW, n) -> Promise<Float32Array n x classes probabilities>
  async function classify(img, info, runModel, onProgress, batch = 16) {
    const t0 = Date.now();
    const det = info.det, ps = info.patch, [oh, ow] = info.inputSize, nc = info.classes.length;
    onProgress && onProgress(0, "Finding stained spots");
    const cand = findCandidates(img, det);
    const st = info.norm === "photo" ? photoStats(img) : null;
    const scores = new Float64Array(cand.length * nc);
    for (let s = 0; s < cand.length; s += batch) {
      const n = Math.min(batch, cand.length - s), x = new Float32Array(n * 3 * oh * ow);
      for (let k = 0; k < n; k++) {
        const p = cutPatch(img, cand[s + k].x, cand[s + k].y, ps, info.norm, info.ref, st);
        resizeInto(p, ps, oh, ow, x, k * 3 * oh * ow);
      }
      const y = await runModel(x, n);
      for (let k = 0; k < n * nc; k++) scores[s * nc + k] = y[k];
      onProgress && onProgress((s + n) / cand.length, `Checking spot ${s + n} of ${cand.length}`);
    }
    const iF = info.classes.indexOf("falciparum"), iV = info.classes.indexOf("vivax");
    let nF = 0, nV = 0, sF = 0, sV = 0;
    const marks = [];
    for (let j = 0; j < cand.length; j++) {
      let best = 0;
      for (let c = 1; c < nc; c++) if (scores[j * nc + c] > scores[j * nc + best]) best = c;
      const mx = scores[j * nc + best];
      if (mx < info.minScore) continue;
      if (best === iF) { nF++; sF += mx; marks.push({ x: cand[j].x, y: cand[j].y, k: "F" }); }
      else if (best === iV) { nV++; sV += mx; marks.push({ x: cand[j].x, y: cand[j].y, k: "V" }); }
    }
    const diagnosis = nF + nV < info.T ? "UNINFECTED" : sV > sF ? "P. VIVAX" : "P. FALCIPARUM";
    return { diagnosis, candidates: cand.length, falciparum_spots: nF, vivax_spots: nV, marks,
             seconds: (Date.now() - t0) / 1000, width: img.width, height: img.height };
  }

  // JPEG: set the EXIF orientation tag to 1 so the browser does NOT rotate the photo
  // (training ignored EXIF, the dataset ReadMe forbids rotation).
  function stripJpegOrientation(buf) {
    const b = new Uint8Array(buf.slice(0));
    if (b[0] !== 0xff || b[1] !== 0xd8) return b;
    let p = 2;
    while (p + 4 < b.length && b[p] === 0xff) {
      const marker = b[p + 1], len = (b[p + 2] << 8) | b[p + 3];
      if (marker === 0xe1 && b[p + 4] === 0x45 && b[p + 5] === 0x78 && b[p + 6] === 0x69 && b[p + 7] === 0x66) {
        const t = p + 10, le = b[t] === 0x49;
        const u16 = (o) => (le ? b[o] | (b[o + 1] << 8) : (b[o] << 8) | b[o + 1]);
        const u32 = (o) => (le ? (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16)) + b[o + 3] * 16777216 : b[o] * 16777216 + ((b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]));
        const ifd = t + u32(t + 4), cnt = u16(ifd);
        for (let i = 0; i < cnt; i++) {
          const e = ifd + 2 + 12 * i;
          if (u16(e) === 0x0112) { if (le) { b[e + 8] = 1; b[e + 9] = 0; } else { b[e + 8] = 0; b[e + 9] = 1; } }
        }
        return b;
      }
      if (marker === 0xda) break;
      p += 2 + len;
    }
    return b;
  }

  const api = { classify, findCandidates, photoStats, cutPatch, resizeInto, stripJpegOrientation };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.MalariaPipeline = api;
})(typeof self !== "undefined" ? self : this);
