/* Tile worker: runs Real-ESRGAN on tiles so the page stays responsive and
   keeps working when the tab is in the background.

   Every tile is run on a window of the SAME size (tile + margin on each side), shifted
   inward at the image edges. That gives the model enough context around each tile, so
   the tiles join without visible seams, and it keeps one input shape for the whole run,
   which the WebGPU backend needs to stay fast (a new shape means new shaders).

   The worker tries the graphics card (WebGPU) first when the page asks for it, checks
   that the card gives sane numbers on a test tile, and falls back to the CPU (WASM)
   if anything goes wrong, before or during the run. */
var sess = null, iname = '', oname = '', src = null, sw = 0, sh = 0;
var ep = 'wasm', cfg = null;

function clamp255(v){ return v < 0 ? 0 : (v > 255 ? 255 : v); }

async function loadModel(url){
  var r = await fetch(url, { mode: 'cors', credentials: 'omit' });
  if (!r.ok) throw new Error('model download failed: ' + r.status);
  return new Uint8Array(await r.arrayBuffer());
}

async function makeSession(bytes, which){
  var s = await ort.InferenceSession.create(bytes, { executionProviders: [which], graphOptimizationLevel: 'all' });
  iname = s.inputNames[0];
  oname = s.outputNames[0];
  return s;
}

// A P x P test pattern: the output, averaged, should come out close to the input's average.
async function gpuLooksRight(s, P){
  var plane = P * P, inp = new Float32Array(3 * plane), sum = 0;
  for (var y = 0; y < P; y++) for (var x = 0; x < P; x++) {
    var i = y * P + x;
    inp[i] = x / P; inp[plane + i] = y / P; inp[2 * plane + i] = ((x >> 3) + (y >> 3)) % 2 ? 0.8 : 0.2;
  }
  for (var k = 0; k < inp.length; k++) sum += inp[k];
  var feeds = {}; feeds[iname] = new ort.Tensor('float32', inp, [1, 3, P, P]);
  var out = await s.run(feeds);
  var o = (out[oname] || out[Object.keys(out)[0]]).data, osum = 0;
  if (o.length !== inp.length * 16) return false;
  for (var j = 0; j < o.length; j++) { var v = o[j]; if (!(v > -0.5 && v < 1.5)) return false; osum += v; }
  return Math.abs(osum / o.length - sum / inp.length) < 0.05;
}

async function useWasm(){
  if (sess && ep === 'wasm') return;
  try { if (sess && sess.release) await sess.release(); } catch (e) {}
  sess = null;
  sess = await makeSession(await loadModel(cfg.modelUrl), 'wasm');
  ep = 'wasm';
}

/* Clean-up for designs with text (dark letters on a light background), run on each tile
   after the model. The model turns JPEG noise around letters into faint grey hairlines,
   specks and light rings. Near letters only:
   - nothing may be brighter than the paper around it (removes the light rings),
   - faint grey pixels that don't touch a letter, and tiny isolated dark specks, become paper.
   Away from letters (soft shadows, photos) only the "no brighter than the paper" rule applies,
   which also keeps the background's original tone. */
function sepWin(a, W, H, r, isMax){
  var t = new Float32Array(a.length), o = new Float32Array(a.length), x, y, k, v, b;
  for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
    b = a[y * W + x];
    for (k = Math.max(0, x - r); k <= Math.min(W - 1, x + r); k++) { v = a[y * W + k]; if (isMax ? v > b : v < b) b = v; }
    t[y * W + x] = b;
  }
  for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
    b = t[y * W + x];
    for (k = Math.max(0, y - r); k <= Math.min(H - 1, y + r); k++) { v = t[k * W + x]; if (isMax ? v > b : v < b) b = v; }
    o[y * W + x] = b;
  }
  return o;
}
function median3(a, W, H){
  var o = new Float32Array(a.length), n = new Float32Array(9), x, y, dx, dy, c, i, j, t;
  for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
    c = 0;
    for (dy = -1; dy <= 1; dy++) for (dx = -1; dx <= 1; dx++) {
      var yy = Math.min(H - 1, Math.max(0, y + dy)), xx = Math.min(W - 1, Math.max(0, x + dx));
      n[c++] = a[yy * W + xx];
    }
    for (i = 1; i < 9; i++) { t = n[i]; j = i - 1; while (j >= 0 && n[j] > t) { n[j + 1] = n[j]; j--; } n[j + 1] = t; }
    o[y * W + x] = n[4];
  }
  return o;
}
function textClean(rgba, cw, ch, inp, P, offX, offY, scale){
  var plane = P * P, c, i, x, y;
  var paper = [], L = new Float32Array(plane);
  for (c = 0; c < 3; c++) {
    var ch255 = new Float32Array(plane);
    for (i = 0; i < plane; i++) ch255[i] = inp[c * plane + i] * 255;
    paper.push(sepWin(median3(ch255, P, P), P, P, 3, true));
  }
  for (i = 0; i < plane; i++) L[i] = 255 * (0.299 * inp[i] + 0.587 * inp[plane + i] + 0.114 * inp[2 * plane + i]);
  var ink = sepWin(L, P, P, 4, false);
  var n = cw * ch, d = new Float32Array(n), near = new Uint8Array(n), src = new Int32Array(n);
  for (y = 0; y < ch; y++) for (x = 0; x < cw; x++) {
    var k = y * cw + x, si = (offY + ((y / scale) | 0)) * P + offX + ((x / scale) | 0), o = k * 4;
    src[k] = si;
    var pr = paper[0][si], pg = paper[1][si], pb = paper[2][si];
    if (rgba[o] > pr) rgba[o] = pr;
    if (rgba[o + 1] > pg) rgba[o + 1] = pg;
    if (rgba[o + 2] > pb) rgba[o + 2] = pb;
    var lp = 0.299 * pr + 0.587 * pg + 0.114 * pb;
    near[k] = (lp - ink[si]) > 80 ? 1 : 0;
    d[k] = lp - (0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]);
  }
  for (y = 0; y < ch; y++) for (x = 0; x < cw; x++) {
    var k2 = y * cw + x;
    if (!near[k2]) continue;
    var dv = d[k2], w = 0;
    if (dv < 90) {
      var touching = false;
      for (var a = -1; a <= 1 && !touching; a++) for (var b = -1; b <= 1; b++) {
        var yy = y + a, xx = x + b;
        if (yy >= 0 && yy < ch && xx >= 0 && xx < cw && d[yy * cw + xx] > 150) { touching = true; break; }
      }
      if (!touching) w = 1;
    }
    if (!w && dv > 60) {
      var cnt = 0;
      for (var a2 = -2; a2 <= 2; a2++) for (var b2 = -2; b2 <= 2; b2++) {
        var y2 = y + a2, x2 = x + b2;
        if (y2 >= 0 && y2 < ch && x2 >= 0 && x2 < cw && d[y2 * cw + x2] > 60) cnt++;
      }
      if (cnt <= 4) w = 1;
    }
    if (!w && dv < 16) w = Math.min(1, (16 - dv) / 8);
    if (w > 0) {
      var o2 = k2 * 4, s2 = src[k2];
      for (c = 0; c < 3; c++) rgba[o2 + c] = rgba[o2 + c] * (1 - w) + paper[c][s2] * w;
    }
  }
}

async function runTile(m){
  var x0 = m.x0, y0 = m.y0, x1 = m.x1, y1 = m.y1, P = m.p, S = 4, scale = m.scale;
  // fixed-size window around the tile, moved inward at the image edges
  var wx = Math.min(P, sw), wy = Math.min(P, sh);
  var tx0 = Math.max(0, Math.min(x0 - m.m, sw - wx)), ty0 = Math.max(0, Math.min(y0 - m.m, sh - wy));
  // if the image is smaller than the window, repeat its edge pixels to fill it
  var tw = P, th = P, plane = tw * th;
  var inp = new Float32Array(3 * plane);
  for (var yy = 0; yy < th; yy++) {
    var srow = (ty0 + Math.min(yy, wy - 1)) * sw, prow = yy * tw;
    for (var xx = 0; xx < tw; xx++) {
      var si = (srow + tx0 + Math.min(xx, wx - 1)) * 4, pi = prow + xx;
      inp[pi] = src[si] / 255;
      inp[plane + pi] = src[si + 1] / 255;
      inp[2 * plane + pi] = src[si + 2] / 255;
    }
  }
  var feeds = {};
  feeds[iname] = new ort.Tensor('float32', inp, [1, 3, th, tw]);
  var out = await sess.run(feeds);
  var pick = out[oname]; if (!pick) { var keys = Object.keys(out); pick = out[keys[0]]; } var o = pick.data;
  var ow = tw * S, opl = ow * th * S;
  var ox0 = (x0 - tx0) * S, oy0 = (y0 - ty0) * S;
  var cw = (x1 - x0) * scale, ch = (y1 - y0) * scale;
  var rgba = new Uint8ClampedArray(cw * ch * 4);
  var ry, rx, di;
  if (scale === 4) {
    for (ry = 0; ry < ch; ry++) {
      var base = ry * cw * 4;
      for (rx = 0; rx < cw; rx++) {
        var oi = (oy0 + ry) * ow + (ox0 + rx);
        di = base + rx * 4;
        rgba[di] = clamp255(o[oi] * 255);
        rgba[di + 1] = clamp255(o[opl + oi] * 255);
        rgba[di + 2] = clamp255(o[2 * opl + oi] * 255);
        rgba[di + 3] = 255;
      }
    }
  } else {
    // 2x result: average each 2x2 block of the 4x output
    for (ry = 0; ry < ch; ry++) {
      var base2 = ry * cw * 4;
      var r0 = (oy0 + ry * 2) * ow + ox0;
      for (rx = 0; rx < cw; rx++) {
        var a0 = r0 + rx * 2, a1 = a0 + 1, b0 = a0 + ow, b1 = b0 + 1;
        di = base2 + rx * 4;
        rgba[di] = clamp255((o[a0] + o[a1] + o[b0] + o[b1]) * 63.75);
        rgba[di + 1] = clamp255((o[opl + a0] + o[opl + a1] + o[opl + b0] + o[opl + b1]) * 63.75);
        rgba[di + 2] = clamp255((o[2 * opl + a0] + o[2 * opl + a1] + o[2 * opl + b0] + o[2 * opl + b1]) * 63.75);
        rgba[di + 3] = 255;
      }
    }
  }
  if (m.text) textClean(rgba, cw, ch, inp, P, x0 - tx0, y0 - ty0, scale);
  return { rgba: rgba, w: cw, h: ch };
}

self.onmessage = async function(e){
  var m = e.data;
  if (m.type === 'init') {
    cfg = m;
    try {
      importScripts(m.ortJs);
      ort.env.wasm.wasmPaths = m.ortBase;
      ort.env.wasm.numThreads = m.threads || 1;
      ort.env.logLevel = 'error';
      var bytes = await loadModel(m.modelUrl);
      if (m.ep === 'webgpu' && self.navigator && self.navigator.gpu) {
        try {
          sess = await makeSession(bytes, 'webgpu');
          if (!(await gpuLooksRight(sess, m.p))) throw new Error('gpu check failed');
          ep = 'webgpu';
        } catch (gerr) {
          try { if (sess && sess.release) await sess.release(); } catch (e2) {}
          sess = null;
        }
      }
      if (!sess) { sess = await makeSession(bytes, 'wasm'); ep = 'wasm'; }
      bytes = null;
      self.postMessage({ type: 'ready', ep: ep });
    } catch (err) {
      self.postMessage({ type: 'fatal', message: String((err && err.message) || err) });
    }
    return;
  }
  if (m.type === 'src') {
    src = new Uint8ClampedArray(m.buf);
    sw = m.w; sh = m.h;
    self.postMessage({ type: 'srcok' });
    return;
  }
  if (m.type === 'tile') {
    var t0 = performance.now(), r;
    try {
      try { r = await runTile(m); }
      catch (terr) {
        // the graphics card gave up mid-run (lost device, out of GPU memory): finish on the CPU
        if (ep !== 'webgpu') throw terr;
        await useWasm();
        self.postMessage({ type: 'ep', ep: ep });
        r = await runTile(m);
      }
      self.postMessage({ type: 'tile', id: m.id, buf: r.rgba.buffer, w: r.w, h: r.h, ms: performance.now() - t0 }, [r.rgba.buffer]);
    } catch (err) {
      self.postMessage({ type: 'tileerr', id: m.id, message: String((err && err.message) || err) });
    }
  }
};
