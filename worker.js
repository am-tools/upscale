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
