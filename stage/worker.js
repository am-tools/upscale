/* Tile worker: runs Real-ESRGAN on tiles so the page stays responsive and
   keeps working when the tab is in the background. */
var sess = null, iname = '', oname = '', src = null, sw = 0, sh = 0;

function clamp255(v){ return v < 0 ? 0 : (v > 255 ? 255 : v); }

async function runTile(m){
  var x0 = m.x0, y0 = m.y0, x1 = m.x1, y1 = m.y1, M = m.m, S = 4, scale = m.scale;
  var tx0 = Math.max(0, x0 - M), ty0 = Math.max(0, y0 - M);
  var tx1 = Math.min(sw, x1 + M), ty1 = Math.min(sh, y1 + M);
  var tw = tx1 - tx0, th = ty1 - ty0, plane = tw * th;
  var inp = new Float32Array(3 * plane);
  for (var yy = 0; yy < th; yy++) {
    var srow = ((ty0 + yy) * sw + tx0) * 4, prow = yy * tw;
    for (var xx = 0; xx < tw; xx++) {
      var si = srow + xx * 4, pi = prow + xx;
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
    try {
      importScripts(m.ortJs);
      ort.env.wasm.wasmPaths = m.ortBase;
      ort.env.wasm.numThreads = m.threads || 1;
      ort.env.logLevel = 'error';
      sess = await ort.InferenceSession.create(m.modelUrl, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      iname = sess.inputNames[0];
      oname = sess.outputNames[0];
      self.postMessage({ type: 'ready' });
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
    try {
      var t0 = performance.now();
      var r = await runTile(m);
      self.postMessage({ type: 'tile', id: m.id, buf: r.rgba.buffer, w: r.w, h: r.h, ms: performance.now() - t0 }, [r.rgba.buffer]);
    } catch (err) {
      self.postMessage({ type: 'tileerr', id: m.id, message: String((err && err.message) || err) });
    }
  }
};
