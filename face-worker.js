/* Face enhancement worker (computer only): finds faces with RetinaFace (mobilenet0.25),
   lines each one up to GFPGAN's 512 x 512 face template, restores it with GFPGAN v1.4,
   and blends it back into the upscaled image with a soft edge.
   The faces are cut from the image the model was given (what GFPGAN was trained on),
   and pasted onto the upscaled result. */
var det = null, gfp = null, ep = 'wasm';
var src = null, sw = 0, sh = 0;
// where the eyes, nose and mouth corners sit in GFPGAN's 512 x 512 face
var TPL = [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]];

async function fetchBytes(urls){
  var parts = [], total = 0;
  for (var i = 0; i < urls.length; i++) {
    var r = await fetch(urls[i], { credentials: 'omit' });
    if (!r.ok) throw new Error('model download failed: ' + r.status);
    var b = new Uint8Array(await r.arrayBuffer());
    parts.push(b); total += b.length;
    self.postMessage({ type: 'progress', part: i + 1, of: urls.length });
  }
  if (parts.length === 1) return parts[0];
  var all = new Uint8Array(total), off = 0;
  for (var j = 0; j < parts.length; j++) { all.set(parts[j], off); off += parts[j].length; }
  return all;
}

// ---- detection ---------------------------------------------------------------
function detect(rgba, w, h, thr){
  var plane = w * h, inp = new Float32Array(3 * plane);
  for (var i = 0; i < plane; i++) {           // BGR minus the training mean, as RetinaFace expects
    inp[i] = rgba[i * 4 + 2] - 104;
    inp[plane + i] = rgba[i * 4 + 1] - 117;
    inp[2 * plane + i] = rgba[i * 4] - 123;
  }
  return det.run({ input: new ort.Tensor('float32', inp, [1, 3, h, w]) }).then(function(out){
    var loc = out.loc.data, conf = out.conf.data, lm = out.landms.data;
    var steps = [8, 16, 32], mins = [[16, 32], [64, 128], [256, 512]], cands = [], n = 0;
    for (var s = 0; s < 3; s++) {
      var st = steps[s], fh = Math.ceil(h / st), fw = Math.ceil(w / st);
      for (var y = 0; y < fh; y++) for (var x = 0; x < fw; x++) for (var k = 0; k < 2; k++) {
        var score = conf[n * 2 + 1];
        if (score > thr) {
          var pcx = (x + 0.5) * st / w, pcy = (y + 0.5) * st / h, pw = mins[s][k] / w, ph = mins[s][k] / h;
          var cx = pcx + loc[n * 4] * 0.1 * pw, cy = pcy + loc[n * 4 + 1] * 0.1 * ph;
          var bw = pw * Math.exp(loc[n * 4 + 2] * 0.2), bh = ph * Math.exp(loc[n * 4 + 3] * 0.2);
          var pts = [];
          for (var q = 0; q < 5; q++) pts.push([(pcx + lm[n * 10 + 2 * q] * 0.1 * pw) * w, (pcy + lm[n * 10 + 2 * q + 1] * 0.1 * ph) * h]);
          cands.push({ score: score, box: [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], lm: pts });
        }
        n++;
      }
    }
    if (n * 4 !== loc.length) throw new Error('detector output does not match its anchors');
    cands.sort(function(a, b){ return b.score - a.score; });
    var keep = [];
    cands.forEach(function(c){
      var a = c.box, aa = (a[2] - a[0]) * (a[3] - a[1]);
      var clash = keep.some(function(k2){
        var b = k2.box, iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
        if (iw <= 0 || ih <= 0) return false;
        var inter = iw * ih, ab = (b[2] - b[0]) * (b[3] - b[1]);
        return inter / (aa + ab - inter) > 0.4;
      });
      if (!clash) keep.push(c);
    });
    return keep;
  });
}

// least-squares similarity (rotation, uniform scale, shift) taking points p onto points q: [a, -b, tx; b, a, ty]
function similarity(p, q){
  var n = p.length, smx = 0, smy = 0, dmx = 0, dmy = 0, i;
  for (i = 0; i < n; i++) { smx += p[i][0]; smy += p[i][1]; dmx += q[i][0]; dmy += q[i][1]; }
  smx /= n; smy /= n; dmx /= n; dmy /= n;
  var A = 0, B = 0, N = 0;
  for (i = 0; i < n; i++) {
    var sx = p[i][0] - smx, sy = p[i][1] - smy, dx = q[i][0] - dmx, dy = q[i][1] - dmy;
    A += sx * dx + sy * dy; B += sx * dy - sy * dx; N += sx * sx + sy * sy;
  }
  var a = A / N, b = B / N;
  return [a, -b, dmx - (a * smx - b * smy), b, a, dmy - (b * smx + a * smy)];
}
function invert(M){
  var det2 = M[0] * M[4] - M[1] * M[3];
  var a = M[4] / det2, b = -M[1] / det2, d = -M[3] / det2, e = M[0] / det2;
  return [a, b, -(a * M[2] + b * M[5]), d, e, -(d * M[2] + e * M[5])];
}
// bilinear sample of an RGBA buffer; outside it gives the fallback colour
function sample(buf, w, h, x, y, out, bg){
  var x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  for (var c = 0; c < 3; c++) {
    var v = 0;
    for (var k = 0; k < 4; k++) {
      var xx = x0 + (k & 1), yy = y0 + (k >> 1);
      var wgt = ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy);
      if (!wgt) continue;
      v += wgt * ((xx >= 0 && xx < w && yy >= 0 && yy < h) ? buf[(yy * w + xx) * 4 + c] : bg[c]);
    }
    out[c] = v;
  }
}

async function restoreFace(lm){
  var M = similarity(lm, TPL), Mi = invert(M);    // M: source -> face space
  var plane = 512 * 512, inp = new Float32Array(3 * plane), px = [0, 0, 0], BG = [132, 133, 135];
  for (var v = 0; v < 512; v++) for (var u = 0; u < 512; u++) {
    sample(src, sw, sh, Mi[0] * u + Mi[1] * v + Mi[2], Mi[3] * u + Mi[4] * v + Mi[5], px, BG);
    var i = v * 512 + u;
    inp[i] = px[0] / 127.5 - 1; inp[plane + i] = px[1] / 127.5 - 1; inp[2 * plane + i] = px[2] / 127.5 - 1;
  }
  var out = (await gfp.run({ input: new ort.Tensor('float32', inp, [1, 3, 512, 512]) })).output.data;
  var face = new Uint8ClampedArray(plane * 4);
  for (var j = 0; j < plane; j++) {
    face[j * 4] = (out[j] * 0.5 + 0.5) * 255;
    face[j * 4 + 1] = (out[plane + j] * 0.5 + 0.5) * 255;
    face[j * 4 + 2] = (out[2 * plane + j] * 0.5 + 0.5) * 255;
    face[j * 4 + 3] = 255;
  }
  return { face: face, M: M };
}

// Where the face lands on the upscaled image (k times the source), and the blend there.
function faceMap(M, k){
  // output pixel (X, Y) sits at source pixel ((X + .5) / k - .5, (Y + .5) / k - .5)
  var o = 0.5 / k - 0.5;
  return [M[0] / k, M[1] / k, M[0] * o + M[1] * o + M[2], M[3] / k, M[4] / k, M[3] * o + M[4] * o + M[5]];
}
function faceBox(Mo, W, H){
  var Mi = invert(Mo), xs = [], ys = [];
  [[0, 0], [512, 0], [0, 512], [512, 512]].forEach(function(p){ xs.push(Mi[0] * p[0] + Mi[1] * p[1] + Mi[2]); ys.push(Mi[3] * p[0] + Mi[4] * p[1] + Mi[5]); });
  var x0 = Math.max(0, Math.floor(Math.min.apply(null, xs)) - 2), y0 = Math.max(0, Math.floor(Math.min.apply(null, ys)) - 2);
  var x1 = Math.min(W, Math.ceil(Math.max.apply(null, xs)) + 3), y1 = Math.min(H, Math.ceil(Math.max.apply(null, ys)) + 3);
  return [x0, y0, Math.max(0, x1 - x0), Math.max(0, y1 - y0)];
}
function paste(region, rx, ry, rw, rh, face, Mo){
  var px = [0, 0, 0], NONE = [0, 0, 0], E0 = 512 * 0.03, E1 = 512 * 0.06;
  for (var y = 0; y < rh; y++) for (var x = 0; x < rw; x++) {
    var X = rx + x, Y = ry + y;
    var fx = Mo[0] * X + Mo[1] * Y + Mo[2], fy = Mo[3] * X + Mo[4] * Y + Mo[5];
    var d = Math.min(fx, 511 - fx, fy, 511 - fy);
    var a = (d - E0) / E1; if (a <= 0) continue; if (a > 1) a = 1;
    sample(face, 512, 512, fx, fy, px, NONE);
    var i = (y * rw + x) * 4;
    region[i] = region[i] * (1 - a) + px[0] * a;
    region[i + 1] = region[i + 1] * (1 - a) + px[1] * a;
    region[i + 2] = region[i + 2] * (1 - a) + px[2] * a;
  }
}

async function session(bytes, gpu){
  if (gpu && self.navigator && self.navigator.gpu) {
    try { var s = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' }); return { s: s, ep: 'webgpu' }; }
    catch (e) {}
  }
  return { s: await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }), ep: 'wasm' };
}

self.onmessage = async function(e){
  var m = e.data;
  try {
    if (m.type === 'init') {
      importScripts(m.ortJs);
      ort.env.wasm.wasmPaths = m.ortBase;
      ort.env.wasm.numThreads = m.threads || 1;
      ort.env.logLevel = 'error';
      det = (await session(await fetchBytes([m.detUrl]), false)).s;
      var g = await session(await fetchBytes(m.gfpganUrls), m.gpu);
      gfp = g.s; ep = g.ep;
      self.postMessage({ type: 'ready', ep: ep });
    } else if (m.type === 'find') {
      // m.small is the image shrunk for detection (m.f = small / source); the crops come from the full source
      src = new Uint8ClampedArray(m.buf); sw = m.w; sh = m.h;
      var faces = await detect(new Uint8ClampedArray(m.small), m.smw, m.smh, m.thr || 0.9);
      faces.forEach(function(f){
        f.lm = f.lm.map(function(p){ return [p[0] / m.f, p[1] / m.f]; });
        f.box = f.box.map(function(v){ return v / m.f; });
      });
      // tiny faces (eyes under 10 px apart) are left as they are: GFPGAN would only invent them
      faces = faces.filter(function(f){ return Math.hypot(f.lm[1][0] - f.lm[0][0], f.lm[1][1] - f.lm[0][1]) >= 10; });
      self.postMessage({ type: 'found', faces: faces });
    } else if (m.type === 'restore') {
      var r = await restoreFace(m.lm);
      var Mo = faceMap(r.M, m.k);
      self.postMessage({ type: 'restored', face: r.face.buffer, Mo: Mo, box: faceBox(Mo, m.W, m.H) }, [r.face.buffer]);
    } else if (m.type === 'paste') {
      var region = new Uint8ClampedArray(m.region);
      paste(region, m.rx, m.ry, m.rw, m.rh, new Uint8ClampedArray(m.face), m.Mo);
      self.postMessage({ type: 'pasted', region: region.buffer }, [region.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.message) || err) });
  }
};
