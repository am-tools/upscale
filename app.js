(function(){
  'use strict';
  var $ = function(id){ return document.getElementById(id); };
  var drop=$('drop'), picker=$('picker'), fileInfo=$('fileInfo'), thumb=$('thumb'), fname=$('fname'), fdims=$('fdims');
  var goBtn=$('go'), bar=$('bar'), fill=$('fill'), lbl=$('lbl'), note=$('note'), result=$('result');
  var afterC=$('afterCanvas'), beforeC=$('beforeCanvas'), tabs=$('tabs'), dlJpg=$('dlJpg'), dlPng=$('dlPng'), again=$('again');
  var seg=$('seg'), cmp=$('cmp'), cmpBefore=$('cmpBefore'), cmpAfter=$('cmpAfter'), sharpenChk=$('sharpen');
  var engSeg=$('eng'), engNote=$('engNote'), cancelBtn=$('cancel'), gpuChk=$('gpu'), faceChk=$('faceMode'), faceOpt=$('faceOpt');

  var isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform==='MacIntel' && navigator.maxTouchPoints>1);
  var MAXOUT = isIOS ? 12e6 : 32e6;
  // لو الجهاز برضه خلصت ذاكرته، بننزل بمقاس النتيجة على السلم ده (نسبة من
  // بكسل النتيجة الأصلي) قبل ما نقول إن مفيش أمل.
  var LADDER = [1, 0.7, 0.5, 0.35];

  // ---- how much this device can hold -------------------------------------
  // Phones get a low-memory profile: one worker, smaller tiles, and a hard
  // ceiling on how many output pixels we will ever try to build.
  var qs = new URLSearchParams(location.search);
  var IS_TOUCH = (navigator.maxTouchPoints || 0) > 0 || ('ontouchstart' in window) ||
                 (window.matchMedia && matchMedia('(pointer: coarse)').matches);
  var CORES = parseInt(qs.get('cores') || '', 10) || navigator.hardwareConcurrency || 2;
  var MEMGB = parseFloat(qs.get('mem') || '') || navigator.deviceMemory || (IS_TOUCH ? 3 : 4);
  var LOW = qs.get('lowmem') === '1' || IS_TOUCH || MEMGB <= 4 || CORES <= 2;
  // حاجتين بيستهلكوا الذاكرة: شغل الموديل نفسه (بيكسل الدخل) وكانفس النتيجة.
  // الحدّين لازم يتحكموا مع بعض، وإلا النتيجة ٢× على صورة كبيرة تفوّت على الموديل
  // دخل أكبر من اللي الجهاز استحملّه.
  // Output canvas: iPhone Safari allows up to about 16.7 MP per canvas; we stay under it.
  function outCeiling(){
    if (qs.get('cap')) return parseInt(qs.get('cap'), 10);
    if (isIOS) return 12e6;
    if (LOW) return 10e6;
    if (MEMGB <= 6) return 10e6;
    return 24e6;
  }
  // Model input: tiling keeps memory flat, so this only guards against runs that would
  // take far too long. The graphics card (WebGPU) is many times faster than the CPU.
  function inCeiling(){
    if (qs.get('incap')) return parseInt(qs.get('incap'), 10);
    if (USE_GPU) return LOW ? 3.0e6 : 8.0e6;
    if (isIOS || LOW) return 0.6e6;
    return 6.0e6;
  }
  function planFor(w, h, scale){
    var step = (LADDER[st.stepIdx || 0] || 1);
    var k = (st.kFactor || 1);
    var inPx = w * h * k * k;
    var outPx = inPx * scale * scale;
    var f = 1;
    if (outPx > outCeiling() * step) f = Math.min(f, Math.sqrt((outCeiling() * step) / outPx));
    if (inPx > inCeiling() * step) f = Math.min(f, Math.sqrt((inCeiling() * step) / inPx));
    var sw = Math.max(1, Math.floor(w * k * f)), sh = Math.max(1, Math.floor(h * k * f));
    return { sw: sw, sh: sh, outW: sw * scale, outH: sh * scale, scaled: f < 0.999 || k !== 1 };
  }
  // الموديل دايمًا بيشوف الصورة بمقاسها الكامل (من غير ما نصغّرها الأول)، وده اللي
  // بيفرق في الجودة: النسخة القديمة كانت بتصغّر الصورة للنص على الموبايل قبل التكبير.
  // «أعلى جودة»: ٤× على الكمبيوتر، وعلى الموبايل ٤× لو النتيجة تتشال، وإلا ٢×
  // (بنشغّل موديل ٤× ونرجّع كل ٢×٢ بكسل لبكسل واحد). الوضع السريع دايمًا ٢×.
  function netScaleFor(engine, w, h){
    if (!ENGINES[engine].full) return 2;
    if (!LOW) return 4;
    var step = (LADDER[st.stepIdx || 0] || 1);
    // what the model will actually get after the input guard, then: does 4x of that fit?
    var inPx = Math.min(w * h, inCeiling() * step);
    return (inPx * 16 <= outCeiling() * step) ? 4 : 2;
  }
  function planForEngine(engine, w, h){
    var net = netScaleFor(engine, w, h);
    var p = planFor(w, h, net);
    p.net = net; p.modelScale = 4; p.pre = 1;
    return p;
  }
  // A real GPU only: a software rasteriser that answers as "webgpu" is slower than the CPU path.
  var HAS_GPU = false;
  // what the workers actually use: true only once a worker got the graphics card working
  var USE_GPU = false;
  var gpuReady = null;
  async function detectGPU(){
    if (!navigator.gpu) return;
    try {
      var a = await navigator.gpu.requestAdapter();
      if (!a || a.isFallbackAdapter) return;
      var inf = a.info || {};
      var txt = ((inf.architecture || '') + ' ' + (inf.vendor || '') + ' ' + (inf.description || '')).toLowerCase();
      if (!txt.trim()) return;                                  // cannot tell what it is: do not trust it
      if (/swiftshader|llvmpipe|software|basic render|google/.test(txt)) return;
      if (!/intel|nvidia|amd|radeon|apple|arm|mali|adreno|qualcomm|powervr|imagination|xclipse|samsung/.test(txt)) return;
      HAS_GPU = true;
      if (qs.get('gpu') !== '0') USE_GPU = true;
    } catch (e) { HAS_GPU = false; }
  }

  var ENGINES = {
    best: { id:'best', full:true, label:'Real-ESRGAN x4plus', mb:'67 ميجا',
      urls:[
        'https://huggingface.co/thisismert/real-esrgan-onnx/resolve/main/onnx/RealESRGAN_x4plus.onnx',
        'https://huggingface.co/vikasghodke/real-esrgan-onnx/resolve/main/onnx/RealESRGAN_x4plus.onnx'
      ],
      gpu:{tile:192, m:32}, gpuLow:{tile:128, m:24}, wasm:{tile:128, m:24}, wasmLow:{tile:96, m:24}, maxWorkers:2 },
    fast: { id:'fast', label:'realesr-general-x4v3', mb:'4.8 ميجا',
      urls:[
        'https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx',
        'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx'
      ],
      gpu:{tile:192, m:24}, gpuLow:{tile:128, m:24}, wasm:{tile:192, m:16}, wasmLow:{tile:128, m:16}, maxWorkers:4 }
  };

  // «تصميمات وكلام»: نفس موديل x4plus بنفس الإعدادات، وبعده تنضيف حوالين الحروف.
  // وضع لوحده، فالصور العادية بتفضل زي ما هي بالظبط.
  ENGINES.text = Object.assign({}, ENGINES.best, { id:'text', text:true, label:'Real-ESRGAN x4plus + تنضيف الكلام' });

  var st = {file:null, src:null, w:0, h:0, scale:2, engine:'best', busy:false, cancel:false,
            outW:0, outH:0, urlJpg:null, urlPng:null, ep:'', kFactor:1, retried:false, stepIdx:0, retrying:false};

  function show(kind, msg){ note.className='note show '+kind; note.innerHTML=msg; }
  function hideNote(){ note.className='note'; note.textContent=''; }
  function fmtBytes(n){ return n>1048576 ? (n/1048576).toFixed(1)+' ميجا' : Math.round(n/1024)+' كيلو'; }
  function fmtT(ms){
    var s = Math.max(1, Math.round(ms/1000));
    if (s < 60) return s + ' ثانية';
    var m = Math.floor(s/60), r = s%60;
    return m + ' دقيقة' + (r ? ' و' + r + ' ثانية' : '');
  }
  function clamp255(v){ return v < 0 ? 0 : (v > 255 ? 255 : v); }

  var ORT_JS = ['https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.js',
                'https://unpkg.com/onnxruntime-web@1.31.1/dist/ort.all.min.js'];
  var ORT_BASE = ['https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
                  'https://unpkg.com/onnxruntime-web@1.31.1/dist/'];

  function loadScript(urls){
    return new Promise(function(res, rej){
      var i = 0;
      function next(){
        if (i >= urls.length) { rej(new Error('library load failed')); return; }
        var s = document.createElement('script');
        s.src = urls[i++];
        s.onload = function(){ res(); };
        s.onerror = function(){ next(); };
        document.head.appendChild(s);
      }
      next();
    });
  }

  // --- worker pool ---------------------------------------------------------
  var WK = { list: [], engId: null };
  var ORT_JS_URL = ORT_JS[0], ORT_BASE_URL = ORT_BASE[0];

  function threadCount(n){
    // Multi-threaded WASM needs SharedArrayBuffer, which needs cross-origin isolation.
    var coi = (typeof SharedArrayBuffer !== 'undefined') && self.crossOriginIsolated;
    var q = new URLSearchParams(location.search);
    var force = parseInt(q.get('t') || '0', 10);
    var cores = navigator.hardwareConcurrency || 2;
    if (force > 0) return force;
    if (!coi) return 1;
    return Math.max(1, Math.min(4, Math.floor(cores / Math.max(1, n))));
  }

  function tileCfg(eng, gpu){
    if (gpu) return LOW ? eng.gpuLow : eng.gpu;
    return LOW ? eng.wasmLow : eng.wasm;
  }

  function initWorkers(eng, n, gpu, onNote){
    var THR = threadCount(n);
    if (onNote) onNote('بنجهّز ' + n + ' مسارات شغل وبنحمّل الموديل (' + eng.mb + '، أول مرة بس)…');
    return new Promise(function(res, rej){
      var list = [], ready = 0, failed = false;
      for (var i = 0; i < n; i++) (function(){
        var wk = new Worker('worker.js?v=24');
        var slot = { wk: wk, job: null, ep: '' };
        wk.onmessage = function(e){
          var m = e.data;
          if (m.type === 'ready') {
            slot.ep = m.ep;
            ready++;
            if (ready === n) {
              WK.list = list; WK.engId = eng.id; WK.modelUrl = eng.urls[0]; WK.gpu = gpu;
              WK.ep = list.every(function(s){ return s.ep === 'webgpu'; }) ? 'webgpu' : 'wasm';
              res(list);
            }
            return;
          }
          if (m.type === 'ep') { slot.ep = m.ep; WK.ep = 'wasm'; return; }
          if (m.type === 'fatal') { if (!failed) { failed = true; rej(new Error(m.message)); } return; }
          if (m.type === 'tile' || m.type === 'tileerr') {
            var j = slot.job; slot.job = null;
            if (j) j(m);
          }
        };
        wk.onerror = function(er){ if (!failed) { failed = true; rej(new Error('worker: ' + ((er && er.message) || 'load error'))); } };
        var tc = tileCfg(eng, gpu);
        wk.postMessage({ type: 'init', ortJs: ORT_JS_URL, ortBase: ORT_BASE_URL, modelUrl: eng.urls[0], threads: THR,
                         ep: gpu ? 'webgpu' : 'wasm', p: tc.tile + 2 * tc.m });
        list.push(slot);
      })();
    });
  }

  function runJob(slot, job, timeoutMs){
    return new Promise(function(res, rej){
      var t = timeoutMs ? setTimeout(function(){ slot.job = null; rej(new Error('slow-start')); }, timeoutMs) : null;
      slot.job = function(m){ if (t) clearTimeout(t); res(m); };
      slot.wk.postMessage({ type: 'tile', id: job.id, x0: job.x0, y0: job.y0, x1: job.x1, y1: job.y1, m: job.margin, p: job.p, scale: job.scale, text: job.text });
    });
  }

  async function upscalePooled(src, scale, eng, onProgress, isCancelled, target){
    // the window size must match what the workers were set up with (one input shape per run)
    var cfg = tileCfg(eng, WK.gpu);
    var TILE = cfg.tile, M = cfg.m, P = TILE + 2 * M;
    var w = src.width, h = src.height;
    var sd = src.getContext('2d').getImageData(0, 0, w, h).data;
    var octx = target.getContext('2d');
    var xs = [], ys = [], x, y;
    for (x = 0; x < w; x += TILE) xs.push(x);
    for (y = 0; y < h; y += TILE) ys.push(y);
    var jobs = [], id = 0;
    for (var yi = 0; yi < ys.length; yi++) {
      for (var xi = 0; xi < xs.length; xi++) {
        var x0 = xs[xi], y0 = ys[yi];
        jobs.push({ id: id++, x0: x0, y0: y0, x1: Math.min(x0 + TILE, w), y1: Math.min(y0 + TILE, h), margin: M, p: P, scale: scale, text: !!eng.text });
      }
    }
    var slots = WK.list;
    for (var si = 0; si < slots.length; si++) {
      var copy = new Uint8ClampedArray(sd);
      slots[si].wk.postMessage({ type: 'src', buf: copy.buffer, w: w, h: h }, [copy.buffer]);
    }
    var next = 0, doneCount = 0, total = jobs.length, t0 = performance.now(), first = true;
    var workers = slots.map(async function(slot){
      while (true) {
        if (isCancelled()) return;
        var idx = next++;
        if (idx >= total) return;
        var job = jobs[idx];
        var res = await runJob(slot, job, first ? 120000 : 0);
        first = false;
        if (res.type === 'tileerr') throw new Error(res.message);
        var tw = res.w, th = res.h;
        var dx = job.x0 * scale, dy = job.y0 * scale;
        // paint this tile straight into the result canvas: no full-size copy is ever held
        octx.putImageData(new ImageData(new Uint8ClampedArray(res.buf), tw, th), dx, dy);
        doneCount++;
        var el = performance.now() - t0;
        onProgress(doneCount / total, (el / doneCount) * (total - doneCount));
      }
    });
    await Promise.all(workers);
    return target;
  }

  // ---- face enhancement (computer only) ------------------------------------
  // GFPGAN v1.4 on each face found in the image the model was given, pasted onto the result.
  var FW = { wk: null, ready: null, pending: null };
  var FACE_MODELS = { det: 'models/retinaface-mnet025.onnx',
                      gfpgan: ['models/gfpgan-v1.4-fp16.onnx.part1', 'models/gfpgan-v1.4-fp16.onnx.part2'] };
  function faceCall(msg, transfer){
    return new Promise(function(res, rej){
      FW.pending = { res: res, rej: rej };
      FW.wk.postMessage(msg, transfer || []);
    });
  }
  function faceWorker(onNote){
    if (FW.ready) return FW.ready;
    FW.wk = new Worker('face-worker.js?v=1');
    FW.wk.onmessage = function(e){
      var m = e.data;
      if (m.type === 'progress') { if (onNote) onNote('بنحمّل موديل الوشوش (١٧٠ ميجا، أول مرة بس)… ' + m.part + '/' + m.of); return; }
      var p = FW.pending; FW.pending = null;
      if (!p) return;
      if (m.type === 'error') p.rej(new Error(m.message)); else p.res(m);
    };
    FW.wk.onerror = function(er){ var p = FW.pending; FW.pending = null; if (p) p.rej(new Error('face worker: ' + ((er && er.message) || 'load error'))); };
    FW.ready = faceCall({ type: 'init', ortJs: ORT_JS_URL, ortBase: ORT_BASE_URL, detUrl: FACE_MODELS.det,
                          gfpganUrls: FACE_MODELS.gfpgan, gpu: USE_GPU, threads: threadCount(1) })
      .catch(function(err){ try { FW.wk.terminate(); } catch (e) {} FW.wk = null; FW.ready = null; throw err; });
    return FW.ready;
  }
  async function enhanceFaces(work, out, k, onNote){
    await faceWorker(onNote);
    var w = work.width, h = work.height;
    var full = work.getContext('2d').getImageData(0, 0, w, h).data;
    // find faces on a copy no bigger than 1280 px, crop them from the full image
    var f = Math.min(1, 1280 / Math.max(w, h)), smw = Math.max(1, Math.round(w * f)), smh = Math.max(1, Math.round(h * f));
    var sc = document.createElement('canvas'); sc.width = smw; sc.height = smh;
    var sctx = sc.getContext('2d'); sctx.imageSmoothingEnabled = true; sctx.imageSmoothingQuality = 'high';
    sctx.drawImage(work, 0, 0, smw, smh);
    var small = sctx.getImageData(0, 0, smw, smh).data;
    var found = await faceCall({ type: 'find', buf: full.buffer, w: w, h: h, small: small.buffer, smw: smw, smh: smh, f: smw / w },
                               [full.buffer, small.buffer]);
    var octx = out.getContext('2d'), n = found.faces.length;
    for (var i = 0; i < n; i++) {
      if (onNote) onNote('بنحسّن الوشوش… ' + (i + 1) + ' من ' + n);
      var r = await faceCall({ type: 'restore', lm: found.faces[i].lm, k: k, W: out.width, H: out.height });
      var b = r.box; if (!b[2] || !b[3]) continue;
      var region = octx.getImageData(b[0], b[1], b[2], b[3]);
      var p = await faceCall({ type: 'paste', region: region.data.buffer, rx: b[0], ry: b[1], rw: b[2], rh: b[3], face: r.face, Mo: r.Mo },
                             [region.data.buffer, r.face]);
      octx.putImageData(new ImageData(new Uint8ClampedArray(p.region), b[2], b[3]), b[0], b[1]);
    }
    return n;
  }

  function unsharp(canvas, amount){
    if (!(amount > 0)) return;
    var ctx = canvas.getContext('2d');
    var w = canvas.width, h = canvas.height;
    var img = ctx.getImageData(0, 0, w, h);
    var d = img.data;
    var tmp = new Uint8ClampedArray(d.length);
    var x, y, c, i, l, r;
    for (y = 0; y < h; y++) {
      var row = y * w * 4;
      for (x = 0; x < w; x++) {
        i = row + x * 4;
        l = x > 0 ? i - 4 : i;
        r = x < w - 1 ? i + 4 : i;
        for (c = 0; c < 3; c++) tmp[i + c] = (d[l + c] + d[i + c] + d[r + c]) / 3;
        tmp[i + 3] = 255;
      }
    }
    for (y = 0; y < h; y++) {
      var row2 = y * w * 4;
      var up = y > 0 ? row2 - w * 4 : row2;
      var dn = y < h - 1 ? row2 + w * 4 : row2;
      for (x = 0; x < w; x++) {
        i = row2 + x * 4;
        for (c = 0; c < 3; c++) {
          var bb = (tmp[up + x * 4 + c] + tmp[i + c] + tmp[dn + x * 4 + c]) / 3;
          var v = d[i + c] + amount * (d[i + c] - bb);
          d[i + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function renderCompare(){
    if (!st.outW) return;
    var cw = Math.min(320, st.outW), ch = Math.min(320, st.outH);
    cmpBefore.width = cw; cmpBefore.height = ch;
    cmpAfter.width = cw; cmpAfter.height = ch;
    var sx = Math.floor((st.outW - cw) / 2), sy = Math.floor((st.outH - ch) / 2);
    cmpAfter.getContext('2d').drawImage(afterC, sx, sy, cw, ch, 0, 0, cw, ch);
    var g = cmpBefore.getContext('2d');
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    g.drawImage(st.src, sx / st.scale, sy / st.scale, cw / st.scale, ch / st.scale, 0, 0, cw, ch);
    cmp.classList.add('show');
  }

  function drawSource(img, w, h){
    var c = document.createElement('canvas');
    c.width = w; c.height = h;
    c.getContext('2d').drawImage(img, 0, 0, w, h);
    return c;
  }
  async function acceptFile(file){
    if (!file) return;
    if (!/^image\//.test(file.type) && !/\.(jpe?g|png|webp|heic|heif)$/i.test(file.name || '')) {
      show('err', 'الملف ده مش صورة. اختار صورة JPG أو PNG.');
      return;
    }
    hideNote();
    result.classList.remove('show');
    cmp.classList.remove('show');
    var w, h, src;
    try {
      if (window.createImageBitmap) {
        try { var bmp = await createImageBitmap(file, {imageOrientation:'from-image'}); w=bmp.width; h=bmp.height; src=drawSource(bmp,w,h); bmp.close && bmp.close(); }
        catch(e){ var bmp2 = await createImageBitmap(file); w=bmp2.width; h=bmp2.height; src=drawSource(bmp2,w,h); bmp2.close && bmp2.close(); }
      } else {
        var url = URL.createObjectURL(file);
        var img = await new Promise(function(res,rej){ var i=new Image(); i.onload=function(){res(i);}; i.onerror=rej; i.src=url; });
        w=img.naturalWidth; h=img.naturalHeight; src=drawSource(img,w,h);
        URL.revokeObjectURL(url);
      }
    } catch(err) {
      show('err', 'مش عارف أفتح الصورة دي. لو جاية من الآيفون بصيغة HEIC، حوّلها لـ JPG الأول.');
      return;
    }
    st.file=file; st.src=src; st.w=w; st.h=h; st.kFactor=1; st.retried=false; st.stepIdx=0; st.retrying=false;
    // pick the engine by how long the heavy model would take on this photo:
    // about 1600 s per megapixel on a CPU-only browser
    st.autoSwitched = false;
    fname.textContent = file.name || 'صورة';
    fdims.textContent = w + ' × ' + h + ' بكسل · ' + fmtBytes(file.size);
    thumb.src = src.toDataURL('image/jpeg', 0.7);
    fileInfo.classList.add('show');
    ready();
  }

  function ready(){
    if (!st.src) { goBtn.disabled = true; paintEngines(); return; }
    st.kFactor = 1;
    var pl = planForEngine(st.engine, st.w, st.h);
    st.scale = pl.net;
    var hint = '', kind = 'ok';
    // measured on a CPU-only browser: about 115 s per megapixel for the light model,
    // about 1600 s per megapixel for x4plus
    var rate = ENGINES[st.engine].full ? 1600 : 115;
    var est = Math.round((pl.sw * pl.sh) / 1e6 * rate);
    if (USE_GPU) {
      hint = 'هنستخدم كرت الشاشة، فهيبقى أسرع بكتير من المعالج. هتطلع ' + pl.outW + ' × ' + pl.outH + ' بكسل، والوقت الفاضل هيبان بعد أول جزء.';
    } else {
      hint = 'تقدير الوقت على الجهاز ده حوالي ' + fmtT(Math.max(15, est * 1000)) + '، وهتطلع ' + pl.outW + ' × ' + pl.outH + ' بكسل.';
      if (est > 600) kind = 'warn';
    }
    if (pl.scaled) {
      hint = 'الصورة دي أكبر من اللي ذاكرة الجهاز ده تقدر عليه، فهنكبّرها بمقاس ' + pl.outW + ' × ' + pl.outH +
             ' (بدل ' + (st.w * pl.net) + ' × ' + (st.h * pl.net) + ') — كده الشغل هيخلص من غير ما الذاكرة تخلص.';
      kind = 'warn';
    }
    if (hint) show(kind, hint); else hideNote();
    paintEngines();
    goBtn.disabled = false;
  }

  var wakeLock = null;
  async function keepAwake(){
    try { if ('wakeLock' in navigator) wakeLock = await navigator.wakeLock.request('screen'); } catch (e) {}
  }
  function releaseAwake(){ try { if (wakeLock) { wakeLock.release(); wakeLock = null; } } catch (e) {} }
  function notifyDone(text){
    try {
      if (window.Notification && Notification.permission === 'granted') {
        new Notification('مكبّر الصور', { body: text, tag: 'upscale-done' });
      }
    } catch (e) {}
  }

  function setProgress(p, msg){
    bar.classList.add('show');
    fill.style.width = Math.max(2, Math.round(p * 100)) + '%';
    lbl.textContent = msg || ('شغّال… ' + Math.round(p * 100) + '%');
  }
  // بين كل محاولة ومحاولة: نشيل كانفس النتيجة ونقفل الـ workers عشان ذاكرة
  // الموديل في الـ WASM تتحرر فعلًا، مش تتحسب بس.
  function releaseAll(){
    try { afterC.width = 0; afterC.height = 0; } catch (e) {}
    try {
      for (var i = 0; i < WK.list.length; i++) { try { WK.list[i].wk.terminate(); } catch (e) {} }
      WK.list = [];
    } catch (e) {}
  }
  async function run(){
    if (!st.src || st.busy) return;
    st.busy = true; st.cancel = false;
    goBtn.disabled = true;
    if (cancelBtn) cancelBtn.classList.add('show');
    hideNote();
    result.classList.remove('show');
    cmp.classList.remove('show');
    var eng = ENGINES[st.engine];
    var autoNote = '';
    if (!st.retrying) st.stepIdx = 0;
    st.retrying = false;
    var plan = null, net = 2, scale = 2;
    var t0 = performance.now();
    try {
      if (window.Notification && Notification.permission === 'default') { try { Notification.requestPermission(); } catch (e) {} }
      keepAwake();
      setProgress(0.01, 'بنجهّز الموديل…');
      if (gpuReady) await gpuReady;
      var n = Math.min(eng.maxWorkers, Math.max(1, (navigator.hardwareConcurrency || 2)));
      var wq = parseInt(new URLSearchParams(location.search).get('w') || '0', 10);
      if (wq > 0) n = Math.min(eng.maxWorkers, wq);
      if (eng.full && CORES >= 6 && MEMGB >= 8) n = 3;
      if (LOW && !wq) n = Math.min(2, Math.max(1, Math.floor(CORES / 2)));
      // the full model on a phone: one worker (it gets all the threads), so two copies of
      // the model and their tile buffers never sit in memory at the same time
      if (LOW && !wq && eng.full) n = 1;
      // one graphics card: a single worker feeds it, more would only compete for it
      if (USE_GPU) n = 1;
      if (WK.modelUrl !== eng.urls[0] || !WK.list.length || WK.gpu !== USE_GPU) {
        for (var wi = 0; wi < WK.list.length; wi++) { try { WK.list[wi].wk.terminate(); } catch (e) {} }
        WK.list = [];
        await initWorkers(eng, n, USE_GPU, function(msg){ setProgress(0.02, msg); });
      }
      // the card was offered but did not pass the worker's check: plan for the CPU from now on
      if (USE_GPU && WK.ep !== 'webgpu') USE_GPU = false;
      st.ep = WK.ep || 'wasm';
      plan = planForEngine(st.engine, st.w, st.h);
      net = plan.net; scale = net;
      var work = st.src;
      if (plan.sw !== st.w || plan.sh !== st.h) {
        work = document.createElement('canvas');
        work.width = plan.sw; work.height = plan.sh;
        var wctx = work.getContext('2d');
        wctx.imageSmoothingEnabled = true; wctx.imageSmoothingQuality = 'high';
        wctx.drawImage(st.src, 0, 0, st.w, st.h, 0, 0, plan.sw, plan.sh);
      }
      setProgress(0.04, 'بنكبّر…');
      afterC.width = plan.outW; afterC.height = plan.outH;
      await upscalePooled(work, scale, eng, function(rate, eta){
        var p = 0.04 + rate * 0.9;
        setProgress(p, 'بنكبّر… ' + Math.round(rate * 100) + '%' + (rate < 1 && eta > 800 ? ' · فاضل حوالي ' + fmtT(eta) : ''));
        document.title = Math.round(rate * 100) + '% · مكبّر الصور';
      }, function(){ return st.cancel; }, afterC);
      var faceNote = '';
      if (faceChk && faceChk.checked && !LOW && eng.id === 'best' && !st.cancel) {
        setProgress(0.95, 'بندوّر على الوشوش…');
        try {
          var nf = await enhanceFaces(work, afterC, net, function(msg){ setProgress(0.95, msg); });
          faceNote = nf ? ('حسّنت ' + nf + (nf === 1 ? ' وش. ' : ' وشوش. ')) : 'ملقتش وشوش واضحة في الصورة. ';
        } catch (ferr) {
          console.error(ferr);
          faceNote = 'تحسين الوشوش ما اشتغلش المرة دي، والصورة متكبّرة عادي. ';
        }
      }
      work = null;
      var outW = plan.outW, outH = plan.outH;
      st.outW = outW; st.outH = outH; st.scale = net;
      if (sharpenChk.checked) unsharp(afterC, 0.25);
      renderCompare();
      var secs = ((performance.now() - t0) / 1000).toFixed(1);
      setProgress(1, 'خلصت في ' + secs + ' ثانية');
      document.title = 'خلصت · مكبّر الصور';
      notifyDone('التكبير خلص: ' + outW + ' × ' + outH + ' بكسل في ' + secs + ' ثانية');
      await makeDownloads();
      result.classList.add('show');
      result.scrollIntoView({behavior:'smooth', block:'start'});
      var sizeNote = plan.scaled ? ('كبّرتها بمقاس ' + outW + ' × ' + outH + ' لأن ذاكرة الجهاز مش مسامحة أكتر من كده (بدل ' + (st.w * net) + ' × ' + (st.h * net) + '). ') : '';
      var epNote = (WK.ep === 'webgpu') ? ' (على كرت الشاشة)' : '';
      show('ok', 'خلصت في ' + secs + ' ثانية. ' + autoNote + faceNote + sizeNote + 'النتيجة: ' + outW + ' × ' + outH + ' بكسل (كانت ' + st.w + ' × ' + st.h + '). الموديل: ' + eng.label + epNote + '.');
    } catch(err) {
      if (String((err && err.message) || err) === 'cancelled') {
        bar.classList.remove('show');
        show('warn', 'وقفت التكبير. الصورة زي ما هي، جرّب تاني لما تحب.');
      } else {
        console.error(err);
        var msg = String((err && err.message) || err);
        if (/memory|allocation|range|offset|Array buffer|out of memory/i.test(msg)) {
          st.stepIdx = (st.stepIdx || 0) + 1;
          if (st.stepIdx < LADDER.length) {
            st.retrying = true;
            st.busy = false;
            goBtn.disabled = false;
            releaseAll();
            show('warn', 'الذاكرة مش مسامحة للمقاس ده، فبجرّب تاني بمقاس أصغر (' + Math.round(LADDER[st.stepIdx] * 100) + '%)…');
            setTimeout(function(){ run(); }, 600);
            return;
          }
          show('err', 'الذاكرة مش مسامحة أكتر من كده على الجهاز ده: جرّبت لحد ' + Math.round(LADDER[LADDER.length - 1] * 100) + '% من المقاس ومكملش. جرّب صورة أصغر شوية، أو اقفل تطبيقات تانية وجرّب تاني.');
        } else if (msg === 'slow-start') {
          show('err', 'التكبير واقف من أول قطعة — يعني كرت الشاشة على الجهاز ده مش مساعد. اختار «أسرع» وجرّب تاني، أو جرّب متصفح تاني.');
        } else {
          show('err', 'حصلت مشكلة وأنا بكبّر: ' + msg.slice(0, 180));
        }
        bar.classList.remove('show');
      }
    } finally {
      releaseAwake();
      setTimeout(function(){ document.title = 'مكبّر الصور — كبّر صورك ٢× و٤×'; }, 5000);
      st.busy = false;
      goBtn.disabled = false;
      if (cancelBtn) cancelBtn.classList.remove('show');
    }
  }

  function canvasBlob(canvas, type, q){
    return new Promise(function(res, rej){
      try { canvas.toBlob(function(b){ b ? res(b) : rej(new Error('encode failed')); }, type, q); }
      catch(e){ rej(e); }
    });
  }
  async function makeDownloads(){
    var base = ((st.file && st.file.name) || 'image').replace(/\.[^.]+$/, '').slice(0, 60);
    try {
      var jpg = await canvasBlob(afterC, 'image/jpeg', 0.95);
      if (st.urlJpg) URL.revokeObjectURL(st.urlJpg);
      st.urlJpg = URL.createObjectURL(jpg);
      dlJpg.href = st.urlJpg; dlJpg.download = base + '-' + st.scale + 'x.jpg';
    } catch(e){ dlJpg.removeAttribute('href'); }
    try {
      var png = await canvasBlob(afterC, 'image/png');
      if (st.urlPng) URL.revokeObjectURL(st.urlPng);
      st.urlPng = URL.createObjectURL(png);
      dlPng.href = st.urlPng; dlPng.download = base + '-' + st.scale + 'x.png';
    } catch(e){ dlPng.removeAttribute('href'); }
  }

  function paintEngines(){
    Array.prototype.forEach.call(engSeg.querySelectorAll('button'), function(b){
      b.classList.toggle('on', b.dataset.eng === st.engine);
    });
    if (engNote) {
      var outTxt = '';
      if (st.src) { var pl2 = planForEngine(st.engine, st.w, st.h); outTxt = ' · هتطلع ' + pl2.outW + ' × ' + pl2.outH; }
      var NOTES = {
        best: 'أعلى جودة (الافتراضي): موديل Real-ESRGAN x4plus، بيشتغل على الصورة بمقاسها الكامل. على الكمبيوتر بيكبّر ٤×، وعلى الموبايل ٤× لو الصورة صغيرة و٢× لو كبيرة. بيستخدم كرت الشاشة لو المتصفح بيسمح (آيفون بـ iOS 26 أو أحدث). تحميله ٦٧ ميجا أول مرة.',
        text: 'تصميمات وكلام: نفس موديل «أعلى جودة»، وبعده بينضّف الدوشة والنقط والهالات اللي حوالين الحروف عشان الكلام يطلع حاد. مناسب للدعوات والبوسترات والتصميمات اللي فيها كلام غامق على خلفية فاتحة. للصور العادية استخدم «أعلى جودة».',
        fast: 'أسرع (جودة أقل بوضوح): موديل أخف بيكبّر ٢× بسرعة، بس بيدوّب تفاصيل النصوص والخطوط والوشوش. استخدمه بس لو الذاكرة مش مسامحة أو مستعجل جدًا.'
      };
      engNote.innerHTML = (NOTES[st.engine] || '') + outTxt;
      if (faceOpt) faceOpt.style.display = (!LOW && st.engine === 'best') ? 'flex' : 'none';
    }
  }
  paintEngines();
  gpuReady = detectGPU().then(function(){ if (st.src && !st.busy) ready(); else paintEngines(); });
  picker.addEventListener('change', function(e){ acceptFile(e.target.files && e.target.files[0]); });
  ['dragenter','dragover'].forEach(function(ev){ drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.add('hot'); }); });
  ['dragleave','drop'].forEach(function(ev){ drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.remove('hot'); }); });
  drop.addEventListener('drop', function(e){ var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; acceptFile(f); });
  if (engSeg) engSeg.addEventListener('click', function(e){
    var b = e.target.closest('button[data-eng]'); if (!b) return;
    st.engine = b.dataset.eng;
    paintEngines();
    result.classList.remove('show'); ready();
  });
  if (gpuChk) gpuChk.addEventListener('change', function(){ sessCache = {}; epUsed = {}; });
  if (cancelBtn) cancelBtn.addEventListener('click', function(){ st.cancel = true; lbl.textContent = 'بوقف…'; });
  tabs.addEventListener('click', function(e){
    var b = e.target.closest('button[data-view]'); if (!b) return;
    var view = b.dataset.view;
    Array.prototype.forEach.call(tabs.querySelectorAll('button'), function(x){ x.classList.toggle('on', x === b); });
    if (view === 'before' && !beforeC.width) {
      beforeC.width = st.outW; beforeC.height = st.outH;
      var ctx = beforeC.getContext('2d');
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(st.src, 0, 0, st.outW, st.outH);
    }
    afterC.style.display = view === 'after' ? 'block' : 'none';
    beforeC.style.display = view === 'before' ? 'block' : 'none';
  });
  goBtn.addEventListener('click', run);
  again.addEventListener('click', function(){
    picker.value = ''; st.file = null; st.src = null;
    fileInfo.classList.remove('show'); result.classList.remove('show'); cmp.classList.remove('show');
    hideNote(); bar.classList.remove('show'); goBtn.disabled = true;
    window.scrollTo({top:0, behavior:'smooth'});
  });
})();
