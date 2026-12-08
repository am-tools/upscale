(function(){
  'use strict';
  var $ = function(id){ return document.getElementById(id); };
  var drop=$('drop'), picker=$('picker'), fileInfo=$('fileInfo'), thumb=$('thumb'), fname=$('fname'), fdims=$('fdims');
  var goBtn=$('go'), bar=$('bar'), fill=$('fill'), lbl=$('lbl'), note=$('note'), result=$('result');
  var afterC=$('afterCanvas'), beforeC=$('beforeCanvas'), tabs=$('tabs'), dlJpg=$('dlJpg'), dlPng=$('dlPng'), again=$('again');
  var seg=$('seg'), cmp=$('cmp'), cmpBefore=$('cmpBefore'), cmpAfter=$('cmpAfter'), sharpenChk=$('sharpen');
  var engSeg=$('eng'), engNote=$('engNote'), cancelBtn=$('cancel'), gpuChk=$('gpu');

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
  function outCeiling(){
    if (qs.get('cap')) return parseInt(qs.get('cap'), 10);
    if (isIOS || LOW) return 7.0e6;
    if (MEMGB <= 6) return 10e6;
    return 24e6;
  }
  function inCeiling(){
    if (qs.get('incap')) return parseInt(qs.get('incap'), 10);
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
  // النتيجة النهائية اللي بنسلّمها: «أعلى جودة» على الموبايل ٢× (بنصغّر الدخل للنص
  // ونشغّل نفس موديل ٤×، فالشغل والذاكرة بينزلوا للربع)، وعلى الكمبيوتر ٤×.
  // الوضع السريع دايمًا ٢× بموديله الأخف.
  function netScaleFor(engine){ return (engine === 'best') ? (LOW ? 2 : 4) : 2; }
  function planForEngine(engine, w, h){
    var ms = (engine === 'best') ? 4 : 2;
    var net = netScaleFor(engine);
    var pre = net / ms;
    var p = planFor(w * pre, h * pre, ms);
    p.net = net; p.modelScale = ms; p.pre = pre;
    return p;
  }
  // A real GPU only: a software rasteriser that answers as "webgpu" is slower than the CPU path.
  var HAS_GPU = false;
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
    } catch (e) { HAS_GPU = false; }
  }

  var ENGINES = {
    best: { id:'best', label:'Real-ESRGAN x4plus', mb:'67 ميجا',
      urls:[
        'https://huggingface.co/thisismert/real-esrgan-onnx/resolve/main/onnx/RealESRGAN_x4plus.onnx',
        'https://huggingface.co/vikasghodke/real-esrgan-onnx/resolve/main/onnx/RealESRGAN_x4plus.onnx'
      ],
      gpu:{tile:224, m:24}, wasm:{tile:128, m:8}, maxWorkers:2 },
    fast: { id:'fast', label:'realesr-general-x4v3', mb:'4.8 ميجا',
      urls:[
        'https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx',
        'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx'
      ],
      gpu:{tile:192, m:16}, wasm:{tile:192, m:12}, maxWorkers:4 }
  };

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

  function initWorkers(eng, n, onNote){
    var THR = threadCount(n);
    if (onNote) onNote('بنجهّز ' + n + ' مسارات شغل وبنحمّل الموديل (' + eng.mb + '، أول مرة بس)…');
    return new Promise(function(res, rej){
      var list = [], ready = 0, failed = false;
      for (var i = 0; i < n; i++) (function(){
        var wk = new Worker('worker.js?v=22');
        var slot = { wk: wk, job: null };
        wk.onmessage = function(e){
          var m = e.data;
          if (m.type === 'ready') { ready++; if (ready === n) { WK.list = list; WK.engId = eng.id; res(list); } return; }
          if (m.type === 'fatal') { if (!failed) { failed = true; rej(new Error(m.message)); } return; }
          if (m.type === 'tile' || m.type === 'tileerr') {
            var j = slot.job; slot.job = null;
            if (j) j(m);
          }
        };
        wk.onerror = function(er){ if (!failed) { failed = true; rej(new Error('worker: ' + ((er && er.message) || 'load error'))); } };
        wk.postMessage({ type: 'init', ortJs: ORT_JS_URL, ortBase: ORT_BASE_URL, modelUrl: eng.urls[0], threads: THR });
        list.push(slot);
      })();
    });
  }

  function runJob(slot, job, timeoutMs){
    return new Promise(function(res, rej){
      var t = timeoutMs ? setTimeout(function(){ slot.job = null; rej(new Error('slow-start')); }, timeoutMs) : null;
      slot.job = function(m){ if (t) clearTimeout(t); res(m); };
      slot.wk.postMessage({ type: 'tile', id: job.id, x0: job.x0, y0: job.y0, x1: job.x1, y1: job.y1, m: job.margin, scale: job.scale });
    });
  }

  async function upscalePooled(src, scale, eng, onProgress, isCancelled, target){
    var cfg = eng.wasm;
    // low-memory devices use smaller tiles: peak memory per worker scales with tile area
    var TILE = LOW ? (eng.id === 'best' ? 96 : 128) : cfg.tile;
    var M = LOW ? 8 : cfg.m;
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
        jobs.push({ id: id++, x0: x0, y0: y0, x1: Math.min(x0 + TILE, w), y1: Math.min(y0 + TILE, h), margin: M, scale: scale });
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
    var rate = (st.engine === 'best') ? 1600 : 115;
    var est = Math.round((pl.sw * pl.sh) / 1e6 * rate);
    hint = 'تقدير الوقت على الجهاز ده حوالي ' + fmtT(Math.max(15, est * 1000)) + '، وهتطلع ' + pl.outW + ' × ' + pl.outH + ' بكسل.';
    if (est > 600) kind = 'warn';
    if (st.engine === 'best' && pl.net === 2) {
      hint += ' على الموبايل بنعمل النتيجة ٢× (بنصغّر الصورة للنص ونشغّل موديل ٤×) — نفس الموديل، وربع الشغل والذاكرة.';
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
    var scale = (st.engine === 'best') ? 4 : 2, autoNote = '';
    if (!st.retrying) st.stepIdx = 0;
    st.retrying = false;
    var plan = planForEngine(st.engine, st.w, st.h);
    var net = plan.net;
    var t0 = performance.now();
    try {
      if (window.Notification && Notification.permission === 'default') { try { Notification.requestPermission(); } catch (e) {} }
      keepAwake();
      setProgress(0.01, 'بنجهّز الموديل…');
      var n = Math.min(eng.maxWorkers, Math.max(1, (navigator.hardwareConcurrency || 2)));
      var wq = parseInt(new URLSearchParams(location.search).get('w') || '0', 10);
      if (wq > 0) n = Math.min(eng.maxWorkers, wq);
      if (eng.id === 'best' && CORES >= 6 && MEMGB >= 8) n = 3;
      if (LOW && !wq) n = Math.min(2, Math.max(1, Math.floor(CORES / 2)));
      if (WK.engId !== eng.id || !WK.list.length) {
        for (var wi = 0; wi < WK.list.length; wi++) { try { WK.list[wi].wk.terminate(); } catch (e) {} }
        WK.list = [];
        await initWorkers(eng, n, function(msg){ setProgress(0.02, msg); });
      }
      st.ep = 'wasm';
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
      show('ok', 'خلصت في ' + secs + ' ثانية. ' + autoNote + sizeNote + 'النتيجة: ' + outW + ' × ' + outH + ' بكسل (كانت ' + st.w + ' × ' + st.h + '). الموديل: ' + eng.label + '.');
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
      engNote.innerHTML = ((st.engine === 'best')
        ? 'أعلى جودة (الافتراضي): موديل Real-ESRGAN x4plus. على الكمبيوتر بيكبّر ٤×، وعلى الموبايل بنسلّم ٢× بنفس الموديل (بنصغّر الصورة للنص الأول) عشان الذاكرة. تحميله ٦٧ ميجا أول مرة، وبياخد وقت أطول من الوضع السريع.'
        : 'أسرع (جودة أقل بوضوح): موديل أخف بيكبّر ٢× بسرعة، بس بيدوّب تفاصيل النصوص والخطوط والوشوش. استخدمه بس لو الذاكرة مش مسامحة أو مستعجل جدًا.') + outTxt;
    }
  }
  paintEngines();
  detectGPU().then(function(){ paintEngines(); });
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
