(function(){
  'use strict';
  var $ = function(id){ return document.getElementById(id); };
  var drop=$('drop'), picker=$('picker'), fileInfo=$('fileInfo'), thumb=$('thumb'), fname=$('fname'), fdims=$('fdims');
  var goBtn=$('go'), bar=$('bar'), fill=$('fill'), lbl=$('lbl'), note=$('note'), result=$('result');
  var afterC=$('afterCanvas'), beforeC=$('beforeCanvas'), tabs=$('tabs'), dlJpg=$('dlJpg'), dlPng=$('dlPng'), again=$('again');
  var seg=$('seg'), cmp=$('cmp'), cmpBefore=$('cmpBefore'), cmpAfter=$('cmpAfter'), sharpenChk=$('sharpen');
  var engSeg=$('eng'), engNote=$('engNote'), cancelBtn=$('cancel');

  var isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform==='MacIntel' && navigator.maxTouchPoints>1);
  var MAXOUT = isIOS ? 12e6 : 32e6;
  var HAS_GPU = !!navigator.gpu;

  var ENGINES = {
    best: { id:'best', label:'Real-ESRGAN x4plus', mb:'67 ميجا',
      urls:[
        'https://huggingface.co/thisismert/real-esrgan-onnx/resolve/main/onnx/RealESRGAN_x4plus.onnx',
        'https://huggingface.co/vikasghodke/real-esrgan-onnx/resolve/main/onnx/RealESRGAN_x4plus.onnx'
      ],
      gpu:{tile:224, m:24}, wasm:{tile:128, m:8} },
    fast: { id:'fast', label:'realesr-general-x4v3', mb:'4.8 ميجا',
      urls:[
        'https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx',
        'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx'
      ],
      gpu:{tile:192, m:16}, wasm:{tile:192, m:12} }
  };

  var st = {file:null, src:null, w:0, h:0, scale:2, engine:(HAS_GPU?'best':'fast'), busy:false, cancel:false,
            outW:0, outH:0, urlJpg:null, urlPng:null, ep:''};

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

  var sessCache = {}, epUsed = {}, ortReady = false;
  async function getSession(eng, onNote){
    if (sessCache[eng.id]) return sessCache[eng.id];
    if (!ortReady) {
      await loadScript(ORT_JS);
      ort.env.wasm.wasmPaths = ORT_BASE[0];
      ort.env.wasm.numThreads = 1;
      ort.env.logLevel = 'error';
      ortReady = true;
    }
    var eps = HAS_GPU ? ['webgpu', 'wasm'] : ['wasm'];
    var lastErr = null;
    for (var i = 0; i < eng.urls.length; i++) {
      try {
        if (onNote) onNote('بنحمّل موديل ' + eng.label + ' (' + eng.mb + '، أول مرة بس)…');
        var s = await ort.InferenceSession.create(eng.urls[i], { executionProviders: eps, graphOptimizationLevel: 'all' });
        s.__url = eng.urls[i];
        sessCache[eng.id] = s; epUsed[eng.id] = HAS_GPU ? 'webgpu' : 'wasm';
        return s;
      } catch (e) {
        lastErr = e;
        if (HAS_GPU) {
          try {
            if (onNote) onNote('كرت الشاشة مش راضي يشتغل، بنكمّل على المعالج…');
            var s2 = await ort.InferenceSession.create(eng.urls[i], { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
            s2.__url = eng.urls[i];
            sessCache[eng.id] = s2; epUsed[eng.id] = 'wasm';
            return s2;
          } catch (e2) { lastErr = e2; }
        }
      }
    }
    throw new Error('مش عارف أحمّل الموديل. اتأكد إن النت شغّال وجرّب تاني. (' + String((lastErr&&lastErr.message)||lastErr).slice(0,90) + ')');
  }

  // Some devices advertise WebGPU but run it on a software rasteriser (or a very weak GPU).
  // Time one tiny tile first; if the GPU is slower than the CPU path, switch to WASM.
  async function probeOrFallback(eng, sess, ep, onNote){
    if (ep !== 'webgpu') return { sess: sess, ep: ep };
    var t = 64;
    var inp = new Float32Array(3 * t * t);
    for (var i = 0; i < inp.length; i++) inp[i] = 0.5;
    var feeds = {};
    feeds[sess.inputNames[0]] = new ort.Tensor('float32', inp, [1, 3, t, t]);
    var finished = false;
    sess.run(feeds).then(function(){ finished = true; }).catch(function(){ finished = true; });
    var start = performance.now();
    while (performance.now() - start < 8000 && !finished) {
      await new Promise(function(r){ setTimeout(r, 200); });
    }
    var ms = performance.now() - start;
    if (finished && ms < 2500) {
      onNote('كرت الشاشة شغّال كويس — بنكمّل عليه.');
      return { sess: sess, ep: ep };
    }
    onNote('كرت الشاشة على الجهاز ده مش أسرع من المعالج، فبنكمّل على المعالج…');
    var url = sess.__url || eng.urls[0];
    var s2 = await ort.InferenceSession.create(url, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    s2.__url = url;
    sessCache[eng.id] = s2; epUsed[eng.id] = 'wasm';
    return { sess: s2, ep: 'wasm' };
  }

  async function upscale(src, scale, eng, sess, ep, onProgress, isCancelled){
    var S = 4;
    var cfg = (ep === 'webgpu') ? eng.gpu : eng.wasm;
    var TILE = cfg.tile, M = cfg.m;
    var w = src.width, h = src.height;
    var sd = src.getContext('2d').getImageData(0, 0, w, h).data;
    var outW = w * scale, outH = h * scale;
    var out = document.createElement('canvas');
    out.width = outW; out.height = outH;
    var octx = out.getContext('2d');
    var img = octx.createImageData(outW, outH);
    var od = img.data;
    var xs = [], ys = [], x, y;
    for (x = 0; x < w; x += TILE) xs.push(x);
    for (y = 0; y < h; y += TILE) ys.push(y);
    var total = xs.length * ys.length, done = 0, t0 = performance.now();
    var iname = sess.inputNames[0], oname = sess.outputNames[0];
    for (var yi = 0; yi < ys.length; yi++) {
      for (var xi = 0; xi < xs.length; xi++) {
        if (isCancelled()) throw new Error('cancelled');
        var x0 = xs[xi], y0 = ys[yi];
        var x1 = Math.min(x0 + TILE, w), y1 = Math.min(y0 + TILE, h);
        var tx0 = Math.max(0, x0 - M), ty0 = Math.max(0, y0 - M);
        var tx1 = Math.min(w, x1 + M), ty1 = Math.min(h, y1 + M);
        var tw = tx1 - tx0, th = ty1 - ty0, plane = tw * th;
        var inp = new Float32Array(3 * plane);
        for (var yy = 0; yy < th; yy++) {
          var srow = ((ty0 + yy) * w + tx0) * 4;
          var prow = yy * tw;
          for (var xx = 0; xx < tw; xx++) {
            var si = srow + xx * 4, pi = prow + xx;
            inp[pi] = sd[si] / 255;
            inp[plane + pi] = sd[si + 1] / 255;
            inp[2 * plane + pi] = sd[si + 2] / 255;
          }
        }
        var feeds = {};
        feeds[iname] = new ort.Tensor('float32', inp, [1, 3, th, tw]);
        var res = await sess.run(feeds);
        var o = res[oname].data;
        var ow = tw * S, opl = ow * th * S;
        var ox0 = (x0 - tx0) * S, oy0 = (y0 - ty0) * S;
        var ry, rx, oi, di;
        if (scale === 4) {
          var cw = (x1 - x0) * S, ch = (y1 - y0) * S;
          for (ry = 0; ry < ch; ry++) {
            var base = ((y0 * S + ry) * outW + x0 * S) * 4;
            for (rx = 0; rx < cw; rx++) {
              oi = (oy0 + ry) * ow + (ox0 + rx);
              di = base + rx * 4;
              od[di] = clamp255(o[oi] * 255);
              od[di + 1] = clamp255(o[opl + oi] * 255);
              od[di + 2] = clamp255(o[2 * opl + oi] * 255);
              od[di + 3] = 255;
            }
          }
        } else {
          var cw2 = (x1 - x0) * 2, ch2 = (y1 - y0) * 2;
          for (ry = 0; ry < ch2; ry++) {
            var base2 = ((y0 * 2 + ry) * outW + x0 * 2) * 4;
            var r0 = (oy0 + ry * 2) * ow + ox0;
            for (rx = 0; rx < cw2; rx++) {
              var a0 = r0 + rx * 2;
              var a1 = a0 + 1, b0 = a0 + ow, b1 = b0 + 1;
              di = base2 + rx * 4;
              od[di] = clamp255((o[a0] + o[a1] + o[b0] + o[b1]) * 63.75);
              od[di + 1] = clamp255((o[opl + a0] + o[opl + a1] + o[opl + b0] + o[opl + b1]) * 63.75);
              od[di + 2] = clamp255((o[2 * opl + a0] + o[2 * opl + a1] + o[2 * opl + b0] + o[2 * opl + b1]) * 63.75);
              od[di + 3] = 255;
            }
          }
        }
        done++;
        var el = performance.now() - t0;
        onProgress(done / total, (el / done) * (total - done));
        await new Promise(function(r){ setTimeout(r, 0); });
      }
    }
    octx.putImageData(img, 0, 0);
    return out;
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
    st.file=file; st.src=src; st.w=w; st.h=h;
    fname.textContent = file.name || 'صورة';
    fdims.textContent = w + ' × ' + h + ' بكسل · ' + fmtBytes(file.size);
    thumb.src = src.toDataURL('image/jpeg', 0.7);
    fileInfo.classList.add('show');
    ready();
  }

  function ready(){
    if (!st.src) { goBtn.disabled = true; return; }
    var px = st.w * st.h;
    var hint = '';
    if (st.scale === 4 && px * 16 > MAXOUT) {
      hint = 'الصورة دي كبيرة على ٤× على الجهاز ده (النتيجة هتعدي حدود المتصفح) — لو اخترت ٤× هنعملها ٢× تلقائي.';
    } else if (px > 2.5e6) {
      hint = 'صورة كبيرة: التكبير هيمشي على قطع صغيرة، فممكن ياخد دقايق. سيب التاب مفتوح.';
    } else if (px > 9e5) {
      hint = 'صورة متوسطة الحجم — التكبير ممكن ياخد من نص دقيقة لدقيقة.';
    }
    if (hint) show('warn', hint); else hideNote();
    goBtn.disabled = false;
  }

  function setProgress(p, msg){
    bar.classList.add('show');
    fill.style.width = Math.max(2, Math.round(p * 100)) + '%';
    lbl.textContent = msg || ('شغّال… ' + Math.round(p * 100) + '%');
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
    var scale = st.scale, autoNote = '';
    if (scale === 4 && st.w * st.h * 16 > MAXOUT) {
      scale = 2;
      autoNote = 'ملاحظة: الصورة كبيرة على ٤× على الجهاز ده، فعملتلك ٢× (أكبر حجم ممكن هنا). ';
    }
    var t0 = performance.now();
    try {
      setProgress(0.01, 'بنجهّز الموديل…');
      var sess = await getSession(eng, function(msg){ setProgress(0.02, msg); });
      var ep = epUsed[eng.id] || 'wasm';
      setProgress(0.03, 'بنختبر سرعة الجهاز…');
      var pr = await probeOrFallback(eng, sess, ep, function(msg){ setProgress(0.03, msg); });
      sess = pr.sess; ep = pr.ep;
      st.ep = ep;
      setProgress(0.04, 'بنكبّر… أول قطعة بتحدد السرعة');
      var big = await upscale(st.src, scale, eng, sess, ep, function(rate, eta){
        setProgress(0.04 + rate * 0.9, 'بنكبّر… ' + Math.round(rate * 100) + '%' + (rate < 1 && eta > 800 ? ' · فاضل حوالي ' + fmtT(eta) : ''));
      }, function(){ return st.cancel; });
      var outW = st.w * scale, outH = st.h * scale;
      afterC.width = outW; afterC.height = outH;
      var actx = afterC.getContext('2d');
      actx.imageSmoothingEnabled = true; actx.imageSmoothingQuality = 'high';
      actx.drawImage(big, 0, 0, big.width, big.height, 0, 0, outW, outH);
      st.outW = outW; st.outH = outH; st.scale = scale;
      if (sharpenChk.checked) unsharp(afterC, 0.25);
      renderCompare();
      var secs = ((performance.now() - t0) / 1000).toFixed(1);
      setProgress(1, 'خلصت في ' + secs + ' ثانية');
      await makeDownloads();
      result.classList.add('show');
      result.scrollIntoView({behavior:'smooth', block:'start'});
      show('ok', autoNote + 'النتيجة: ' + outW + ' × ' + outH + ' بكسل (كانت ' + st.w + ' × ' + st.h + '). الموديل: ' + eng.label + ' على ' + (ep === 'webgpu' ? 'كرت الشاشة' : 'المعالج') + '.');
    } catch(err) {
      if (String((err && err.message) || err) === 'cancelled') {
        bar.classList.remove('show');
        show('warn', 'وقفت التكبير. الصورة زي ما هي، جرّب تاني لما تحب.');
      } else {
        console.error(err);
        var msg = String((err && err.message) || err);
        if (/memory|allocation|range|offset|Array buffer/i.test(msg)) {
          show('err', 'الجهاز ماقدرش يكمل الصورة دي (الذاكرة قربت تخلص). جرّب ٢× بدل ٤×.');
        } else {
          show('err', 'حصلت مشكلة وأنا بكبّر: ' + msg.slice(0, 180));
        }
        bar.classList.remove('show');
      }
    } finally {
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
      engNote.innerHTML = (st.engine === 'best')
        ? 'أعلى جودة: موديل Real-ESRGAN x4plus — بيحافظ على تفاصيل البشرة والشعر. تحميله ٦٧ ميجا أول مرة' + (HAS_GPU ? '، وبيسرّع بكرت الشاشة.' : '، وعلى الجهاز ده هيشتغل بالمعالج فهيكون بطيء.')
        : 'أسرع: موديل أخف (٤.٨ ميجا) وبيشتغل على أي جهاز، بس ناعم أكتر على تفاصيل الوش.';
    }
  }
  paintEngines();
  picker.addEventListener('change', function(e){ acceptFile(e.target.files && e.target.files[0]); });
  ['dragenter','dragover'].forEach(function(ev){ drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.add('hot'); }); });
  ['dragleave','drop'].forEach(function(ev){ drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.remove('hot'); }); });
  drop.addEventListener('drop', function(e){ var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; acceptFile(f); });
  seg.addEventListener('click', function(e){
    var b = e.target.closest('button[data-scale]'); if (!b) return;
    st.scale = parseInt(b.dataset.scale, 10);
    Array.prototype.forEach.call(seg.querySelectorAll('button'), function(x){ x.classList.toggle('on', x === b); });
    result.classList.remove('show'); ready();
  });
  if (engSeg) engSeg.addEventListener('click', function(e){
    var b = e.target.closest('button[data-eng]'); if (!b) return;
    st.engine = b.dataset.eng;
    paintEngines();
    result.classList.remove('show'); ready();
  });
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
