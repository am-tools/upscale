/* Service worker for the upscaler.
   Two jobs:
   1. Add the COOP/COEP headers GitHub Pages does not send, so the ONNX runtime can use
      SharedArrayBuffer and multi-threaded WASM.
   2. Keep the models in Cache Storage under STABLE logical keys, so a model is downloaded
      once per device and an app update never invalidates it.

   RULES - do not break these, they are what makes the model download once only:
   - CACHE name stays 'upscale-assets-v1'. Bumping it throws away every cached model.
   - Model cache keys are MODEL_KEYS below ('model/x4plus-v1'). Keep the key when the app
     changes; only change the -v1 suffix if the model FILE itself changes.
   - Never call caches.delete() on activate. */
var CACHE = 'upscale-assets-v1';
var LOG = 'upscale-log';
var KEY_BASE = 'https://upscale-cache.local/';
var MODEL_KEYS = {
  'model/x4plus-v1': [
    'https://huggingface.co/thisismert/real-esrgan-onnx/resolve/main/onnx/RealESRGAN_x4plus.onnx',
    'https://huggingface.co/vikasghodke/real-esrgan-onnx/resolve/main/onnx/RealESRGAN_x4plus.onnx'
  ],
  'model/x4v3-v1': [
    'https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx',
    'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx'
  ]
};
var CORE = [
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.js',
  'https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx'
];

function modelKeyFor(url){
  for (var k in MODEL_KEYS) { if (MODEL_KEYS[k].indexOf(url) >= 0) return KEY_BASE + k; }
  return null;
}
function isCdn(u){ return /^https:\/\/(cdn\.jsdelivr\.net|unpkg\.com)\//.test(u); }

function log(entry){
  try {
    caches.open(LOG).then(async function(c){
      var r = await c.match(KEY_BASE + 'log');
      var arr = r ? await r.json() : [];
      arr.push(entry);
      if (arr.length > 40) arr = arr.slice(-40);
      await c.put(KEY_BASE + 'log', new Response(JSON.stringify(arr), { headers: { 'Content-Type': 'application/json' } }));
    });
  } catch (e) {}
}

function withHeaders(base){
  if (!base || base.status === 0) return base;
  var h = new Headers(base.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'credentialless');
  h.set('Cross-Origin-Resource-Policy', 'cross-origin');
  return new Response(base.body, { status: base.status, statusText: base.statusText, headers: h });
}

self.addEventListener('install', function(){ self.skipWaiting(); });

self.addEventListener('activate', function(e){
  e.waitUntil((async function(){
    var c = await caches.open(CACHE);
    await Promise.all(CORE.map(async function(u){
      try {
        var key = modelKeyFor(u) || u;
        var hit = await c.match(key);
        if (!hit) { var legacy = await c.match(u); if (legacy) { await c.put(key, legacy.clone()); log({ t: Date.now(), what: 'precache-migrate', key: key }); return; } }
        if (hit) { log({ t: Date.now(), what: 'precache-hit', key: key }); return; }
        var r = await fetch(u, { mode: 'cors', credentials: 'omit' });
        if (r && r.ok) { await c.put(key, r.clone()); log({ t: Date.now(), what: 'precache-fetch', key: key, size: Number(r.headers.get('content-length') || 0) }); }
      } catch (err) {}
    }));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', function(event){
  var req = event.request;
  if (req.method !== 'GET') return;
  event.respondWith((async function(){
    var t0 = Date.now();
    var mkey = modelKeyFor(req.url);
    if (mkey) {
      var c = await caches.open(CACHE);
      var hit = await c.match(mkey);
      if (!hit) {
        var legacy = await c.match(req.url);
        if (legacy) { await c.put(mkey, legacy.clone()); hit = legacy; log({ t: Date.now(), what: 'model-migrate', key: mkey }); }
      }
      if (hit) { log({ t: Date.now(), what: 'model-hit', key: mkey, ms: Date.now() - t0 }); return withHeaders(hit); }
      try {
        var r = await fetch(req);
        if (r && r.ok) { await c.put(mkey, r.clone()); log({ t: Date.now(), what: 'model-fetch', key: mkey, size: Number(r.headers.get('content-length') || 0), ms: Date.now() - t0 }); }
        return withHeaders(r);
      } catch (e) { return new Response('offline', { status: 503 }); }
    }
    var base = null;
    // same-origin model files (the face models) are cached like the CDN ones: their names change when they do
    if (isCdn(req.url) || /^https:\/\/huggingface\.co\//.test(req.url) || /\/models\/[^\/?]+\.onnx(\.part\d)?(\?|$)/.test(req.url)) {
      var c2 = await caches.open(CACHE);
      var h2 = await c2.match(req.url);
      if (h2) { base = h2; }
      else {
        try { var r2 = await fetch(req); if (r2 && r2.ok) { try { await c2.put(req.url, r2.clone()); } catch (e) {} } base = r2; } catch (e) { base = null; }
      }
    } else {
      try { base = await fetch(req); } catch (e) { base = null; }
    }
    if (!base) return new Response('offline', { status: 503, headers: { 'Content-Type': 'text/plain' } });
    return withHeaders(base);
  })());
});
