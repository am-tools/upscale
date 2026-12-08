/* Service worker: adds the COOP/COEP headers GitHub Pages does not send (so the
   ONNX runtime can use SharedArrayBuffer and multi-threaded WASM), and keeps the
   model and the runtime in Cache Storage so a new page load does not re-download them. */
var CACHE = 'upscale-assets-v1';
var CORE = [
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.js',
  'https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx'
];
function isAsset(u){ return /^https:\/\/(cdn\.jsdelivr\.net|unpkg\.com|huggingface\.co)\//.test(u); }

self.addEventListener('install', function(){ self.skipWaiting(); });

self.addEventListener('activate', function(e){
  e.waitUntil((async function(){
    var c = await caches.open(CACHE);
    await Promise.all(CORE.map(async function(u){
      try {
        var hit = await c.match(u);
        if (hit) return;
        var r = await fetch(u, { mode: 'cors', credentials: 'omit' });
        if (r && r.ok) await c.put(u, r.clone());
      } catch (err) {}
    }));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', function(event){
  var req = event.request;
  if (req.method !== 'GET') return;
  event.respondWith((async function(){
    var base = null;
    if (isAsset(req.url)) {
      var c = await caches.open(CACHE);
      var hit = await c.match(req.url);
      if (hit) { base = hit; }
      else {
        try {
          var r = await fetch(req);
          if (r && r.ok) { try { await c.put(req.url, r.clone()); } catch (e) {} }
          base = r;
        } catch (e) { base = null; }
      }
    } else {
      try { base = await fetch(req); } catch (e) { base = null; }
    }
    if (!base) return new Response('offline', { status: 503, headers: { 'Content-Type': 'text/plain' } });
    if (base.status === 0) return base;
    var h = new Headers(base.headers);
    h.set('Cross-Origin-Opener-Policy', 'same-origin');
    h.set('Cross-Origin-Embedder-Policy', 'credentialless');
    h.set('Cross-Origin-Resource-Policy', 'cross-origin');
    return new Response(base.body, { status: base.status, statusText: base.statusText, headers: h });
  })());
});
