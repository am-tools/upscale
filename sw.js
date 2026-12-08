/* Adds the cross-origin isolation headers GitHub Pages does not send, so the
   ONNX runtime can use SharedArrayBuffer and run multi-threaded WASM. */
self.addEventListener('install', function(){ self.skipWaiting(); });
self.addEventListener('activate', function(e){ e.waitUntil(self.clients.claim()); });
self.addEventListener('fetch', function(event){
  var req = event.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  event.respondWith((async function(){
    try {
      var r = await fetch(req);
      if (!r || r.status === 0) return r;
      var h = new Headers(r.headers);
      h.set('Cross-Origin-Opener-Policy', 'same-origin');
      h.set('Cross-Origin-Embedder-Policy', 'credentialless');
      h.set('Cross-Origin-Resource-Policy', 'cross-origin');
      return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
    } catch (err) {
      return new Response('offline', { status: 503, headers: { 'Content-Type': 'text/plain' } });
    }
  })());
});
