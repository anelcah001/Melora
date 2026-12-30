// Disable the previous shell cache while the media preview is being stabilized.
self.addEventListener("install", event => { self.skipWaiting(); });
self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(key => key.startsWith("melora-shell-")).map(key => caches.delete(key)));
    await self.clients.claim();
  })());
});
// Let the browser handle media and API requests directly; do not cache uploads or playback.