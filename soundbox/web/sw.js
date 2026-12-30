/* Service worker: caches ONLY the static app shell.
   NEVER caches /api/events, /api/notify, /api/tts, /api/asr (live data). */
"use strict";

var SHELL = ["/", "/styles.css", "/app.js", "/manifest.webmanifest"];

self.addEventListener("install", function (e) {
  e.waitUntil(
    caches.open("soundbox-shell-v1").then(function (c) {
      return c.addAll(SHELL);
    }).then(function () {
      return self.skipWaiting();
    })
  );
});

self.addEventListener("activate", function (e) {
  e.waitUntil(
    caches.keys().then(function (keys) {
      return Promise.all(keys.map(function (k) {
        if (k !== "soundbox-shell-v1") return caches.delete(k);
        return null;
      }));
    }).then(function () {
      return self.clients.claim();
    })
  );
});

self.addEventListener("fetch", function (e) {
  var url = new URL(e.request.url);
  if (url.pathname.startsWith("/api/")) {
    e.respondWith(fetch(e.request));  // live endpoints: always network
    return;
  }
  if (SHELL.indexOf(url.pathname) !== -1 || url.pathname === "/index.html") {
    e.respondWith(
      caches.match(url.pathname).then(function (hit) {
        return hit || fetch(e.request);
      })
    );
  }
});
