/* Soundbox PWA client: SSE + autoplay unlock + FIFO audio queue.
   XSS safety: ALL external data rendered via textContent/createElement —
   never innerHTML. */
"use strict";

(function () {
  var els = {
    conn: document.getElementById("conn-state"),
    banner: document.getElementById("banner"),
    unlock: document.getElementById("btn-unlock"),
    history: document.getElementById("history"),
    queueLen: document.getElementById("queue-len"),
    vol: document.getElementById("vol"),
    simBank: document.getElementById("sim-bank"),
    simText: document.getElementById("sim-text"),
    simForce: document.getElementById("sim-force"),
    simResult: document.getElementById("sim-result"),
    btnSend: document.getElementById("btn-send"),
    asrFile: document.getElementById("asr-file"),
    btnAsr: document.getElementById("btn-asr"),
    asrResult: document.getElementById("asr-result"),
    srvInfo: document.getElementById("srv-info"),
  };

  var audioCtx = null;
  var primedAudio = null;
  var unlocked = false;
  var playQueue = [];      // FIFO of {speech, audioUrl}
  var playing = false;
  var engineLpc = true;
  var settings = {};
  ["voice", "rate", "pitch_scale"].forEach(function (key) {
    var input = document.getElementById(key);
    var saved = localStorage.getItem("soundbox." + key);
    if (saved) input.value = saved;
    function update() {
      settings[key] = key === "voice" ? input.value : Number(input.value);
      if (key !== "voice") input.nextElementSibling.textContent = settings[key].toFixed(1) + "×";
      localStorage.setItem("soundbox." + key, input.value);
    }
    input.addEventListener("input", update);
    update();
  });
  function voiceUrl(text) {
    return "/api/tts?" + new URLSearchParams(Object.assign({text: text}, settings));
  }
  document.getElementById("preview").onclick = function () {
    speakLpc(voiceUrl("Đã nhận 120.000 đồng")).catch(function () {
      alert("Không phát được giọng đã chọn. Kiểm tra bộ giọng trên máy chủ.");
    });
  };

  var SIM_PRESETS = {
    VCB: "VCB: +1,500,000 VND. GD: 2412 NGUOI GUI CHUYEN TIEN. SD: 12,000,000 VND",
    MB: "MBBank: Tai khoan 0021000xxx|GD: +520000 VND|Noi dung: THANH TOAN HOA DON|So du: 3,000,000 VND",
    TCB: "Techcombank: tai khoan 1903xxxx vua +50000 VND luc 12:30. So du: 1,000,000 VND",
    ACB: "ACB - TK 1234567 GD:+350000VND ND CHUYEN TIEN. SD:2,500,000VND",
    BIDV: "BIDV: +2,000,000 VND. TK 5678xxx. ND: TRA LUONG. SD: 8,000,000 VND",
    TPBank: "TPBank: +120000đ ND GUI TIEN. SD: 900,000đ",
    VPBank: "VPBank tai khoan 123456789 vua nhan +78000 VND. SD 2,200,000 VND",
    MoMo: "MoMo: Bạn nhận được 100,000đ từ Nguyễn Văn A. Ví: 500,000đ",
    ZaloPay: "ZaloPay: +250,000đ. Nguoi gui: Tran B. So du: 1,100,000đ",
    GENERIC: "Nhận được 99,000 VND chuyển khoản, nội dung TIP",
  };

  function showBanner(msg) {
    els.banner.textContent = msg;
    els.banner.classList.remove("hidden");
  }
  function hideBanner() {
    els.banner.classList.add("hidden");
  }

  function initAudio() {
    try {
      var AC = window.AudioContext || window.webkitAudioContext;
      if (AC && !audioCtx) audioCtx = new AC();
    } catch (e) { audioCtx = null; }
    if (!primedAudio) {
      primedAudio = new Audio();
      primedAudio.preload = "none";
    }
  }

  /* Unlock inside the click handler: resume AudioContext + prime <audio> with
     a silent 0 dB buffer so later SSE-triggered plays are allowed. */
  els.unlock.addEventListener("click", function () {
    initAudio();
    var p1 = Promise.resolve();
    if (audioCtx && audioCtx.state === "suspended") p1 = audioCtx.resume();
    // tiny silent buffer to satisfy iOS/Android gesture requirement
    if (audioCtx) {
      try {
        var buf = audioCtx.createBuffer(1, 1, 22050);
        var src = audioCtx.createBufferSource();
        src.buffer = buf;
        src.connect(audioCtx.destination);
        src.start(0);
      } catch (e) { /* non-fatal */ }
    }
    var p2 = Promise.resolve();
    try {
      primedAudio.src = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";
      p2 = primedAudio.play().then(function () { return primedAudio.pause(); });
    } catch (e) { /* non-fatal */ }
    Promise.all([p1, p2]).then(function () {
      unlocked = true;
      els.unlock.textContent = "Đã bật loa ✓";
      els.unlock.disabled = true;
      hideBanner();
      drainQueue();
    }).catch(function () {
      showBanner("Trình duyệt chặn âm thanh — hãy chạm lại nút Bật loa.");
    });
  });

  function vol() {
    var v = parseInt(els.vol.value, 10);
    if (Number.isNaN(v)) v = 90;  // 0 stays 0 (|| 90 would have clobbered it)
    return v / 100;
  }

  function speakLpc(url) {
    return new Promise(function (resolve, reject) {
      var a = new Audio(url);
      a.volume = vol();
      a.onended = resolve;
      a.onerror = reject;
      a.play().catch(reject);
    });
  }

  function speakWebSpeech(text) {
    return new Promise(function (resolve, reject) {
      if (!("speechSynthesis" in window)) { reject(new Error("no speechSynthesis")); return; }
      var u = new SpeechSynthesisUtterance(text);
      u.lang = "vi-VN";
      u.volume = vol();
      u.onend = resolve;
      u.onerror = reject;
      speechSynthesis.speak(u);
    });
  }

  function drainQueue() {
    if (playing || playQueue.length === 0) return;
    playing = true;
    updateQueueLen();
    var item = playQueue.shift();
    var p;
    if (engineLpc && item.audioUrl) {
      p = speakLpc(item.audioUrl);
    } else if (!engineLpc && item.speech) {
      p = speakWebSpeech(item.speech);
    } else if (item.audioUrl) {
      p = speakLpc(item.audioUrl);
    } else {
      p = speakWebSpeech(item.speech);
    }
    p.then(function () { playing = false; drainQueue(); })
      .catch(function (err) {
        playing = false;
        showBanner("Không phát được âm thanh (" + (err && err.name ? err.name : "error") + ") — chạm nút Bật loa rồi thử lại.");
        updateQueueLen();
      });
  }

  function enqueue(item) {
    playQueue.push(item);  // FIFO: 2 giao dịch liên tiếp -> phát lần lượt
    updateQueueLen();
    drainQueue();
  }

  function updateQueueLen() {
    els.queueLen.textContent = "Queue: " + playQueue.length + (playing ? " (đang phát)" : "");
  }

  function fmtAmount(v) {
    return v == null ? "?" : v.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  }

  /* textContent-only rendering (XSS-safe) */
  function addHistory(ev) {
    var li = document.createElement("li");
    if (ev.direction === "out") li.className = "out";
    var amt = document.createElement("div");
    amt.className = "amt";
    amt.textContent = (ev.direction === "out" ? "-" : "+") + fmtAmount(ev.amount_vnd) + " đ";
    var meta = document.createElement("div");
    meta.className = "meta";
    var hhmm = new Date().toLocaleTimeString("vi-VN");
    meta.textContent = (ev.bank || "generic") + " • " + hhmm + " • " + (ev.content || "");
    li.appendChild(amt);
    li.appendChild(meta);
    els.history.insertBefore(li, els.history.firstChild);
    while (els.history.children.length > 30) {
      els.history.removeChild(els.history.lastChild);
    }
  }

  function connectSSE() {
    var es = new EventSource("/api/events");
    es.onopen = function () {
      els.conn.classList.remove("off");
      els.conn.classList.add("on");
      hideBanner();
    };
    es.onerror = function () {
      els.conn.classList.remove("on");
      els.conn.classList.add("off");
    };
    es.addEventListener("transfer", function (msg) {
      var ev;
      try { ev = JSON.parse(msg.data).data; } catch (e) { return; }
      addHistory(ev);
      enqueue({ speech: ev.speech_text, audioUrl: Object.keys(settings).every(function (k) { return settings[k] === ev[k]; }) ? ev.audio_url : voiceUrl(ev.speech_text) });
    });
  }

  /* simulator */
  Object.keys(SIM_PRESETS).forEach(function (k) {
    var opt = document.createElement("option");
    opt.value = k;
    opt.textContent = k;
    els.simBank.appendChild(opt);
  });
  els.simBank.addEventListener("change", function () {
    els.simText.value = SIM_PRESETS[els.simBank.value];
  });
  els.simText.value = SIM_PRESETS.VCB;

  els.btnSend.addEventListener("click", function () {
    var body = {
      text: els.simText.value,
      source: "sim-" + els.simBank.value,
      force: els.simForce.checked,
      announce_outgoing: false,
    };
    fetch("/api/notify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.assign(body, settings)),
    }).then(function (r) { return r.json(); }).then(function (j) {
      els.simResult.textContent = JSON.stringify(j, null, 1);
    }).catch(function (e) {
      els.simResult.textContent = "Lỗi: " + e;
    });
  });

  els.btnAsr.addEventListener("click", function () {
    var f = els.asrFile.files && els.asrFile.files[0];
    if (!f) { els.asrResult.textContent = "Chưa chọn file .wav"; return; }
    if (f.size > 5 * 1024 * 1024) { els.asrResult.textContent = "File > 5 MB"; return; }
    var fd = new FormData();
    fd.append("file", f);
    els.btnAsr.disabled = true;
    fetch("/api/asr", { method: "POST", body: fd })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        els.asrResult.textContent = JSON.stringify(j, null, 1);
        els.btnAsr.disabled = false;
      })
      .catch(function (e) {
        els.asrResult.textContent = "Lỗi: " + e;
        els.btnAsr.disabled = false;
      });
  });

  Array.prototype.forEach.call(document.querySelectorAll("input[name=engine]"), function (r) {
    r.addEventListener("change", function () { engineLpc = (r.value === "lpc"); });
  });

  fetch("/api/info").then(function (r) { return r.json(); }).then(function (j) {
    els.srvInfo.textContent = "Server: " + j.url + " | TTS: " + (j.tts_source || "?") + " | ASR: " + j.asr_mode;
  }).catch(function () {
    els.srvInfo.textContent = "Không lấy được /api/info";
  });

  connectSSE();

  // register the offline app-shell service worker (no-op on insecure contexts)
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(function (e) {
      console.info("serviceWorker not registered:", e && e.message);
    });
  }
})();
