/*
 * Live analysis + recording client.
 *
 * One microphone stream (AudioWorklet) feeds two things:
 *  - live analysis: the last WINDOW_S seconds as a 16 kHz mono WAV every HOP_S
 *    seconds over Socket.IO;
 *  - the full recording: kept in this tab's memory only, and turned into a WAV
 *    Blob when Stop is pressed so "Analyse recording" can send it to /analyse.
 *
 * Pause drops audio (it is not re-included after Resume). Nothing is saved.
 */
(function () {
  'use strict';
  const $ = (s) => document.querySelector(s);
  const TARGET_SR = 16000;
  const MAX_WINDOW_SECONDS = 15;   // safety capacity for the live ring buffer
  const MIN_RECORD_S = 1.0;        // matches backend MIN_AUDIO_S
  const MAX_RECORD_S = 600;        // matches backend MAX_AUDIO_S
  const BLOCK_SAMPLES = TARGET_SR * 5;

  let WINDOW_S = 4, HOP_S = 2;

  let socket = null, ctx = null, node = null, stream = null, source = null, sink = null;
  let running = false, starting = false, paused = false;
  let seq = 0;
  let sendTimer = null, uiTimer = null, rafId = null;
  const sentAt = {};

  // Live ring buffer containing the most recent 16 kHz samples.
  const liveRing = new Float32Array(TARGET_SR * MAX_WINDOW_SECONDS);
  let liveWrite = 0, liveCount = 0;

  // Full recording, stored in memory only as 5-second float32 blocks.
  let recBlocks = [];
  let recCur = new Float32Array(BLOCK_SAMPLES);
  let recPos = 0, totalSamples = 0;

  // Live waveform bars (one RMS value per ~50 ms).
  let waveBars = [], waveSumSq = 0, waveSamples = 0;
  let canvas = null, cctx = null;

  function setRecStatus(msg) { const el = $('#rec-status'); if (el) el.textContent = msg; }
  function setLiveStatus(msg) { const el = $('#live-status'); if (el) el.textContent = msg; }
  function showRecError(msg) {
    const box = $('#rec-error'); if (!box) return;
    const sp = box.querySelector('span'); if (sp) sp.textContent = msg;
    box.hidden = false;
  }
  function fmtTime(s) {
    const t = Math.max(0, Math.floor(s || 0));
    return String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(t % 60).padStart(2, '0');
  }

  function ensureSocket() {
    if (socket) return socket;
    if (!window.io) { setLiveStatus('Live analysis library failed to load.'); return null; }
    socket = io({ transports: ['websocket', 'polling'] });
    socket.on('ready', (c) => {
      if (c && c.windowSeconds) WINDOW_S = c.windowSeconds;
      if (c && c.hopSeconds) HOP_S = c.hopSeconds;
      if (running) {
        if (sendTimer) clearInterval(sendTimer);
        sendTimer = setInterval(sendWindow, HOP_S * 1000);
      }
    });
    socket.on('connect_error', () => setLiveStatus('Live analysis unavailable. Check that the server is running and you are signed in.'));
    socket.on('disconnect', () => { if (running) setLiveStatus('Live analysis disconnected; recording continues.'); });
    socket.on('window_result', onResult);
    socket.on('keyword_result', onKeywordResult);
    socket.on('window_error', (e) => setLiveStatus('Window error: ' + e.error));
    return socket;
  }

  /* linear-average downsample to 16 kHz */
  function downsample(input, inRate) {
    if (inRate === TARGET_SR) return input;
    const ratio = inRate / TARGET_SR;
    const out = new Float32Array(Math.floor(input.length / ratio));
    for (let i = 0; i < out.length; i++) {
      const a = Math.floor(i * ratio), b = Math.min(input.length, Math.floor((i + 1) * ratio));
      let s = 0;
      for (let j = a; j < b; j++) s += input[j];
      out[i] = s / Math.max(1, b - a);
    }
    return out;
  }

  function encodeWav(samples) {
    const n = samples.length, view = new DataView(new ArrayBuffer(44 + n * 2));
    const w = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
    w(0, 'RIFF'); view.setUint32(4, 36 + n * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, TARGET_SR, true); view.setUint32(28, TARGET_SR * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true); w(36, 'data'); view.setUint32(40, n * 2, true);
    for (let i = 0; i < n; i++) {
      const v = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    }
    return view.buffer;
  }

  /* ------------------------------------------------------------ buffers --- */
  function resetRing() { liveWrite = 0; liveCount = 0; }

  function pushLive(ds) {
    const cap = liveRing.length;
    for (let i = 0; i < ds.length; i++) {
      liveRing[liveWrite] = ds[i];
      liveWrite = (liveWrite + 1) % cap;
      if (liveCount < cap) liveCount++;
    }
  }

  function snapshotLive() {
    const n = Math.min(liveCount, Math.round(TARGET_SR * WINDOW_S));
    const out = new Float32Array(n);
    const cap = liveRing.length;
    const start = (liveWrite - n + cap) % cap;
    for (let i = 0; i < n; i++) out[i] = liveRing[(start + i) % cap];
    return out;
  }

  function resetRecording() {
    recBlocks = [];
    recCur = new Float32Array(BLOCK_SAMPLES);
    recPos = 0;
    totalSamples = 0;
  }

  function appendRecording(ds) {
    let i = 0;
    while (i < ds.length) {
      const take = Math.min(ds.length - i, BLOCK_SAMPLES - recPos);
      recCur.set(ds.subarray(i, i + take), recPos);
      recPos += take; i += take; totalSamples += take;
      if (recPos === BLOCK_SAMPLES) {
        recBlocks.push(recCur);
        recCur = new Float32Array(BLOCK_SAMPLES);
        recPos = 0;
      }
    }
  }

  function takeRecording() {
    const out = new Float32Array(totalSamples);
    let off = 0;
    for (const b of recBlocks) { out.set(b, off); off += b.length; }
    if (recPos > 0) out.set(recCur.subarray(0, recPos), off);
    return out;
  }

  /* ----------------------------------------------------------- waveform --- */
  function pushWave(ds) {
    for (let i = 0; i < ds.length; i++) {
      waveSumSq += ds[i] * ds[i];
      waveSamples++;
      if (waveSamples >= 800) {           // ~50 ms at 16 kHz
        waveBars.push(Math.sqrt(waveSumSq / waveSamples));
        waveSumSq = 0; waveSamples = 0;
        if (waveBars.length > 1000) waveBars = waveBars.slice(-1000);
      }
    }
  }

  function setupCanvas() {
    const box = $('#live-wave');
    if (!box || canvas) return;
    canvas = document.createElement('canvas');
    canvas.setAttribute('aria-hidden', 'true');
    box.appendChild(canvas);
    cctx = canvas.getContext('2d');
    resizeCanvas();
    window.addEventListener('resize', () => { resizeCanvas(); if (!running) drawWave(); });
  }

  function resizeCanvas() {
    if (!canvas || !cctx) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round((rect.width || 600) * dpr));
    canvas.width = w;
    canvas.height = Math.round(120 * dpr);
    cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function drawWave() {
    if (!canvas || !cctx) return;
    const w = canvas.clientWidth || 600, h = 120;
    cctx.clearRect(0, 0, w, h);
    const step = 5, barW = 3, maxBars = Math.max(1, Math.floor(w / step));
    const bars = waveBars.length > maxBars ? waveBars.slice(-maxBars) : waveBars;
    const mid = h / 2;
    for (let i = 0; i < bars.length; i++) {
      const lvl = Math.min(1, bars[i] * 4.5);
      const bh = Math.max(2, lvl * (h - 10));
      const x = w - (bars.length - i) * step + (step - barW) / 2;
      cctx.fillStyle = i === bars.length - 1 ? '#FF3030' : '#B51224';
      cctx.fillRect(x, mid - bh / 2, barW, bh);
    }
  }

  /* ---------------------------------------------------------- audio flow --- */
  function pushSamples(chunk) {
    if (!ctx || !running) return;          // late messages can arrive after Stop
    const ds = downsample(chunk, ctx.sampleRate);
    if (!ds.length) return;
    if (paused) return;                    // paused audio is dropped
    if (totalSamples >= TARGET_SR * MAX_RECORD_S) {
      setLiveStatus('Maximum recording length reached (10 minutes).');
      stop(false);
      return;
    }
    pushLive(ds);
    appendRecording(ds);
    pushWave(ds);
  }

  function sendWindow() {
    if (!running || paused || !socket || !socket.connected) return;
    if (liveCount < TARGET_SR * 1.0) return;   /* wait for at least 1 s */
    const my = ++seq;
    sentAt[my] = performance.now();
    socket.emit('audio_window', { seq: my, wav: encodeWav(snapshotLive()) });
  }

  function updateTimer() {
    const el = $('#timer'); if (el) el.textContent = fmtTime(totalSamples / TARGET_SR);
  }

  function updateButtons() {
    const active = running || starting;
    const bs = $('#btn-start'), bp = $('#btn-pause'), bx = $('#btn-stop');
    if (bs) bs.disabled = active;
    if (bp) {
      bp.disabled = !running;
      bp.innerHTML = paused ? '<i class="fa-solid fa-play"></i> Resume' : '<i class="fa-solid fa-pause"></i> Pause';
    }
    if (bx) bx.disabled = !running;
  }

  function cleanupAudio() {
    try { if (node) { node.port.onmessage = null; node.disconnect(); } } catch (e) { /* ignore */ }
    try { if (source) source.disconnect(); } catch (e) { /* ignore */ }
    try { if (sink) sink.disconnect(); } catch (e) { /* ignore */ }
    if (ctx) { try { ctx.close().catch(() => {}); } catch (e) { /* ignore */ } }
    if (stream) stream.getTracks().forEach((t) => t.stop());
    ctx = node = source = sink = stream = null;
  }

  /* ---------------------------------------------------------- lifecycle --- */
  async function start() {
    if (running || starting) return;
    const s = ensureSocket();
    if (!s) return;
    starting = true;
    updateButtons();
    const errBox = $('#rec-error'); if (errBox) errBox.hidden = true;

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false }
      });
      ctx = new (window.AudioContext || window.webkitAudioContext)();
      await ctx.audioWorklet.addModule('static/pcm-worklet.js');
      source = ctx.createMediaStreamSource(stream);
      node = new AudioWorkletNode(ctx, 'pcm-forwarder');
      node.port.onmessage = (e) => pushSamples(e.data);
      sink = ctx.createGain();
      sink.gain.value = 0;                   /* keep graph alive, play nothing */
      source.connect(node); node.connect(sink); sink.connect(ctx.destination);
      if (ctx.state === 'suspended') await ctx.resume();
    } catch (e) {
      cleanupAudio();
      starting = false;
      updateButtons();
      const msg = 'Live analysis could not start: ' + (e && e.message ? e.message : e);
      setRecStatus('Could not start recording');
      setLiveStatus(msg);
      showRecError(msg);
      return;
    }

    paused = false;
    seq = 0;
    for (const k in sentAt) delete sentAt[k];
    resetRecording();
    resetRing();
    waveBars = []; waveSumSq = 0; waveSamples = 0;

    running = true;
    starting = false;
    s.emit('reset');
    resetPanel();
    resizeCanvas();
    updateButtons();
    const timerEl = $('#timer'); if (timerEl) timerEl.textContent = '00:00';
    setRecStatus('Recording in progress');
    setLiveStatus('Listening… first result after about ' + HOP_S + ' seconds.');

    if (sendTimer) clearInterval(sendTimer);
    sendTimer = setInterval(sendWindow, HOP_S * 1000);
    if (uiTimer) clearInterval(uiTimer);
    uiTimer = setInterval(updateTimer, 250);
    const loop = () => {
      if (!running) return;
      drawWave();
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
  }

  function togglePause() {
    if (!running) return;
    paused = !paused;
    resetRing();                          /* don't mix pre-pause audio with the next window */
    setRecStatus(paused ? 'Paused' : 'Recording in progress');
    setLiveStatus(paused ? 'Paused.' : 'Listening…');
    updateButtons();
  }

  function stop(discard) {
    if (!running && !starting) return;
    const wasRunning = running;
    running = false;
    starting = false;
    paused = false;
    if (sendTimer) { clearInterval(sendTimer); sendTimer = null; }
    if (uiTimer) { clearInterval(uiTimer); uiTimer = null; }
    if (rafId != null) { cancelAnimationFrame(rafId); rafId = null; }
    cleanupAudio();
    updateButtons();
    if (!wasRunning || discard) {
      resetRecording(); resetRing();
      return;
    }

    const duration = totalSamples / TARGET_SR;
    const timerEl = $('#timer'); if (timerEl) timerEl.textContent = fmtTime(duration);
    if (duration >= MIN_RECORD_S) {
      const blob = new Blob([encodeWav(takeRecording())], { type: 'audio/wav' });
      resetRecording(); resetRing();
      if (window.SERA_liveRecordingReady) window.SERA_liveRecordingReady(blob, duration);
      setLiveStatus('Stopped. Full recording is ready to analyse; audio was not saved.');
    } else {
      resetRecording(); resetRing();
      setRecStatus('Stopped. Recording was shorter than 1 second, so it was not kept.');
      setLiveStatus('Stopped. Audio was discarded.');
    }
  }

  /* -------------------------------------------------------------- panel --- */
  const LVL = { High: 'rgba(255,48,48,.8)', Medium: 'rgba(250,204,21,.65)', Low: 'rgba(34,197,94,.5)' };

  function resetPanel() {
    const panel = $('#live-panel'); if (panel) panel.hidden = false;
    const tl = $('#live-timeline'); if (tl) tl.innerHTML = '';
    const set = (id, v) => { const el = $(id); if (el) el.textContent = v; };
    set('#live-urg', '–'); set('#live-score', '–'); set('#live-emo', '–');
    set('#live-latency', '–'); set('#live-distress', '–'); set('#live-keyword', '–');
    const kw = $('#live-keyword'); if (kw) kw.style.color = '';
  }

  function renderLiveKeyword(cue) {
    const el = $('#live-keyword'); if (!el) return;
    cue = cue || {};
    if (!cue.enabled) { el.textContent = 'Not assessed (disabled)'; el.style.color = ''; return; }
    if (cue.pending) { el.textContent = 'Processing...'; el.style.color = ''; return; }
    if (!cue.available) { el.textContent = 'Not assessed' + (cue.error ? ' (' + cue.error + ')' : ''); el.style.color = ''; return; }
    const terms = cue.matches && cue.matches.length ? ' [' + cue.matches.slice(0, 4).join(', ') + ']' : '';
    const transcript = cue.text ? 'Transcript: "' + cue.text.slice(0, 180) + '"' : 'empty transcript';
    el.textContent = (cue.concern ? 'Yes - distress keywords found' : 'No distress keywords found') + terms +
      ' - ' + transcript + '. Separate supplementary ASR cue; may contain transcription errors.';
    el.style.color = cue.concern ? '#FDE68A' : '';
  }

  function onKeywordResult(r) {
    if (!running || !r) return;
    renderLiveKeyword(r.keywordCue);
  }

  function onResult(r) {
    const sent = sentAt[r.seq];
    delete sentAt[r.seq];
    if (!running) return;
    const lat = sent ? Math.round(performance.now() - sent) : null;
    if (lat !== null) {
      const el = $('#live-latency');
      if (el) el.textContent = lat + ' ms round trip (server ' + r.latencyMs + ' ms)';
    }
    const box = $('#live-timeline');
    if (!box) return;
    const cell = document.createElement('div');
    cell.style.cssText = 'min-width:46px;padding:6px 8px;border-radius:8px;font-size:.75rem;text-align:center;color:#fff;';
    if (r.skipped) {
      cell.style.background = 'rgba(204,204,204,.15)'; cell.textContent = 'silent';
      setLiveStatus('Silence – window skipped.');
    } else {
      cell.style.background = LVL[r.urgency] || LVL.Low;
      cell.textContent = r.uncertain ? '?' : r.topLabel.slice(0, 3);
      cell.title = (r.uncertain ? 'uncertain' : r.topLabel) + ' ' + r.topConfidence +
        '% · urgency ' + r.urgencyScore;
      const urg = $('#live-urg'); if (urg) { urg.textContent = r.urgency; urg.style.color = r.urgency === 'High' ? '#FF3030' : ''; }
      const score = $('#live-score'); if (score) score.textContent = r.urgencyScore;
      const emo = $('#live-emo'); if (emo) emo.textContent = r.uncertain ? 'Uncertain (low confidence)' : r.topLabel + ' ' + r.topConfidence + '%';
      const dist = $('#live-distress'); if (dist) dist.textContent = r.distress + ' / 100 (combined fear + sadness, not a model class)';
      if (r.keywordCue) renderLiveKeyword(r.keywordCue);
      setLiveStatus('Updated. Indicative signals only.');
    }
    box.appendChild(cell);
    while (box.children.length > 60) box.removeChild(box.firstChild);
  }

  /* --------------------------------------------------------------- init --- */
  setupCanvas();
  updateButtons();
  const bs = $('#btn-start'), bp = $('#btn-pause'), bx = $('#btn-stop');
  if (bs) bs.addEventListener('click', start);
  if (bp) bp.addEventListener('click', togglePause);
  if (bx) bx.addEventListener('click', () => stop(false));
  window.addEventListener('beforeunload', () => stop(true));
  /* Used by the page when a session expires or the user signs out. */
  window.SERA_stopRecording = () => stop(true);
})();
