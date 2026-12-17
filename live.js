/*
 * Live analysis client.
 * Captures the microphone with an AudioWorklet, resamples to 16 kHz mono,
 * and every HOP seconds sends the last WINDOW seconds as a complete 16-bit WAV
 * over Socket.IO. Shows the emotion timeline, current urgency and delay.
 * Audio is only held in memory in this tab and is never saved.
 */
(function () {
  'use strict';
  const $ = (s) => document.querySelector(s);
  const TARGET_SR = 16000;
  let WINDOW_S = 4, HOP_S = 2;

  let socket = null, ctx = null, node = null, stream = null, source = null, sink = null;
  let buf = new Float32Array(0), carry = 0, sendTimer = null;
  let seq = 0, running = false, paused = false;
  const sentAt = {};

  function setLiveStatus(msg) { const el = $('#live-status'); if (el) el.textContent = msg; }

  function ensureSocket() {
    if (socket) return socket;
    if (!window.io) { setLiveStatus('Live analysis library failed to load.'); return null; }
    socket = io({ transports: ['websocket', 'polling'] });
    socket.on('ready', (c) => { WINDOW_S = c.windowSeconds || WINDOW_S; HOP_S = c.hopSeconds || HOP_S; });
    socket.on('connect_error', () => setLiveStatus('Cannot reach the analysis server. Is app.py running?'));
    socket.on('window_result', onResult);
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
      let s = 0; for (let j = a; j < b; j++) s += input[j];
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
    for (let i = 0; i < n; i++) { const v = Math.max(-1, Math.min(1, samples[i])); view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true); }
    return view.buffer;
  }

  function pushSamples(chunk) {
    if (paused || !ctx) return;   /* late messages can arrive after Stop */
    const ds = downsample(chunk, ctx.sampleRate);
    const merged = new Float32Array(buf.length + ds.length);
    merged.set(buf); merged.set(ds, buf.length);
    const max = TARGET_SR * WINDOW_S;
    buf = merged.length > max ? merged.subarray(merged.length - max) : merged;
  }

  function sendWindow() {
    if (!running || paused || !socket || !socket.connected) return;
    if (buf.length < TARGET_SR * 1.0) return;           /* wait for at least 1 s */
    const my = ++seq;
    sentAt[my] = performance.now();
    socket.emit('audio_window', { seq: my, wav: encodeWav(buf.slice()) });
  }

  async function start() {
    if (running) return;
    const s = ensureSocket(); if (!s) return;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
      ctx = new (window.AudioContext || window.webkitAudioContext)();
      await ctx.audioWorklet.addModule('static/pcm-worklet.js');
      source = ctx.createMediaStreamSource(stream);
      node = new AudioWorkletNode(ctx, 'pcm-forwarder');
      node.port.onmessage = (e) => pushSamples(e.data);
      sink = ctx.createGain(); sink.gain.value = 0;     /* keep graph alive, play nothing */
      source.connect(node); node.connect(sink); sink.connect(ctx.destination);
    } catch (e) { setLiveStatus('Live analysis could not start: ' + (e && e.message ? e.message : e)); return; }
    buf = new Float32Array(0); seq = 0; paused = false; running = true;
    s.emit('reset');
    resetPanel();
    setLiveStatus('Listening… first result after about ' + HOP_S + ' seconds.');
    sendTimer = setInterval(sendWindow, HOP_S * 1000);
  }

  function stop() {
    running = false; clearInterval(sendTimer);
    try { if (node) node.disconnect(); if (source) source.disconnect(); if (sink) sink.disconnect(); } catch (e) { /* ignore */ }
    if (ctx) ctx.close().catch(() => {});
    if (stream) stream.getTracks().forEach((t) => t.stop());
    ctx = node = source = sink = stream = null; buf = new Float32Array(0);
    setLiveStatus('Stopped. Audio was not saved.');
  }

  const LVL = { High: 'rgba(255,48,48,.8)', Medium: 'rgba(250,204,21,.65)', Low: 'rgba(34,197,94,.5)' };

  function resetPanel() {
    $('#live-panel').hidden = false;
    $('#live-timeline').innerHTML = '';
    $('#live-urg').textContent = '–'; $('#live-score').textContent = '–';
    $('#live-emo').textContent = '–'; $('#live-latency').textContent = '–';
    $('#live-distress').textContent = '–';
  }

  function onResult(r) {
    const lat = sentAt[r.seq] ? Math.round(performance.now() - sentAt[r.seq]) : null;
    delete sentAt[r.seq];
    if (lat !== null) $('#live-latency').textContent = lat + ' ms round trip (server ' + r.latencyMs + ' ms)';
    const box = $('#live-timeline');
    const cell = document.createElement('div');
    cell.style.cssText = 'min-width:46px;padding:6px 8px;border-radius:8px;font-size:.75rem;text-align:center;color:#fff;';
    if (r.skipped) {
      cell.style.background = 'rgba(204,204,204,.15)'; cell.textContent = 'silent';
      setLiveStatus('Silence – window skipped.');
    } else {
      cell.style.background = LVL[r.urgency] || LVL.Low;
      cell.textContent = r.uncertain ? '?' : r.topLabel.slice(0, 3);
      cell.title = (r.uncertain ? 'uncertain' : r.topLabel) + ' ' + r.topConfidence + '% · urgency ' + r.urgencyScore;
      $('#live-urg').textContent = r.urgency; $('#live-urg').style.color = r.urgency === 'High' ? '#FF3030' : '';
      $('#live-score').textContent = r.urgencyScore;
      $('#live-emo').textContent = r.uncertain ? 'Uncertain (low confidence)' : r.topLabel + ' ' + r.topConfidence + '%';
      $('#live-distress').textContent = r.distress + ' / 100 (combined fear + sadness, not a model class)';
      setLiveStatus('Updated. Indicative signal only.');
    }
    box.appendChild(cell);
    while (box.children.length > 60) box.removeChild(box.firstChild);
  }

  /* hook the existing recorder buttons */
  const bs = $('#btn-start'), bp = $('#btn-pause'), bx = $('#btn-stop');
  if (bs) bs.addEventListener('click', start);
  if (bp) bp.addEventListener('click', () => { if (running) { paused = !paused; setLiveStatus(paused ? 'Paused.' : 'Listening…'); } });
  if (bx) bx.addEventListener('click', stop);
  window.addEventListener('beforeunload', stop);
})();
