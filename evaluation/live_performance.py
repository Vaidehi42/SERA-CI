"""
Live Socket.IO performance evaluation for SERA·CI.

This is an evaluation tool, not part of the production runtime. It signs in,
opens real Socket.IO connections, sends 4-second 16 kHz mono WAV windows at the
same 2-second cadence the browser uses, and measures end-to-end latency from
sending `audio_window` to receiving the matching `window_result`.

Examples (run from the project root with the server already running):
  python evaluation/live_performance.py --url http://127.0.0.1:5055 \
    --user perf --password '...' --scenario baseline --windows 30
  python evaluation/live_performance.py --url http://127.0.0.1:5055 \
    --user perf --password '...' --scenario sustained --duration 300 \
    --server-pid 12345 --json evaluation/live_performance_results.json
  python evaluation/live_performance.py --url http://127.0.0.1:5055 \
    --user perf --password '...' --scenario concurrent --clients 3 \
    --duration 120 --server-pid 12345 --json evaluation/live_performance_results.json
  python evaluation/live_performance.py ... --scenario all --json ...

Requires `websocket-client` for the websocket transport (`pip install
websocket-client`). `--audio` can point at a 16-bit WAV clip; otherwise a
synthetic voiced test tone is used. The browser normally sends microphone audio
in overlapping 4 s windows every 2 s; this script can precompute real speech
windows from a clip when available.
"""
import argparse
import ctypes
import datetime
import io
import json
import math
import os
import statistics
import sys
import threading
import time
import wave

import numpy as np
import requests
import socketio

SAMPLE_RATE = 16000
WINDOW_SECONDS = 4.0
HOP_SECONDS = 2.0


# --------------------------------------------------------------- audio ----
def _read_wav(path):
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("Only 16-bit PCM WAV clips are supported for --audio.")
        channels = w.getnchannels()
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        n_out = int(round(len(samples) * SAMPLE_RATE / rate))
        x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)
    return samples


def _encode_wav(samples):
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def _synthetic_voiced(seconds=8.0):
    """Voiced, non-silent test signal (harmonics + amplitude modulation)."""
    t = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    base = 140.0 + 25.0 * np.sin(2 * np.pi * 3.0 * t)
    phase = 2 * np.pi * np.cumsum(base) / SAMPLE_RATE
    signal = (0.28 * np.sin(phase) + 0.14 * np.sin(2 * phase) + 0.07 * np.sin(3 * phase))
    envelope = 0.65 + 0.35 * np.sin(2 * np.pi * 2.5 * t) ** 2
    return (signal * envelope).astype(np.float32)


def build_windows(audio_path):
    """Return a cycle of 4 s WAV windows AND raw sample arrays for voiced check."""
    if audio_path:
        if not os.path.isfile(audio_path):
            raise FileNotFoundError("Audio clip not found: %s" % audio_path)
        samples = _read_wav(audio_path)
    else:
        samples = _synthetic_voiced()
    win = int(WINDOW_SECONDS * SAMPLE_RATE)
    hop = int(HOP_SECONDS * SAMPLE_RATE)
    if len(samples) < win:
        reps = int(math.ceil(win / max(1, len(samples))))
        samples = np.tile(samples, reps)
    segments = []
    start = 0
    while start + win <= len(samples):
        segments.append(samples[start:start + win])
        start += hop
    if not segments:
        segments = [samples[:win]]
    wavs = [_encode_wav(seg) for seg in segments]
    return wavs, segments


# ----------------------------------------------------- process monitoring ----
class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def read_process(pid):
    """Return RSS, private commit (Windows), CPU seconds for pid, or None on error."""
    if pid is None:
        return None
    if os.name == "nt":
        try:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            PROCESS_VM_READ = 0x0010
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ,
                                          False, int(pid))
            if not handle:
                return None
            try:
                pmc = _PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
                if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                    return None
                creation, exit_, kernel, user = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
                if not kernel32.GetProcessTimes(handle, ctypes.byref(creation),
                                                ctypes.byref(exit_), ctypes.byref(kernel),
                                                ctypes.byref(user)):
                    return None
                def ft(v):
                    return ((v.dwHighDateTime << 32) | v.dwLowDateTime) / 1e7
                return {
                    "rssMb": round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1),
                    "privateMb": round(pmc.PagefileUsage / (1024.0 * 1024.0), 1),
                    "cpuSeconds": round(ft(kernel) + ft(user), 3),
                }
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return None
    try:
        with open("/proc/%d/stat" % int(pid), encoding="utf-8") as f:
            fields = f.read().split()
        ticks = (int(fields[13]) + int(fields[14])) / float(os.sysconf("SC_CLK_TCK"))
        rss_kb = 0
        with open("/proc/%d/status" % int(pid), encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    break
        return {"rssMb": round(rss_kb / 1024.0, 1), "cpuSeconds": round(ticks, 3)}
    except Exception:
        return None


class ProcessMonitor(threading.Thread):
    def __init__(self, pid, sample_every=5.0):
        super().__init__(daemon=True)
        self.pid = pid
        self.sample_every = sample_every
        self._stop_event = threading.Event()
        self.samples = []
        self._lock = threading.Lock()

    def sample_now(self, label=""):
        stats = read_process(self.pid)
        if stats is None:
            return None
        row = {"t": round(time.monotonic(), 3), **stats}
        if label:
            row["label"] = label
        with self._lock:
            self.samples.append(row)
        return row

    def run(self):
        while not self._stop_event.wait(self.sample_every):
            self.sample_now()

    def stop(self):
        self._stop_event.set()
        self.join(timeout=2)

    def summary(self, wall_seconds):
        with self._lock:
            rows = list(self.samples)
        if not rows:
            return {"available": False}
        rss = [r["rssMb"] for r in rows]
        cpu = [r["cpuSeconds"] for r in rows]
        out = {
            "available": True,
            "samples": len(rows),
            "startRssMb": rss[0],
            "endRssMb": rss[-1],
            "peakRssMb": max(rss),
            "rssDeltaMb": round(rss[-1] - rss[0], 1),
            "peakRssDeltaMb": round(max(rss) - rss[0], 1),
            "cpuSecondsStart": cpu[0],
            "cpuSecondsEnd": cpu[-1],
            "cpuSecondsDelta": round(cpu[-1] - cpu[0], 3),
            "avgCpuPctOneCore": round((cpu[-1] - cpu[0]) / max(wall_seconds, 0.001) * 100.0, 1),
        }
        if all("privateMb" in r for r in rows):
            priv = [r["privateMb"] for r in rows]
            out.update({
                "startPrivateMb": priv[0],
                "endPrivateMb": priv[-1],
                "peakPrivateMb": max(priv),
                "privateDeltaMb": round(priv[-1] - priv[0], 1),
                "peakPrivateDeltaMb": round(max(priv) - priv[0], 1),
            })
        return out


# ----------------------------------------------------------- statistics ----
def percentile(sorted_values, p):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * p / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def latency_stats(values):
    if not values:
        return {"count": 0}
    vals = sorted(float(v) for v in values)
    return {
        "count": len(vals),
        "minMs": round(vals[0], 1),
        "medianMs": round(statistics.median(vals), 1),
        "meanMs": round(statistics.mean(vals), 1),
        "p90Ms": round(percentile(vals, 90), 1),
        "p95Ms": round(percentile(vals, 95), 1),
        "p99Ms": round(percentile(vals, 99), 1),
        "maxMs": round(vals[-1], 1),
        "stdevMs": round(statistics.stdev(vals), 1) if len(vals) > 1 else 0.0,
    }


def trend_stats(records):
    """Median first 20% vs last 20%, and a simple least-squares slope (ms/min)."""
    rows = sorted(records, key=lambda r: r["sentElapsedS"])
    if len(rows) < 4:
        return {"available": False}
    n = max(1, len(rows) // 5)
    first = latency_stats([r["latencyMs"] for r in rows[:n]])["medianMs"]
    last = latency_stats([r["latencyMs"] for r in rows[-n:]])["medianMs"]
    xs = np.array([r["sentElapsedS"] / 60.0 for r in rows])
    ys = np.array([r["latencyMs"] for r in rows])
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(rows) > 1 and np.ptp(xs) > 0 else 0.0
    return {
        "available": True,
        "firstQuintileMedianMs": first,
        "lastQuintileMedianMs": last,
        "deltaMs": round(last - first, 1),
        "slopeMsPerMinute": round(slope, 2),
    }


def buckets_stats(records, seconds=30.0):
    if not records:
        return []
    max_t = max(r["sentElapsedS"] for r in records)
    out = []
    start = 0.0
    while start <= max_t:
        rows = [r for r in records
                if start <= r["sentElapsedS"] < start + seconds]
        if rows:
            st = latency_stats([r["latencyMs"] for r in rows])
            st["windowStartS"] = round(start, 1)
            st["windowEndS"] = round(start + seconds, 1)
            out.append(st)
        start += seconds
    return out


# ------------------------------------------------------------- socket ----
class BenchClient:
    def __init__(self, url, username, password, wavs, label="client", timeout_s=30.0):
        self.url = url.rstrip("/")
        self.username = username
        self.password = password
        self.wavs = wavs
        self.label = label
        self.timeout_s = timeout_s
        self.http = requests.Session()
        self.sock = None
        self.ready = threading.Event()
        self.connected = False
        self.pending = {}
        self.records = []
        self.errors = []
        self.lock = threading.Lock()
        self.done_cond = threading.Condition(self.lock)
        self.transport = None

    def register(self):
        self.sock = socketio.Client(http_session=self.http, reconnection=False)
        self.sock.on("ready", self._on_ready)
        self.sock.on("window_result", self._on_result)
        self.sock.on("window_error", self._on_error)
        self.sock.on("connect_error", self._on_connect_error)

    def login(self):
        r = self.http.post(self.url + "/api/login", json={
            "username": self.username, "password": self.password}, timeout=15)
        if r.status_code != 200:
            raise RuntimeError("Login failed (%s): %s" % (r.status_code, r.text[:200]))

    def connect(self, transport="websocket"):
        self.register()
        self.sock.connect(self.url, transports=[transport],
                          wait_timeout=self.timeout_s)
        if not self.ready.wait(self.timeout_s):
            raise RuntimeError("Socket connected but no 'ready' event arrived.")
        self.connected = True
        try:
            self.transport = self.sock.transport()
        except Exception:
            self.transport = transport

    def _on_ready(self, data):
        self.ready.set()

    def _on_result(self, data):
        now = time.perf_counter()
        seq = data.get("seq") if isinstance(data, dict) else None
        with self.done_cond:
            sent = self.pending.pop(seq, None)
            if sent is None:
                return
            rec = {
                "client": self.label,
                "seq": seq,
                "sentElapsedS": round(sent["sentElapsedS"], 3),
                "latencyMs": round((now - sent["sentPerf"]) * 1000.0, 2),
                "serverMs": data.get("latencyMs"),
                "skipped": bool(data.get("skipped")),
                "urgency": data.get("urgency"),
            }
            self.records.append(rec)
            self.done_cond.notify_all()

    def _on_error(self, data):
        with self.done_cond:
            self.errors.append(data)
            seq = data.get("seq") if isinstance(data, dict) else None
            if seq is not None:
                self.pending.pop(seq, None)
            self.done_cond.notify_all()

    def _on_connect_error(self, data):
        self.errors.append({"connect_error": str(data)})
        self.ready.set()  # unblock connect error path

    def emit_window(self, seq, elapsed):
        wav = self.wavs[(seq - 1) % len(self.wavs)]
        with self.done_cond:
            self.pending[seq] = {"sentPerf": time.perf_counter(), "sentElapsedS": elapsed}
        self.sock.emit("audio_window", {"seq": seq, "wav": wav})

    def pending_count(self):
        with self.lock:
            return len(self.pending)

    def wait_until_done(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        with self.done_cond:
            while self.pending and time.monotonic() < deadline:
                self.done_cond.wait(min(1.0, max(0.0, deadline - time.monotonic())))
            return len(self.pending)

    def close(self):
        try:
            if self.sock:
                self.sock.disconnect()
        except Exception:
            pass
        try:
            self.http.close()
        except Exception:
            pass


def make_client(url, username, password, wavs, label, transport="websocket"):
    c = BenchClient(url, username, password, wavs, label=label)
    c.login()
    c.connect(transport=transport)
    return c


def run_warmup(args, wavs):
    c = BenchClient(args.url, args.user, args.password, wavs, label="warmup")
    try:
        c.login()
        c.connect(transport=args.transport)
        c.emit_window(1, 0.0)
        remaining = c.wait_until_done(60.0)
        if remaining:
            return {"ok": False, "error": "No warm-up result within 60 s"}
        if not c.records:
            return {"ok": False, "error": "No warm-up result", "socketErrors": c.errors}
        rec = c.records[0]
        return {"ok": True, "firstWindowLatencyMs": rec["latencyMs"],
                "serverMs": rec["serverMs"], "skipped": rec["skipped"],
                "transport": c.transport}
    finally:
        c.close()


def run_paced(args, wavs, clients_n, windows_per_client=None, duration_s=None,
              scenario_name=""):
    interval = args.interval
    if windows_per_client is None:
        windows_per_client = max(1, int(duration_s // interval))
    clients = []
    for i in range(clients_n):
        label = "s%d" % (i + 1) if clients_n > 1 else "single"
        clients.append(make_client(args.url, args.user, args.password, wavs, label,
                                   transport=args.transport))
    transports = sorted({c.transport for c in clients})

    monitor = None
    if args.server_pid:
        monitor = ProcessMonitor(args.server_pid, sample_every=args.sample_every)
        monitor.sample_now("before")
    started_wall = time.monotonic()
    t0 = time.perf_counter() + 0.5
    max_pending = {c.label: 0 for c in clients}
    sent_counts = {c.label: 0 for c in clients}
    pending_lock = threading.Lock()
    send_errors = []
    sender_threads = []
    abort_event = threading.Event()
    abort_reason = [None]

    def memory_guard():
        while not abort_event.is_set():
            if abort_event.wait(1.0):
                break
            stats = read_process(args.server_pid)
            if stats and stats.get("privateMb", 0) > args.max_private_mb:
                abort_reason[0] = (
                    "Stopped early: server private memory reached %.0f MB "
                    "(limit %d MB)." % (stats["privateMb"], args.max_private_mb))
                abort_event.set()

    def sender(client):
        seq = 0
        try:
            while seq < windows_per_client and not abort_event.is_set():
                target = t0 + seq * interval
                sleep = target - time.perf_counter()
                if sleep > 0:
                    # wake periodically so a memory abort is noticed promptly
                    end_sleep = time.perf_counter() + sleep
                    while not abort_event.is_set():
                        remaining = end_sleep - time.perf_counter()
                        if remaining <= 0:
                            break
                        time.sleep(min(remaining, 0.2))
                if abort_event.is_set():
                    break
                elapsed = time.perf_counter() - t0
                seq += 1
                client.emit_window(seq, elapsed)
                with pending_lock:
                    sent_counts[client.label] = seq
                    pc = client.pending_count()
                    if pc > max_pending[client.label]:
                        max_pending[client.label] = pc
        except Exception as e:  # noqa: BLE001
            send_errors.append({"client": client.label, "error": str(e)})

    guard = None
    if args.max_private_mb and args.server_pid:
        guard = threading.Thread(target=memory_guard, daemon=True)
        guard.start()
    if monitor:
        monitor.start()
    for c in clients:
        th = threading.Thread(target=sender, args=(c,), daemon=True)
        sender_threads.append(th)
        th.start()
    for th in sender_threads:
        th.join()
    abort_event.set()
    # Wait for all outstanding results; allow ample time for queued windows.
    timeout = max(30.0, interval * 3 + args.interval * windows_per_client * 0.5)
    leftovers = {}
    for c in clients:
        leftovers[c.label] = c.wait_until_done(timeout)
    wall = time.monotonic() - started_wall
    if monitor:
        monitor.sample_now("after")
        monitor.stop()

    all_records = [r for c in clients for r in c.records]
    all_errors = [e for c in clients for e in c.errors] + send_errors
    per_client = {}
    for c in clients:
        st = latency_stats([r["latencyMs"] for r in c.records])
        st["trend"] = trend_stats(c.records)
        st["pendingAtEnd"] = leftovers.get(c.label, 0)
        st["maxPending"] = max_pending.get(c.label, 0)
        st["sent"] = sent_counts.get(c.label, 0)
        st["socketErrors"] = c.errors
        st["times"] = [r["sentElapsedS"] for r in c.records]
        st["latencies"] = [r["latencyMs"] for r in c.records]
        st["serverMs"] = [r["serverMs"] for r in c.records if r["serverMs"] is not None]
        per_client[c.label] = st

    summary = {
        "scenario": scenario_name or ("concurrent" if clients_n > 1 else "single"),
        "clients": clients_n,
        "windowsPerClient": windows_per_client,
        "sentWindowsPerClient": sent_counts,
        "totalWindowsSent": sum(sent_counts.values()),
        "totalWindowsReceived": len(all_records),
        "intervalSeconds": interval,
        "requestedDurationSeconds": round(windows_per_client * interval, 1),
        "wallSeconds": round(wall, 2),
        "transports": transports,
        "combined": latency_stats([r["latencyMs"] for r in all_records]),
        "serverLatency": latency_stats(
            [r["serverMs"] for r in all_records if r["serverMs"] is not None]),
        "skippedSilence": sum(1 for r in all_records if r["skipped"]),
        "errors": all_errors,
        "abortedReason": abort_reason[0],
        "outstandingAtEnd": sum(leftovers.values()),
        "maxPending": max_pending,
        "perClient": per_client,
        "trend": trend_stats(all_records),
        "buckets30s": buckets_stats(all_records, 30.0),
    }
    if monitor:
        summary["process"] = monitor.summary(wall)
        summary["process"]["samples"] = monitor.samples
    else:
        summary["process"] = {"available": False}
    for c in clients:
        c.close()

    # Cleanup wait: make sure disconnects have been processed before next scenario.
    time.sleep(1.0)
    if args.server_pid:
        after = read_process(args.server_pid)
        if after:
            summary["processAfterDisconnect"] = after
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SERA·CI live Socket.IO latency benchmark")
    p.add_argument("--url", default="http://127.0.0.1:5055")
    p.add_argument("--user", default="perf")
    p.add_argument("--password", default=os.environ.get("SERA_BENCH_PASSWORD", ""))
    p.add_argument("--audio", default=None,
                   help="16-bit WAV speech clip; default is a synthetic voiced test tone")
    p.add_argument("--scenario", choices=["baseline", "sustained", "concurrent", "all"],
                   default="baseline")
    p.add_argument("--windows", type=int, default=30,
                   help="baseline windows per client (default 30 = 60 s at 2 s cadence)")
    p.add_argument("--duration", type=float, default=None,
                   help="sustained/concurrent duration in seconds (overrides --windows)")
    p.add_argument("--clients", type=int, default=3,
                   help="simultaneous Socket.IO clients for --scenario concurrent/all")
    p.add_argument("--interval", type=float, default=HOP_SECONDS,
                   help="seconds between windows per client (default 2.0, matching the UI)")
    p.add_argument("--server-pid", type=int, default=None,
                   help="server PID for RSS/CPU sampling (use the listening process on Windows)")
    p.add_argument("--sample-every", type=float, default=5.0)
    p.add_argument("--max-private-mb", type=int, default=0,
                   help="safety guard: stop sending if server private memory exceeds this "
                        "many MB (0 = no guard)")
    p.add_argument("--transport", choices=["websocket", "polling"], default="websocket")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--json", default=None, help="write full JSON results to this path")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.password:
        print("Error: provide --password or SERA_BENCH_PASSWORD.", file=sys.stderr)
        return 2
    wavs, segments = build_windows(args.audio)
    voiced = []
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
    import audio_utils  # noqa: E402
    for seg in segments:
        voiced.append(not audio_utils.is_silent(seg))
    result = {
        "generatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "url": args.url,
            "transport": args.transport,
            "audio": os.path.abspath(args.audio) if args.audio else "synthetic",
            "windowSeconds": WINDOW_SECONDS,
            "hopSeconds": HOP_SECONDS,
            "audioSegments": len(segments),
            "allSegmentsVoiced": all(voiced),
            "voicedSegments": sum(1 for v in voiced if v),
        },
        "warmup": None,
        "scenarios": {},
    }
    if not args.no_warmup:
        try:
            result["warmup"] = run_warmup(args, wavs)
        except Exception as e:  # noqa: BLE001
            result["warmup"] = {"ok": False, "error": str(e)}
        print("Warm-up:", json.dumps(result["warmup"]))

    def do(scenario, fn):
        print("Running %s ..." % scenario, flush=True)
        try:
            data = fn()
        except Exception as e:  # noqa: BLE001
            data = {"scenario": scenario, "error": str(e)}
        result["scenarios"][scenario] = data
        print(scenario, "->", json.dumps({
            k: v for k, v in data.items()
            if k in ("error", "combined", "totalWindowsSent", "totalWindowsReceived",
                     "wallSeconds", "outstandingAtEnd", "errors", "abortedReason")
        }), flush=True)
        if "process" in data and data["process"].get("available"):
            print("  server process:", json.dumps({
                k: v for k, v in data["process"].items() if k != "samples"}))
        for label, pc in (data.get("perClient") or {}).items():
            if isinstance(pc, dict) and "medianMs" in pc:
                print("  %s: n=%s median=%.1fms p95=%.1fms max=%.1fms pendingEnd=%s" % (
                    label, pc.get("count"), pc.get("medianMs", 0), pc.get("p95Ms", 0),
                    pc.get("maxMs", 0), pc.get("pendingAtEnd")), flush=True)

    if args.scenario in ("baseline", "all"):
        do("baseline", lambda: run_paced(
            args, wavs, 1, windows_per_client=args.windows,
            scenario_name="baseline"))
    if args.scenario in ("sustained", "all"):
        dur = args.duration if args.duration is not None else 300.0
        do("sustained", lambda: run_paced(
            args, wavs, 1, duration_s=dur, scenario_name="sustained"))
    if args.scenario in ("concurrent", "all"):
        dur = args.duration if args.duration is not None else 120.0
        do("concurrent", lambda: run_paced(
            args, wavs, args.clients, duration_s=dur, scenario_name="concurrent"))

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print("Wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
