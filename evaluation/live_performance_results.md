# Live analysis performance evaluation

Generated on 2026-12-27 from the runs saved in `evaluation/live_performance_results.json`.
Script: `evaluation/live_performance.py`; diagnostic launcher: `evaluation/perf_server.py`.
Model: `iic/emotion2vec_plus_base` (via FunASR, CPU; CUDA was unavailable).

> **Short version:** one live session works at about **0.7 s** end-to-end latency and stays there for a 5-minute diagnostic run. Two concurrent sessions were still usable (combined median 0.86 s, max 1.55 s). **Three sessions saturated the single inference lock** (combined median 1.8–2.4 s, max 3.2–4.5 s), so live analysis queues and lags behind the 2 s window cadence.
>
> There is also a **serious memory problem in the current default server**: Flask-SocketIO's default `async_handlers=True` spawns a new handler thread for every `audio_window` event, and private committed memory grew by roughly **55 MB per window** (about 1.6 GB per minute at one window every 2 s). A safety guard stopped the default 5-minute run at 97 s / 49 windows with ~4.5 GB private memory. A diagnostic run with `async_handlers=False` (not applied to the app) completed all 150 windows over 5 minutes with stable memory and latency. Details and options are below.

## 1. What was measured

- **Server:** isolated evaluation server on `http://127.0.0.1:5055` with a temporary SQLite database, so the normal `data/sera.sqlite3` was not touched. Model preloaded.
- **Client:** Python `python-socketio` client over WebSocket (not HTTP polling), logged in through the normal login endpoint, sending the same **4 s, 16 kHz, mono, 16-bit WAV windows every 2 s** that `frontend/static/live.js` sends, and measuring from `emit("audio_window")` to receipt of the matching `window_result`.
- **Audio:** four overlapping windows cut from `evaluation/data/vaani_hindi/vaani_147_neutral.wav` (all four segments voiced), looped for the duration of each run. No silence-skipped windows and no socket errors occurred in any run.
- **Latency definitions:**
  - **Client end-to-end** (`combined`): wall-clock time from sending a window to receiving its result, including network/socket and any server queueing.
  - **Server-reported** (`serverLatency`): the existing `latencyMs` field emitted by the server, measured from handler entry to emit. With `async_handlers=False`, time spent waiting for the per-connection reader thread to read the next event is **not** included, so client end-to-end is the number that reflects what an officer would experience.
- **Memory/CPU:** sampled every 5 s from the listening Python process on Windows. **RSS** is the working set; **private** is committed private/pagefile memory (`PagefileUsage`), which is the number that matters for commit charge. CPU is reported as average percentage of one logical core (values above 100% mean multiple cores were used).
- **Warm-up:** each script invocation sends one extra window before measurement; it is excluded from the statistics.
- **Host:** Windows 11 Home Single Language 10.0.26300, Intel Core Ultra 5 225H (14 cores / 14 logical processors), 16 GB RAM. The machine was under background memory pressure during testing: system commit limit was ~28.6 GB and committed memory was often ~25–28 GB, leaving little headroom. Python 3.11.9, Flask 3.1.3, Flask-SocketIO 5.7.3, python-socketio 5.20.0, python-engineio 4.15.3, torch 2.15.0, funasr 1.4.29, numpy 2.2.6.

### Runs performed

| Run | Server variant | Clients | Requested | Windows received | Notes |
|---|---|---:|---:|---:|---|
| Baseline | Current code (`async_handlers=True`) | 1 | 30 windows / 60 s | 30/30 | Normal single-session measurement |
| Sustained | Current code | 1 | 150 windows / 300 s | 49/49 | **Stopped early** at 97.25 s by the 4.5 GB private-memory safety guard |
| Concurrent 2 | Current code | 2 | 40 s | 40/40 | 20 windows per client |
| Concurrent 3 | Current code | 3 | 30 s | 45/45 | 15 windows per client |
| Sustained diagnostic | `perf_server.py --single-thread-handlers` (`async_handlers=False`) | 1 | 150 windows / 300 s | 150/150 | Complete 5-minute run |
| Concurrent 3 diagnostic | `async_handlers=False` | 3 | 60 s | 90/90 | 30 windows per client |

### Headline results

| Run | Client latency: min / median / p95 / max (ms) | Server-reported median (ms) | Private MB start → end (delta) | Avg CPU (% of 1 core) |
|---|---|---:|---:|---:|
| Baseline | 615.9 / **690.7** / 741.7 / 751.6 | 680.0 | 2551.6 → 4212.3 (**+1660.7**) | 153.4% |
| Sustained (stopped early) | 407.7 / **717.8** / 796.2 / 815.1 | 708.0 | 1775.7 → 4489.6 (**+2713.9**) | 155.1% |
| Concurrent 2 | 562.7 / **861.9** / 1533.5 / 1553.6 | 845.5 | 1774.7 → 3993.2 (**+2218.5**) | 304.0% |
| Concurrent 3 | 703.4 / **1830.6** / 2986.3 / 3168.0 | 1817.0 | 1756.9 → 4335.4 (**+2578.5**) | 444.9% |
| Sustained diagnostic (5 min) | 537.0 / **687.8** / 753.9 / 1068.1 | 679.0 | 1751.8 → 1916.4 (**+164.6**) | 157.9% |
| Concurrent 3 diagnostic | 628.9 / **2413.7** / 4027.6 / 4477.3 | 1820.5 | 1865.6 → 2123.2 (**+257.6**) | 450.8% |

## 2. Single-session latency and 5-minute stability

**Baseline (current code, 30 windows):** single-session client end-to-end latency was 615.9 ms min, 690.7 ms median, 738.1 ms p90, 741.7 ms p95, 751.6 ms max (stdev 31.6 ms). Server-reported median was 680.0 ms. The two 30 s buckets had medians of 699 ms and 690 ms, so latency was stable within this short run. That is faster than the 2 s hop, but note it is an inference-heavy CPU model: each window cost roughly 3 CPU-seconds.

**Sustained, current code:** the run was deliberately stopped after 49 windows / 97.25 s when server private memory crossed 4,500 MB. Up to that point all 49 windows succeeded with no errors or silence skips; median latency was 717.8 ms (p95 796.2 ms, max 815.1 ms). Latency was not the reason for stopping — memory was (section 3). There was a noisy upward drift in the short run (first quintile median 689.1 ms vs last quintile 742.7 ms, slope +65 ms/min); it is too short and noisy to call a latency leak, but the memory growth is unmistakable and linear with window count.

**Sustained diagnostic (`async_handlers=False`, 5 minutes, 150 windows):**

- Latency: 537.0 ms min, **687.8 ms median**, 689.5 ms mean, 732.1 ms p90, 753.9 ms p95, 770.9 ms p99, 1068.1 ms max, 47.0 ms stdev. No errors, no timeouts, no pending windows at the end.
- No upward latency trend: first-quintile median 691.5 ms vs last-quintile median 674.0 ms (delta -17.5 ms; least-squares slope -0.24 ms/min).
- 30 s bucket medians (ms): 691, 693, 697, 679, 692, 686, 700, 679, 678, 673. One isolated 1068 ms outlier occurred in the 150–180 s bucket; the bucket median stayed 686 ms. All other bucket maxima were 721–780 ms.
- Memory: private memory started at 1751.8 MB, stayed around 1829–1834 MB during the run, and finished at 1916.4 MB (+164.6 MB overall, peak 1916.4 MB). RSS peaked at 866.9 MB and was 552.8 MB at the end (pages were paged out when idle). This is bounded-looking over 5 minutes, not proof of zero leak.
- CPU: 472.5 CPU-seconds over 299.16 s = 157.9% of one core on average, or about 3.15 CPU-seconds per 4 s window.

## 3. Memory growth with the default server (important)

On the **unmodified current server**, private committed memory grew almost linearly with the number of live windows:

- Baseline: 2,551.6 → 4,212.3 MB over 30 windows / 59 s (**+1,660.7 MB**, ~55 MB/window).
- Sustained: 1,775.7 → 4,489.6 MB over 49 windows / 97 s (**+2,713.9 MB**, ~55 MB/window, ~28 MB/s at the 2 s cadence).
- Concurrent 2 and 3 runs showed the same per-window growth (~55 MB/window).

RSS (working set) can be misleading here: in the baseline it moved only 899 → 908 MB (peak 1033 MB), and in the sustained diagnostic it dropped to 553 MB at the end because pages were paged out. The **committed private memory** is what kept climbing. On this 16 GB laptop, with little free system commit, that growth is a real risk of exhausting commit/pagefile or causing the process to fail; that is why the 4.5 GB guard exists in the evaluation script. A longer default-server session was not run for safety.

**What the evidence points to:** Flask-SocketIO defaults to `async_handlers=True`, which starts a new background thread for each incoming Socket.IO event. Each `audio_window` event is a separate thread; `EmotionModel.predict` serialises the actual model call with `_infer_lock`, but the per-event handler threads are still created. A separate in-process check showed:

- Repeated `EmotionModel.predict` calls on the **main thread** kept private memory flat around **1.82 GB**.
- The same calls run one per **fresh thread** added roughly **40–60 MB of private commit per thread** (1.80 GB after the first call to ~2.19 GB after seven; memory did not return to baseline afterwards).

The exact internal owner inside PyTorch/OpenMP/FunASR/Windows is not isolated by this evaluation, but the correlation with per-event handler threads is strong. When `evaluation/perf_server.py --single-thread-handlers` sets Flask-SocketIO's `async_handlers=False`, events are handled on the connection's existing reader thread instead of spawning a new thread per window, and the 5-minute diagnostic run kept private memory around 1.75–1.92 GB with stable latency. **This is a diagnostic finding only; `backend/app.py` was not changed.**

## 4. Concurrent sessions

| Run | Clients | Combined median / p95 / max (ms) | Per-client medians (ms) | Max pending per client | Notes |
|---|---:|---|---|---|---|
| Current code | 2 | 861.9 / 1533.5 / 1553.6 | s1 1058.3, s2 861.9 | 1, 1 | No errors; CPU 304% of one core |
| Current code | 3 | 1830.6 / 2986.3 / 3168.0 | s1 1702.5, s2 2064.7, s3 2336.3 | 2, 2, 2 | 30 s; no errors; CPU 445% |
| `async_handlers=False` | 3 | 2413.7 / 4027.6 / 4477.3 | s1 1840.4, s2 2419.4, s3 3105.8 | 2, 2, 3 | 60 s; no errors; CPU 451% |

- **Two sessions** stayed below the 2 s hop on median (1.06 s worst client median) and had a 1.55 s max. That is usable but already close to the cadence; tail latency is ~1.5 s.
- **Three sessions** pushed combined median to 1.8–2.4 s and max to 3.2–4.5 s. The slowest client's median was 2.3–3.1 s. Windows arrived faster than the single model lock could finish them, so results lag by roughly one to two 2 s steps. No windows were lost or errored in these runs; they queued.
- The 60 s diagnostic 3-client run had 30 s bucket medians of 2388 ms and 2468 ms (stable, not growing further), with private memory 1865.6 → 2123.2 MB (+257.6 MB; peak 2219.4 MB). Because `async_handlers=False` handles each connection's events on its reader thread, the server's own timer starts after the event is read, which is why its median (1820.5 ms) is lower than client end-to-end (2413.7 ms); the missing time is queueing before the handler starts.
- **Why:** `EmotionModel.predict` takes `_infer_lock` around `AutoModel.generate`, so only one model inference runs at a time. Warm inference is roughly 0.66–0.75 s per 4 s window. One session uses about a third of the lock's capacity; two sessions (~1 inference/s) queue modestly; three sessions (~1.5 inferences/s) sit right at or slightly beyond the single-lock throughput and build a backlog. Each inference also uses several CPU cores internally (~3 CPU-seconds per window), so the machine is already using ~4.5 cores across 3 sessions even though model calls are serialised.

## 5. Limitations of this evaluation

- **One machine, CPU only:** Windows 11 laptop, Intel Core Ultra 5 225H, 16 GB, no usable CUDA, machine under memory pressure. Results will differ on other CPUs, Linux, or a GPU.
- **Loopback and pre-encoded WAV:** the benchmark client ran on the same machine over `127.0.0.1`, sending pre-built 4 s WAV payloads through `python-socketio`/WebSocket. It does not measure browser microphone capture, AudioWorklet resampling/encoding, real Wi-Fi/Internet latency, TLS termination, or nginx proxying.
- **One audio clip:** a single neutral Hindi Vaani clip with four overlapping windows, looped. All windows were voiced. Different speech, emotion, silence or background noise may change model time slightly; silence-skipped windows were not exercised (0 skipped in all runs).
- **Short runs:** the complete sustained diagnostic is only 5 minutes. It shows no fast memory leak or latency drift over that window, but a slow leak over hours cannot be ruled out. Default-server sustained testing stopped at 97 s due to the memory guard, and default 3-client testing was only 30 s (the 3-client diagnostic was 60 s, not 120 s).
- **No profiling root-cause proof:** the direct thread-vs-main-thread test is a strong signal, not a profiler trace. The exact allocator/thread-local owner inside PyTorch/FunASR is not identified.
- **`async_handlers=False` was not adopted:** `evaluation/perf_server.py` is an evaluation-only launcher; the production `backend/app.py` remains on Flask-SocketIO defaults. Any option below would need its own testing before being enabled in production.
- **WebSocket only:** the polling transport was not benchmarked.

## 6. Options (none applied to the app)

These are possible follow-ups, not silent fixes:

1. **Avoid one thread per event** — e.g. Flask-SocketIO `async_handlers=False` (the diagnostic above), or a fixed single-worker queue. It removes the per-window private-memory growth in the 5-minute test. Trade-off: each connection's events are serialised on its reader thread; concurrency still queues behind the model lock, and 3 clients still saw 1.8–4.5 s latency.
2. **Bound the queue and apply backpressure per session** — keep at most one in-flight window per session (drop or delay new windows while one is outstanding), or increase the client hop when busy. This prevents stale results and unbounded queueing during saturation, at the cost of missing some windows while busy.
3. **Make concurrency explicit** — a single inference worker with a bounded queue and fair scheduling across sessions, or multiple model instances / concurrent inference if memory and CPU allow. Multiple processes/instances cost another model copy each (~1.8 GB private here) and would need shared rate-limit/session handling; removing `_infer_lock` alone would not necessarily help if PyTorch is already using ~4–5 cores per call.
4. **Reduce inference cost** — smaller/faster model, shorter window or slower hop, or GPU if available. This changes accuracy or responsiveness and needs the accuracy evaluation repeated.
5. **Operational workaround only** — run one instance and restart between long sessions, or cap live session duration. This is a workaround for the memory growth, not a fix.

## 7. Reproducing

Install the evaluation-only client dependency in the venv (not required by the app):

```powershell
python -m pip install websocket-client
```

Start an isolated evaluation server (use a separate data directory, port and account so the real database is untouched). For the diagnostic variant add `--single-thread-handlers`:

```powershell
$env:SERA_DATA_DIR = "$env:TEMP\opencode\sera-perf-data"
$env:SERA_DB = "$env:TEMP\opencode\sera-perf-data\sera.sqlite3"
$env:SERA_SECRET_KEY = "perf-eval-secret-key"
$env:SERA_PORT = "5055"
$env:SERA_HOST = "127.0.0.1"
$env:SERA_PRELOAD_MODEL = "1"
$env:SERA_COOKIE_SECURE = "0"
python backend/manage.py create-user perf --name "Perf Eval" --role admin
python evaluation/perf_server.py            # or: python evaluation/perf_server.py --single-thread-handlers
```

Then, in another terminal (replace the PID with the listening Python process; on Windows `(Get-NetTCPConnection -LocalPort 5055 -State Listen).OwningProcess`):

```powershell
python evaluation\live_performance.py --url http://127.0.0.1:5055 --user perf --password "<password>" `
  --audio evaluation\data\vaani_hindi\vaani_147_neutral.wav `
  --scenario sustained --duration 300 --server-pid <PID> --max-private-mb 4500 `
  --json evaluation\live_performance_results.json
```

Use `--scenario baseline --windows 30`, `--scenario sustained --duration 300`, `--scenario concurrent --clients 2 --duration 40`, or `--scenario concurrent --clients 3 --duration 60`. The script writes per-window samples, the latency distribution (min/median/mean/p90/p95/p99/max/stdev), trend, 30 s buckets, per-client stats and process memory/CPU samples. The committed `evaluation/live_performance_results.json` is the consolidated copy of the six runs summarised above (renamed experiment keys; raw temporary runs were not committed).
