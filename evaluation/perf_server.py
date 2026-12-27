"""
Evaluation-only launcher for SERA·CI performance tests.

This starts the same app as `backend/app.py`, with the same configuration.
Production now sets Flask-SocketIO `async_handlers=False` in `backend/app.py`, so
Socket.IO events are processed on each connection's reader thread instead of
spawning a new thread for every `audio_window` event. The
`--single-thread-handlers` flag is kept as an idempotent compatibility option so
the historical diagnostic command in `evaluation/live_performance_results.md`
still works.

Run from the project root:
  python evaluation/perf_server.py
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

import config  # noqa: E402
import app as backend  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="SERA·CI performance-test server launcher")
    parser.add_argument("--single-thread-handlers", action="store_true",
                        help="compatibility no-op: production already sets "
                             "Flask-SocketIO async_handlers=False")
    args = parser.parse_args()
    if args.single_thread_handlers:
        backend.log.info("Socket.IO async_handlers is %s (production sets False)",
                         backend.socketio.server.async_handlers)
    backend.ensure_db()
    if config.PRELOAD_MODEL:
        try:
            backend.ensure_model()
        except Exception:  # noqa: BLE001
            backend.log.error("Starting without the model; /health shows the reason.")
    backend.log.info("Open http://%s:%d", config.HOST, config.PORT)
    backend.socketio.run(backend.app, host=config.HOST, port=config.PORT,
                         allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
