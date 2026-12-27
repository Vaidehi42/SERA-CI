"""
Evaluation-only launcher for SERA·CI performance tests.

This does not change the normal server (`backend/app.py`). By default it starts
the app exactly as usual. `--single-thread-handlers` sets Flask-SocketIO's
`async_handlers=False` before starting, so Socket.IO events are processed on the
connection's reader thread instead of spawning a new thread for every
`audio_window` event. That flag exists only to run the diagnostic experiment
described in `evaluation/live_performance_results.md`; it is NOT the default
production behaviour.

Run from the project root:
  python evaluation/perf_server.py
  python evaluation/perf_server.py --single-thread-handlers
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
                        help="diagnostic only: disable Flask-SocketIO async_handlers "
                             "(one reusable reader thread per connection)")
    args = parser.parse_args()
    if args.single_thread_handlers:
        backend.socketio.server.async_handlers = False
        backend.log.info("Performance diagnostic: Flask-SocketIO async_handlers=False")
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
