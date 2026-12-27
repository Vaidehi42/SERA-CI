"""
In-memory login rate limiting (Standard Library only, unit-testable).

Two independent sliding counters guard POST /api/login:

* per username (lower-cased): after `max_failures` failed attempts inside
  `window_seconds`, further attempts for that username are refused for
  `lockout_seconds`. A successful sign-in clears this counter.
* per client IP: after `max_ip_failures` failed attempts inside
  `window_seconds` (across any usernames), further attempts from that IP are
  refused for `lockout_seconds`. A success does NOT clear the IP counter, so
  an attacker cannot reset it by logging into their own account.

The state is per server process and resets on restart. That is acceptable
for this local prototype; a multi-process deployment would move the counters
to SQLite or Redis. No passwords or raw client data are stored here.
"""
import collections
import math
import threading
import time


class LoginRateLimiter:
    def __init__(self, max_failures=5, window_seconds=300, lockout_seconds=300,
                 max_ip_failures=20, clock=time.monotonic):
        self.max_failures = int(max_failures)
        self.window_seconds = int(window_seconds)
        self.lockout_seconds = int(lockout_seconds)
        self.max_ip_failures = int(max_ip_failures)
        self.clock = clock
        self._lock = threading.Lock()
        self._failures = {}          # key -> deque[float] of failure times
        self._blocked_until = {}     # key -> float

    # ------------------------------------------------------------- keys ----
    @staticmethod
    def user_key(username):
        return "user:" + (username or "").strip().lower()[:64]

    @staticmethod
    def ip_key(ip):
        return "ip:" + (ip or "unknown")[:64]

    def _prune(self, key, now):
        dq = self._failures.get(key)
        if not dq:
            return
        cutoff = now - self.window_seconds
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if not dq:
            self._failures.pop(key, None)

    # ------------------------------------------------------------- public ---
    def retry_after(self, username, ip):
        """Seconds until the next attempt is allowed (0 = allowed now)."""
        with self._lock:
            now = self.clock()
            wait = 0.0
            for key in (self.user_key(username), self.ip_key(ip)):
                until = self._blocked_until.get(key, 0.0)
                if until > now:
                    wait = max(wait, until - now)
                elif until:
                    self._blocked_until.pop(key, None)
            return int(math.ceil(wait)) if wait > 0 else 0

    def record_failure(self, username, ip):
        """Record one failed sign-in and start a lockout if a limit is reached."""
        with self._lock:
            now = self.clock()
            for key, limit in ((self.user_key(username), self.max_failures),
                               (self.ip_key(ip), self.max_ip_failures)):
                if limit <= 0:
                    continue
                self._prune(key, now)
                dq = self._failures.setdefault(key, collections.deque())
                dq.append(now)
                if len(dq) >= limit:
                    # Full lockout from now; failures start clean afterwards.
                    self._blocked_until[key] = now + self.lockout_seconds
                    self._failures.pop(key, None)

    def record_success(self, username, ip):
        """Clear the per-username failures after a valid sign-in (IP history stays)."""
        with self._lock:
            self._failures.pop(self.user_key(username), None)
            self._blocked_until.pop(self.user_key(username), None)
