"""api-rate-guard: Single-file token-bucket rate limiter and HTTP guard."""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    key: str
    limit: int
    remaining: int
    retry_after_seconds: float
    reset_after_seconds: float

    def to_headers(self) -> dict[str, str]:
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Reset": str(max(1, math.ceil(self.reset_after_seconds))),
        }
        if not self.allowed:
            headers["Retry-After"] = str(max(1, math.ceil(self.retry_after_seconds)))
        return headers


@dataclass
class _BucketState:
    tokens: float
    last_refill: float


class TokenBucketRateLimiter:
    """Thread-safe token-bucket rate limiter with injectable clock for tests."""

    def __init__(
        self,
        *,
        capacity: int = 10,
        refill_rate_per_sec: float = 2.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be greater than 0")
        if refill_rate_per_sec <= 0:
            raise ValueError("refill_rate_per_sec must be greater than 0")

        self.capacity = capacity
        self.refill_rate_per_sec = refill_rate_per_sec
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: dict[str, _BucketState] = {}

    def _refill_unlocked(self, bucket: _BucketState, now: float) -> None:
        elapsed = max(0.0, now - bucket.last_refill)
        if elapsed > 0:
            refilled = elapsed * self.refill_rate_per_sec
            bucket.tokens = min(float(self.capacity), bucket.tokens + refilled)
            bucket.last_refill = now

    def check_and_consume(self, key: str, cost: float = 1.0) -> RateLimitDecision:
        """Attempt to consume `cost` tokens for `key` and return a decision."""
        if cost <= 0:
            raise ValueError("cost must be greater than 0")

        with self._lock:
            now = self._clock()
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _BucketState(tokens=float(self.capacity), last_refill=now)
                self._buckets[key] = bucket
            else:
                self._refill_unlocked(bucket, now)

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                allowed = True
                retry_after = 0.0
            else:
                allowed = False
                deficit = cost - bucket.tokens
                retry_after = deficit / self.refill_rate_per_sec

            tokens_needed_for_full = max(0.0, float(self.capacity) - bucket.tokens)
            reset_after = tokens_needed_for_full / self.refill_rate_per_sec
            remaining = int(bucket.tokens)

            return RateLimitDecision(
                allowed=allowed,
                key=key,
                limit=self.capacity,
                remaining=remaining,
                retry_after_seconds=retry_after,
                reset_after_seconds=reset_after,
            )

    def reset_key(self, key: str) -> None:
        with self._lock:
            self._buckets.pop(key, None)


def make_handler(limiter: TokenBucketRateLimiter) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP handler enforcing rate limits per client IP or X-API-Key."""

    class GuardedHandler(BaseHTTPRequestHandler):
        def _send_json(
            self,
            status_code: int,
            payload: dict[str, Any],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            api_key = self.headers.get("X-API-Key")
            client_ip = self.client_address[0] if self.client_address else "unknown"
            bucket_key = f"key:{api_key}" if api_key else f"ip:{client_ip}:{self.path}"

            decision = limiter.check_and_consume(bucket_key, cost=1.0)
            headers = decision.to_headers()

            if not decision.allowed:
                self._send_json(
                    429,
                    {
                        "error": "Too Many Requests",
                        "key": decision.key,
                        "retry_after_seconds": round(decision.retry_after_seconds, 2),
                    },
                    extra_headers=headers,
                )
                return

            self._send_json(
                200,
                {
                    "ok": True,
                    "path": self.path,
                    "key": decision.key,
                    "remaining_tokens": decision.remaining,
                },
                extra_headers=headers,
            )

        def log_message(self, format: str, *args: Any) -> None:
            return

    return GuardedHandler


def _run_self_test() -> None:
    now = [1000.0]

    def fake_clock() -> float:
        return now[0]

    limiter = TokenBucketRateLimiter(capacity=3, refill_rate_per_sec=1.0, clock=fake_clock)

    d1 = limiter.check_and_consume("client-a")
    d2 = limiter.check_and_consume("client-a")
    d3 = limiter.check_and_consume("client-a")
    d4 = limiter.check_and_consume("client-a")

    assert d1.allowed and d1.remaining == 2
    assert d2.allowed and d2.remaining == 1
    assert d3.allowed and d3.remaining == 0
    assert not d4.allowed and d4.remaining == 0
    assert d4.to_headers()["Retry-After"] == "1"

    # Advance 2 seconds -> 2 tokens refilled
    now[0] += 2.0
    d5 = limiter.check_and_consume("client-a")
    assert d5.allowed and d5.remaining == 1
    print("Self-test passed.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="api-rate-guard",
        description="Token-bucket rate limiter and demo HTTP server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument(
        "--capacity", type=int, default=5, help="Max burst tokens per key (default: 5)"
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=1.0,
        help="Refill rate in tokens per second (default: 1.0)",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run deterministic clock assertions and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        _run_self_test()
        return 0

    limiter = TokenBucketRateLimiter(
        capacity=args.capacity,
        refill_rate_per_sec=args.rate,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(limiter))
    print(
        f"Listening on http://{args.host}:{args.port} "
        f"(capacity={args.capacity}, rate={args.rate}/s). Press Ctrl+C to stop."
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())