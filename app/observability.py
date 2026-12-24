"""observability.py — structured JSON logging, Prometheus metrics, audit log.

No new dependencies: logging is stdlib, metrics render Prometheus text
exposition format by hand, audit log is JSONL. All three are safe to run
in the slim deploy image.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from app.config import get_settings

log = logging.getLogger("prism")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ("event", "session_id", "collection", "duration_ms",
                    "status", "path", "method"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


_configured = False


def configure_logging() -> None:
    global _configured
    if _configured:
        return
    cfg = get_settings()
    handler = logging.StreamHandler(sys.stdout)
    if cfg.log_format == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    root = logging.getLogger("prism")
    root.handlers = [handler]
    root.setLevel(getattr(logging, cfg.log_level.upper(), logging.INFO))
    root.propagate = False
    _configured = True


def log_event(event: str, msg: str = "", level: int = logging.INFO, **fields: Any) -> None:
    configure_logging()
    log.log(level, msg or event, extra={"event": event, **fields})


# ── Prometheus metrics ───────────────────────────────────────────────────────

class Metrics:
    """Tiny thread-safe registry: counters + latency histogram buckets."""

    BUCKETS_MS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple], float] = defaultdict(float)
        self._hist: dict[tuple[str, tuple], dict] = {}
        self._gauges: dict[str, float] = {}

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        with self._lock:
            self._counters[(name, tuple(sorted(labels.items())))] += value

    def observe_ms(self, name: str, ms: float, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            h = self._hist.setdefault(key, {"buckets": [0] * len(self.BUCKETS_MS),
                                            "sum": 0.0, "count": 0})
            for i, bound in enumerate(self.BUCKETS_MS):
                if ms <= bound:
                    h["buckets"][i] += 1
            h["sum"] += ms
            h["count"] += 1

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = value

    @staticmethod
    def _labels(pairs: tuple) -> str:
        if not pairs:
            return ""
        inner = ",".join(f'{k}="{str(v).replace(chr(34), chr(39))}"' for k, v in pairs)
        return "{" + inner + "}"

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            counters = dict(self._counters)
            hist = {k: {"buckets": list(v["buckets"]), "sum": v["sum"],
                        "count": v["count"]} for k, v in self._hist.items()}
            gauges = dict(self._gauges)
        seen: set[str] = set()
        for (name, labels), value in sorted(counters.items()):
            if name not in seen:
                lines += [f"# HELP {name} prism counter", f"# TYPE {name} counter"]
                seen.add(name)
            lines.append(f"{name}{self._labels(labels)} {value:g}")
        for name, value in sorted(gauges.items()):
            lines += [f"# HELP {name} prism gauge", f"# TYPE {name} gauge",
                      f"{name} {value:g}"]
        for (name, labels), h in sorted(hist.items()):
            if name not in seen:
                lines += [f"# HELP {name} prism latency histogram (ms)",
                          f"# TYPE {name} histogram"]
                seen.add(name)
            for bound, count in zip(self.BUCKETS_MS, h["buckets"]):
                lab = self._labels(labels + (("le", str(bound)),))
                lines.append(f"{name}_bucket{lab} {count}")
            lab_inf = self._labels(labels + (("le", "+Inf"),))
            lines.append(f"{name}_bucket{lab_inf} {h['count']}")
            lines.append(f"{name}_sum{self._labels(labels)} {h['sum']:.3f}")
            lines.append(f"{name}_count{self._labels(labels)} {h['count']}")
        return "\n".join(lines) + "\n"


_metrics: Optional[Metrics] = None


def get_metrics() -> Metrics:
    global _metrics
    if _metrics is None:
        _metrics = Metrics()
    return _metrics


# ── Privacy-safe audit log (opt-in) ──────────────────────────────────────────

class AuditLog:
    """Append-only JSONL of who asked what, without storing raw text.

    Records timestamp, hashed session id, collection, query hash + length,
    answer version and citation count. Raw query text only when
    AUDIT_LOG_TEXT=true (explicit operator choice, e.g. regulated support).
    """

    def __init__(self, path: str | None = None, enabled: bool | None = None,
                 include_text: bool | None = None) -> None:
        cfg = get_settings()
        self.enabled = cfg.audit_log_enabled if enabled is None else enabled
        self.include_text = cfg.audit_log_text if include_text is None else include_text
        self._path = Path(path or cfg.audit_log_path)
        self._lock = threading.Lock()

    @staticmethod
    def _hash(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()[:16]

    def record_query(self, *, session_id: str, collection: str, query: str,
                     answer_version: int = 0, citations: int = 0,
                     transport: str = "") -> None:
        if not self.enabled:
            return
        entry: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "event": "query",
            "session": self._hash(session_id),
            "collection": collection,
            "query_hash": self._hash(query.strip().lower()),
            "query_len": len(query),
            "answer_version": answer_version,
            "citations": citations,
            "transport": transport,
        }
        if self.include_text:
            entry["query"] = query
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def tail(self, limit: int = 100) -> list[dict]:
        if not self._path.exists():
            return []
        lines = self._path.read_text(encoding="utf-8").splitlines()[-limit:]
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out


_audit: Optional[AuditLog] = None


def get_audit_log() -> AuditLog:
    global _audit
    if _audit is None:
        _audit = AuditLog()
    return _audit
