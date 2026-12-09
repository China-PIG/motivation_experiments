"""MaaS Chat Completions transport with run-wide limits and a response journal."""

from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import os
import sqlite3
import threading
import time
from urllib.parse import urlsplit

from .storage import BudgetStop, digest, save, seeded


ROLES = ("task_agent", "experience_writer", "reflection")


class APIError(RuntimeError):
    pass


class RejectedSeed(APIError):
    pass


def settings(overrides):
    base = os.getenv("MAAS_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    key = os.getenv("MAAS_API_KEY") or os.getenv("OPENAI_API_KEY")
    model = os.getenv("MAAS_MODEL") or os.getenv("MEMORY_MODEL")
    models = {role: overrides.get(role, model) for role in ROLES}
    if not (base and key and all(models.values())):
        raise ValueError("Set the MaaS endpoint and key via MAAS_* or their legacy aliases, "
                         "and specify each role's model via api.models or MAAS_MODEL")
    url = urlsplit(base)
    if (url.scheme != "https" or not url.hostname or url.username or url.password
            or url.query or url.fragment or url.hostname in {"localhost", "127.0.0.1", "::1"}):
        raise ValueError("Supply the server's HTTPS MaaS base URL without credentials, query or fragment")
    return base.rstrip("/"), key, models


def retry_after(headers):
    value = headers.get("retry-after")
    if value is None:
        return 0
    try:
        return max(0, float(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 0


class MaaS:
    def __init__(self, root, connection, config, budget, client=None, sleep=None):
        base, self.key, self.models = connection
        self.config = config
        self.budget = budget
        self.sleep = sleep or budget.stopped.wait
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=base, api_key=self.key, max_retries=0,
                            timeout=config["timeout_seconds"])
        self.client = client
        self.db = root / "api_checkpoint.sqlite"
        self.root = root
        self.slots = threading.BoundedSemaphore(config["concurrency"])
        self.lock = threading.Lock()
        self.retry_until = 0
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS completions (
                    slot TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, content TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY, role TEXT, status TEXT, duration REAL,
                    input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER
                );
                UPDATE requests SET status = 'interrupted' WHERE status = 'pending';
            """)
            self.request_count = db.execute("SELECT count(*) FROM requests").fetchone()[0]

    def redacted(self, content):
        return content.replace(self.key, "[REDACTED]")

    def scope(self, prefix, role, pair_seed=None):
        index = 0

        def ask(prompt, max_tokens=800, system=None, temperature=0):
            nonlocal index
            index += 1
            seed = None if pair_seed is None else seeded(pair_seed, index)
            return self.ask(f"{prefix}/{index}", role, prompt, max_tokens, system, temperature, seed)

        return ask

    def temperature_for(self, default):
        configured = self.config.get("temperature")
        return default if configured is None else configured

    def ask(self, slot, role, prompt, max_tokens, system=None, temperature=0, seed=None, validate=None):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        params = dict(model=self.models[role], messages=messages, max_tokens=max_tokens,
                      temperature=self.temperature_for(temperature))
        if seed is not None and self.config.get("seed") != "off":
            params["seed"] = seed
        thinking = self.config.get("thinking")
        if thinking is not None:
            params["extra_body"] = {"thinking": thinking}
        fingerprint = digest(params)
        with closing(sqlite3.connect(self.db)) as db:
            cached = db.execute("SELECT fingerprint, content FROM completions WHERE slot=?", (slot,)).fetchone()
        if cached:
            if cached[0] != fingerprint:
                raise APIError(f"Checkpoint prompt or model settings changed at {slot}")
            return cached[1]
        for attempt in range(self.config["max_retries"] + 1):
            status, headers, content, seed_rejected = self.request(slot, role, params, fingerprint, attempt, validate)
            if content is not None:
                return content
            if seed_rejected:
                raise RejectedSeed("The configured endpoint rejected the seed parameter")
            if attempt == self.config["max_retries"] or status not in {
                "408", "429", "500", "502", "503", "504", "connection", "timeout", "empty_content",
            }:
                raise APIError(f"MaaS {role} request failed ({status}) at {slot}")
            delay = max(2 ** attempt, retry_after(headers))
            self.budget.require(delay)
            if status != "429":
                self.sleep(delay)
        raise AssertionError("Unreachable retry state")

    def request(self, slot, role, params, fingerprint, attempt, validate):
        with self.slots:
            while True:
                with self.lock:
                    delay = self.retry_until - time.monotonic()
                    if delay <= 0:
                        self.budget.require()
                        cap = self.config.get("max_requests")
                        if cap is not None and self.request_count >= cap:
                            raise BudgetStop("MaaS request cap reached")
                        with closing(sqlite3.connect(self.db)) as db, db:
                            request_id = db.execute("INSERT INTO requests(role,status) VALUES (?,?)",
                                                    (role, "pending")).lastrowid
                        self.request_count += 1
                        break
                self.budget.require(delay)
                self.sleep(delay)
            self.budget.flush()
            duration_start = time.monotonic()
            headers, content, usage, seed_rejected = {}, None, None, False
            try:
                timeout = min(self.config["timeout_seconds"], self.budget.remaining() - self.budget.reserve())
                if timeout <= 0:
                    raise BudgetStop("Wall-time budget reached the reporting reserve")
                response = self.client.chat.completions.create(**params, timeout=timeout)
                usage = getattr(response, "usage", None)
                message = response.choices[0].message.content if response.choices else None
                if message and message.strip():
                    content = self.redacted(message.strip())
                status = "ok" if content else "empty_content"
                if content and validate is not None and not validate(content):
                    status, content = "invalid_action", None
            except BudgetStop:
                raise
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                status = str(status_code) if status_code else {
                    "APITimeoutError": "timeout", "APIConnectionError": "connection",
                    "TimeoutError": "timeout", "ConnectionError": "connection",
                }.get(type(exc).__name__, "client_error")
                headers = getattr(getattr(exc, "response", None), "headers", {})
                seed_rejected = (
                    "seed" in params and status in {"400", "422"} and "seed" in str(exc).lower()
                )
                if status == "429":
                    with self.lock:
                        endpoint_delay = max(2 ** attempt, retry_after(headers))
                        self.retry_until = max(self.retry_until, time.monotonic() + endpoint_delay)
            duration = time.monotonic() - duration_start
            counts = tuple(getattr(usage, field, None)
                           for field in ("prompt_tokens", "completion_tokens", "total_tokens"))
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE requests SET status=?,duration=?,input_tokens=?,output_tokens=?,"
                           "total_tokens=? WHERE id=?", (status, duration, *counts, request_id))
                if content:
                    db.execute("INSERT INTO completions VALUES (?,?,?)", (slot, fingerprint, content))
            return status, headers, content, seed_rejected

    def usage(self):
        report = {}
        with closing(sqlite3.connect(self.db)) as db:
            for role in ROLES:
                statuses = dict(db.execute("SELECT status,count(*) FROM requests WHERE role=? GROUP BY status",
                                           (role,)))
                latency, n, inp, out, total, missing = db.execute(
                    "SELECT sum(duration),count(duration),sum(input_tokens),sum(output_tokens),"
                    "sum(total_tokens),count(*)-count(total_tokens) FROM requests WHERE role=?",
                    (role,)).fetchone()
                price = self.config.get("prices_per_million", {}).get(role)
                reported_cost = ((inp or 0) * price["input"] + (out or 0) * price["output"]) / 1e6 if price else None
                report[role] = {
                    "model": self.models[role], "requests": sum(statuses.values()), "statuses": statuses,
                    "request_seconds": latency or 0, "mean_request_seconds": latency / n if n else None,
                    "input_tokens": inp, "output_tokens": out, "total_tokens": total,
                    "missing_usage_requests": missing, "estimated_cost_from_reported_tokens": reported_cost,
                    "cost_currency": self.config.get("cost_currency") if price else None,
                }
        save(self.root / "api_usage.json", report)
        return report
