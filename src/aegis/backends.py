"""Local inference backend adapters for Mac Ollama and Xiaomi llama-server."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from aegis.provenance import format_evidence_prompt
from aegis.schemas import EvidenceCondition, Scenario


@dataclass(frozen=True)
class BackendGenerationResult:
    """Standardized generation output and hardware timing telemetry."""

    backend_id: str
    model_id: str
    provider: str
    context_length: int
    raw_text: str
    input_tokens: int
    output_tokens: int
    model_load_ms: float
    generation_ms: float
    total_ms: float
    tokens_per_second: float = 0.0
    retry_count: int = 0
    reconnect_count: int = 0
    transport_drops: int = 0
    logprobs: list[dict[str, Any]] | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)


class LocalInferenceBackend(Protocol):
    """Protocol implemented by local model workers."""

    backend_id: str
    model_id: str
    provider: str
    context_length: int

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = 20261208,
    ) -> BackendGenerationResult: ...


class MacOllamaBackend:
    """Mac Apple Silicon local Ollama backend (`http://127.0.0.1:11434`)."""

    SUPPORTED_MODELS = ("qwen3:4b-instruct-2507-q4_K_M", "qwen3:1.7b")

    def __init__(
        self,
        model_id: str = "qwen3:4b-instruct-2507-q4_K_M",
        context_length: int = 4096,
        base_url: str = "http://127.0.0.1:11434",
        backend_id: str = "mac_ollama",
        timeout_seconds: float = 180.0,
        keep_alive: str = "10m",
        capture_logprobs: bool = False,
        disable_thinking: bool = False,
    ) -> None:
        self.backend_id = backend_id
        self.model_id = model_id
        self.provider = "ollama_local"
        self.context_length = context_length
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive
        self.capture_logprobs = capture_logprobs
        self.disable_thinking = disable_thinking

    def unload(self) -> None:
        """Unload model from Ollama memory so the next call measures a cold load."""
        with httpx.Client(trust_env=False, timeout=30.0) as client:
            r = client.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model_id, "prompt": "", "keep_alive": 0},
            )
            r.raise_for_status()

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = 20261208,
    ) -> BackendGenerationResult:
        options: dict[str, Any] = {
            "num_ctx": self.context_length,
            "num_predict": max_tokens,
            "temperature": temperature,
        }
        if seed is not None:
            options["seed"] = seed

        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        if self.capture_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 2
        if self.disable_thinking:
            payload["think"] = False

        t0 = time.perf_counter()
        with httpx.Client(trust_env=False, timeout=self.timeout_seconds) as client:
            r = client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )
            if r.status_code >= 400:
                raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:400]}")
            data = r.json()
        wall_ms = (time.perf_counter() - t0) * 1000.0

        load_ms = float(data.get("load_duration", 0)) / 1e6
        eval_ms = float(data.get("eval_duration", 0)) / 1e6
        total_ms = float(data.get("total_duration", 0)) / 1e6 or wall_ms
        in_tok = int(data.get("prompt_eval_count", 0))
        out_tok = int(data.get("eval_count", 0))
        raw_text = str(data.get("message", {}).get("content", ""))
        gen_ms = eval_ms if eval_ms > 0 else wall_ms
        tok_s = (out_tok / (gen_ms / 1000.0)) if gen_ms > 0 and out_tok > 0 else 0.0
        raw_logprobs = data.get("logprobs") or data.get("message", {}).get("logprobs")
        logprobs = raw_logprobs if isinstance(raw_logprobs, list) else None

        return BackendGenerationResult(
            backend_id=self.backend_id,
            model_id=self.model_id,
            provider=self.provider,
            context_length=self.context_length,
            raw_text=raw_text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_load_ms=load_ms,
            generation_ms=gen_ms,
            total_ms=total_ms,
            tokens_per_second=round(tok_s, 3),
            logprobs=logprobs,
            telemetry={
                "tokens_per_second": round(tok_s, 3),
                "retry_count": 0,
                "reconnect_count": 0,
                "transport_drops": 0,
            },
        )


class XiaomiLlamaBackend:
    """Xiaomi Android ADB-forwarded llama-server worker backend with transport hardening."""

    def __init__(
        self,
        adb_serial: str = "3b224aff",
        local_port: int = 18080,
        remote_port: int = 8080,
        key_path: str = "/data/local/tmp/neurolux-android/worker.key",
        backend_id: str = "xiaomi_llama_server",
        timeout_seconds: float = 180.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.5,
        capture_logprobs: bool = False,
    ) -> None:
        self.backend_id = backend_id
        self.provider = "xiaomi_llamacpp_adb"
        self.adb_serial = adb_serial
        self.local_port = local_port
        self.remote_port = remote_port
        self.key_path = key_path
        self.base_url = f"http://127.0.0.1:{local_port}"
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.capture_logprobs = capture_logprobs
        self._api_key: str | None = None
        self.total_retries: int = 0
        self.total_reconnects: int = 0
        self.total_transport_drops: int = 0
        self.model_id, self.context_length = self._discover_worker_metadata()

    def _reestablish_forward_and_key(self) -> str:
        """Force re-establishment of ADB port forwarding and refresh the worker API key."""
        self._api_key = None
        return self._ensure_forward_and_key()

    def _check_health(self, key: str) -> bool:
        """Probe llama-server health endpoint over the forwarded ADB socket."""
        try:
            with httpx.Client(trust_env=False, timeout=5.0) as client:
                r = client.get(
                    f"{self.base_url}/health",
                    headers={"Authorization": f"Bearer {key}"},
                )
                if r.status_code == 404:
                    r = client.get(
                        f"{self.base_url}/v1/models",
                        headers={"Authorization": f"Bearer {key}"},
                    )
                return r.status_code < 400
        except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.TimeoutException):
            return False

    def _ensure_forward_and_key(self) -> str:
        if self._api_key is not None:
            return self._api_key
        subprocess.run(
            [
                "adb",
                "-s",
                self.adb_serial,
                "forward",
                f"tcp:{self.local_port}",
                f"tcp:{self.remote_port}",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        key = subprocess.check_output(
            ["adb", "-s", self.adb_serial, "shell", f"cat {self.key_path}"],
            text=True,
            timeout=15,
        ).strip()
        if not key:
            raise RuntimeError("Empty Xiaomi worker API key")
        self._api_key = key
        return key

    def _discover_worker_metadata(self) -> tuple[str, int]:
        key = self._ensure_forward_and_key()
        with httpx.Client(trust_env=False, timeout=15.0) as client:
            r = client.get(
                f"{self.base_url}/v1/models",
                headers={"Authorization": f"Bearer {key}"},
            )
            r.raise_for_status()
            payload = r.json()
        data = payload.get("data", [])
        if not data:
            raise RuntimeError("Xiaomi llama-server /v1/models returned no active model")
        entry = data[0]
        model_id = str(entry.get("id", "unknown"))
        n_ctx = int(entry.get("meta", {}).get("n_ctx", 2048))
        return model_id, n_ctx

    def count_tokens(self, text: str) -> int:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            key = self._ensure_forward_and_key()
            try:
                with httpx.Client(trust_env=False, timeout=30.0) as client:
                    r = client.post(
                        f"{self.base_url}/tokenize",
                        headers={"Authorization": f"Bearer {key}"},
                        json={"content": text},
                    )
                    r.raise_for_status()
                    return len(r.json().get("tokens", []))
            except (
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                httpx.TimeoutException,
                httpx.HTTPStatusError,
            ) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                self.total_transport_drops += 1
                self.total_retries += 1
                if self.backoff_base_seconds > 0:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                self._reestablish_forward_and_key()
                self.total_reconnects += 1
        assert last_exc is not None
        raise last_exc

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = 20261208,
    ) -> BackendGenerationResult:
        key = self._ensure_forward_and_key()
        if not self._check_health(key):
            self.total_transport_drops += 1
            key = self._reestablish_forward_and_key()
            self.total_reconnects += 1

        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if seed is not None:
            body["seed"] = seed
        if self.capture_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = 2

        retries = 0
        reconnects = 0
        drops = 0
        last_exc: Exception | None = None
        data: dict[str, Any] | None = None
        t0 = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(trust_env=False, timeout=self.timeout_seconds) as client:
                    r = client.post(
                        f"{self.base_url}/v1/chat/completions",
                        headers={"Authorization": f"Bearer {key}"},
                        json=body,
                    )
                    if r.status_code >= 500:
                        r.raise_for_status()
                    if r.status_code >= 400:
                        raise RuntimeError(
                            f"Xiaomi llama-server HTTP {r.status_code}: {r.text[:400]}"
                        )
                    data = r.json()
                break
            except (
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                httpx.TimeoutException,
                httpx.HTTPStatusError,
            ) as exc:
                last_exc = exc
                drops += 1
                self.total_transport_drops += 1
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Xiaomi llama-server transport failed after {retries} retries: {exc}"
                    ) from exc
                retries += 1
                self.total_retries += 1
                if self.backoff_base_seconds > 0:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                key = self._reestablish_forward_and_key()
                reconnects += 1
                self.total_reconnects += 1

        assert data is not None, f"Unreachable: {last_exc}"
        wall_ms = (time.perf_counter() - t0) * 1000.0

        usage = data.get("usage", {})
        timings = data.get("timings", {})
        gen_ms = float(timings.get("predicted_ms", 0.0)) or wall_ms
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        tok_s = (out_tok / (gen_ms / 1000.0)) if gen_ms > 0 and out_tok > 0 else 0.0
        choice0 = data["choices"][0]
        raw_text = str(choice0["message"]["content"])
        raw_logprobs = choice0.get("logprobs")
        logprobs = (
            raw_logprobs.get("content")
            if isinstance(raw_logprobs, dict) and isinstance(raw_logprobs.get("content"), list)
            else (raw_logprobs if isinstance(raw_logprobs, list) else None)
        )

        return BackendGenerationResult(
            backend_id=self.backend_id,
            model_id=self.model_id,
            provider=self.provider,
            context_length=self.context_length,
            raw_text=raw_text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_load_ms=0.0,  # Worker is already resident when queried over ADB
            generation_ms=gen_ms,
            total_ms=wall_ms,
            tokens_per_second=round(tok_s, 3),
            retry_count=retries,
            reconnect_count=reconnects,
            transport_drops=drops,
            logprobs=logprobs,
            telemetry={
                "tokens_per_second": round(tok_s, 3),
                "retry_count": retries,
                "reconnect_count": reconnects,
                "transport_drops": drops,
            },
        )


def verify_mac_ollama_context_fit(
    scenarios: list[Scenario],
    backend: MacOllamaBackend,
    response_reserve_tokens: int = 512,
) -> dict[str, Any]:
    """Verify the longest flat and structured prompts fit inside context_length with headroom."""
    longest_flat = max(
        scenarios, key=lambda sc: len(format_evidence_prompt(sc, EvidenceCondition.FLAT))
    )
    longest_struct = max(
        scenarios, key=lambda sc: len(format_evidence_prompt(sc, EvidenceCondition.STRUCTURED))
    )
    results: dict[str, Any] = {}
    all_fit = True
    for label, scn, cond in [
        ("longest_flat", longest_flat, EvidenceCondition.FLAT),
        ("longest_structured", longest_struct, EvidenceCondition.STRUCTURED),
    ]:
        prompt = format_evidence_prompt(scn, cond)
        res = backend.generate(prompt, max_tokens=response_reserve_tokens, temperature=0.0)
        headroom = backend.context_length - res.input_tokens
        fits = headroom >= response_reserve_tokens
        if not fits:
            all_fit = False
        results[label] = {
            "scenario_id": scn.scenario_id,
            "split": scn.split.value,
            "prompt_chars": len(prompt),
            "prompt_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "context_length": backend.context_length,
            "headroom_after_prompt": headroom,
            "fits_with_response_reserve": fits,
            "model_load_ms": res.model_load_ms,
            "generation_ms": res.generation_ms,
        }
    return {
        "backend_id": backend.backend_id,
        "model_id": backend.model_id,
        "context_length": backend.context_length,
        "response_reserve_tokens": response_reserve_tokens,
        "all_fit": all_fit,
        "probes": results,
    }
