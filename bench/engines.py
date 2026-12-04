"""Serving engines behind one measurement interface.

Both engines receive the same raw prompt and the same sampling parameters, so a
difference between them belongs to the serving stack rather than to the model.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT

LLAMA_SERVER = ROOT / "engine" / "llama-b12720" / "llama-server"
OLLAMA_BIN = ROOT / "engine" / "ollama" / "bin" / "ollama"
OLLAMA_MODELS = ROOT / "engine" / "ollama-models"

OLLAMA_MODEL_NAME = "hw7-q4km"


@dataclass
class Sample:
    """One measured request."""

    ttft_s: float
    total_s: float
    output_tokens: int
    prompt_tokens: int
    text: str
    server_prompt_ms: float | None = None
    server_predict_ms: float | None = None
    started_at: float = 0.0
    finished_at: float = 0.0


def free_port() -> int:
    """Return a port number the kernel reports as free."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _children(pid: int) -> list[int]:
    found = []
    for task in Path(f"/proc/{pid}/task").iterdir():
        children = task / "children"
        if children.exists():
            found.extend(int(part) for part in children.read_text().split())
    return found


def process_tree(pid: int) -> list[int]:
    """Return a process id together with every descendant."""
    tree = [pid]
    for child in _children(pid):
        tree.extend(process_tree(child))
    return tree


def read_rss_kb(pid: int) -> dict[str, int]:
    """Sum VmRSS, VmHWM and VmSize over a process tree, in kibibytes.

    Ollama keeps the weights in a separate runner process, so the memory of the
    serving stack is the sum over the tree rather than the parent alone.
    """
    values = {"VmRSS": 0, "VmHWM": 0, "VmSize": 0}
    for member in process_tree(pid):
        status = Path(f"/proc/{member}/status")
        if not status.exists():
            continue
        for line in status.read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in values:
                values[key] += int(rest.split()[0])
    return values


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _wait_http(url: str, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(0.2)
    raise TimeoutError(f"service did not start: {url}")


class LlamaServerEngine:
    """llama-server driven through its native /completion endpoint."""

    def __init__(self, model: Path, server_args: tuple[str, ...], log_path: Path):
        self.model = model
        self.server_args = server_args
        self.log_path = log_path
        self.port = free_port()
        self.process: subprocess.Popen | None = None
        self._log = None

    def __enter__(self) -> "LlamaServerEngine":
        self._log = open(self.log_path, "w")
        command = [
            str(LLAMA_SERVER),
            "-m", str(self.model),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            *self.server_args,
        ]
        self.process = subprocess.Popen(
            command, stdout=self._log, stderr=subprocess.STDOUT
        )
        _wait_http(f"http://127.0.0.1:{self.port}/health")
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=20)
        if self._log:
            self._log.close()
            self._log = None

    @property
    def pid(self) -> int:
        assert self.process is not None
        return self.process.pid

    def version(self) -> str:
        """Return the build string the binary reports.

        The server writes it to stdout only for `--version`, not into the run log,
        so ask the binary instead of scanning the log.
        """
        result = subprocess.run([str(LLAMA_SERVER), "--version"],
                                capture_output=True, text=True, timeout=30)
        for line in (result.stdout + result.stderr).splitlines():
            if line.startswith("version:"):
                return line.split(":", 1)[1].strip()
        return "unknown"

    def tokenize(self, text: str) -> int:
        """Return the number of tokens the model assigns to a text."""
        payload = _post_json(
            f"http://127.0.0.1:{self.port}/tokenize", {"content": text}, 60
        )
        return len(payload["tokens"])

    def complete(
        self,
        prompt: str,
        n_predict: int,
        cache_prompt: bool,
        timeout: float = 600.0,
        nonce: str = "",
    ) -> Sample:
        payload = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": 42,
            "ignore_eos": True,
            "cache_prompt": cache_prompt,
            "stream": True,
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        ttft = -1.0
        text_parts: list[str] = []
        timings: dict | None = None
        prompt_tokens = 0
        output_tokens = 0
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                content = event.get("content") or ""
                if content and ttft < 0:
                    ttft = time.perf_counter() - started
                text_parts.append(content)
                if "timings" in event and event["timings"]:
                    timings = event["timings"]
                if event.get("stop"):
                    prompt_tokens = int(event.get("tokens_evaluated") or 0)
                    output_tokens = int(event.get("tokens_predicted") or 0)
        total = time.perf_counter() - started
        text = "".join(text_parts)
        server_prompt_ms = timings.get("prompt_ms") if timings else None
        server_predict_ms = timings.get("predicted_ms") if timings else None
        return Sample(
            ttft_s=ttft,
            total_s=total,
            output_tokens=output_tokens or len(text),
            prompt_tokens=prompt_tokens or (timings or {}).get("prompt_n", 0),
            text=text,
            server_prompt_ms=server_prompt_ms,
            server_predict_ms=server_predict_ms,
            started_at=started,
            finished_at=started + total,
        )


class OllamaEngine:
    """Ollama driven through its generate endpoint with a raw prompt."""

    def __init__(self, model: Path, log_path: Path, num_ctx: int, num_thread: int):
        self.model_path = model
        self.log_path = log_path
        self.num_ctx = num_ctx
        self.num_thread = num_thread
        self.port = free_port()
        self.process: subprocess.Popen | None = None
        self._log = None

    def __enter__(self) -> "OllamaEngine":
        OLLAMA_MODELS.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w")
        env = dict(os.environ)
        env["OLLAMA_MODELS"] = str(OLLAMA_MODELS)
        env["OLLAMA_HOST"] = f"127.0.0.1:{self.port}"
        env["OLLAMA_NUM_PARALLEL"] = "3"
        env["OLLAMA_MAX_LOADED_MODELS"] = "1"
        env["OLLAMA_KEEP_ALIVE"] = "30m"
        env["OLLAMA_FLASH_ATTENTION"] = "1"
        self.process = subprocess.Popen(
            [str(OLLAMA_BIN), "serve"],
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        _wait_http(f"http://127.0.0.1:{self.port}/api/version")
        self._import_model(env)
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=20)
        if self._log:
            self._log.close()
            self._log = None

    @property
    def pid(self) -> int:
        assert self.process is not None
        return self.process.pid

    def _has_model(self, env: dict) -> bool:
        result = subprocess.run(
            [str(OLLAMA_BIN), "list"], env=env, capture_output=True, text=True
        )
        return OLLAMA_MODEL_NAME in result.stdout

    def _import_model(self, env: dict) -> None:
        if self._has_model(env):
            return
        modelfile = self.log_path.with_suffix(".Modelfile")
        modelfile.write_text(f"FROM {self.model_path}\n")
        subprocess.run(
            [str(OLLAMA_BIN), "create", OLLAMA_MODEL_NAME, "-f", str(modelfile)],
            check=True,
            env=env,
            capture_output=True,
        )

    def version(self) -> str:
        """Return the Ollama server version."""
        payload = json.loads(
            urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/api/version", timeout=10
            ).read()
        )
        return str(payload.get("version", "unknown"))

    def tokenize(self, text: str) -> int:
        """Return the prompt token count reported by a one-token request."""
        sample = self.complete(text, 1, True)
        return sample.prompt_tokens

    def complete(
        self,
        prompt: str,
        n_predict: int,
        cache_prompt: bool,
        timeout: float = 600.0,
        nonce: str = "",
    ) -> Sample:
        if not cache_prompt and nonce:
            prompt = f"Measurement run {nonce}.\n{prompt}"
        payload = {
            "model": OLLAMA_MODEL_NAME,
            "prompt": prompt,
            "stream": True,
            "raw": True,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "repeat_penalty": 1.0,
                "seed": 42,
                "num_predict": n_predict,
                "num_ctx": self.num_ctx,
                "num_thread": self.num_thread,
            },
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        ttft = -1.0
        text_parts: list[str] = []
        final: dict = {}
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                event = json.loads(line)
                content = event.get("response") or ""
                if content and ttft < 0:
                    ttft = time.perf_counter() - started
                text_parts.append(content)
                if event.get("done"):
                    final = event
        total = time.perf_counter() - started
        prompt_ms = final.get("prompt_eval_duration", 0) / 1e6
        predict_ms = final.get("eval_duration", 0) / 1e6
        return Sample(
            ttft_s=ttft,
            total_s=total,
            output_tokens=int(final.get("eval_count", 0)),
            prompt_tokens=int(final.get("prompt_eval_count", 0)),
            text="".join(text_parts),
            server_prompt_ms=prompt_ms or None,
            server_predict_ms=predict_ms or None,
            started_at=started,
            finished_at=started + total,
        )
