"""
ShellCommands — delegates to existing domains for all operations.

Each command maps to real backend endpoints or domain functions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from domain.shared import find_repo_root

logger = logging.getLogger("slo.shell.commands")

_REPO_ROOT = find_repo_root(Path(__file__).resolve())

from .config import get_api_base

API_BASE = get_api_base()  # backward compat


def _api_get(path: str) -> dict[str, Any] | list:
    """GET across the transport seam (card ad4f5ec2).

    Local in-process mode (default) dispatches to ``local_api`` — same
    process, no HTTP. Remote mode (``MAN_API_URL`` / ``shell --remote``)
    goes over HTTP to a running API server.
    """
    from .config import is_remote_mode

    if not is_remote_mode():
        from . import local_api

        return local_api.dispatch_get(path)
    return _http_get(path)


def _api_post(path: str, data: dict | None = None) -> dict[str, Any] | list:
    """POST across the transport seam — local dispatch or HTTP (see ``_api_get``)."""
    from .config import is_remote_mode

    if not is_remote_mode():
        from . import local_api

        return local_api.dispatch_post(path, data)
    return _http_post(path, data)


def _api_delete(path: str) -> dict[str, Any]:
    """DELETE across the transport seam — local dispatch or HTTP (see ``_api_get``)."""
    from .config import is_remote_mode

    if not is_remote_mode():
        from . import local_api

        return local_api.dispatch_delete(path)
    return _http_delete(path)


def _unwrap_data(result: dict[str, Any] | list) -> dict[str, Any]:
    """Project a StandardResponse to its data payload for shell renderers.

    Local dispatch returns the payload directly; the remote HTTP tier returns
    the API envelope. One unwrap site keeps both views identical.
    """
    if isinstance(result, dict) and result.get("status") == "success" and "data" in result:
        data = result["data"]
        return data if isinstance(data, dict) else {"data": data}
    return result if isinstance(result, dict) else {"error": "invalid response"}


def _http_get(path: str) -> dict[str, Any] | list:
    """GET over HTTP to the API server (remote mode only)."""
    import requests

    try:
        r = requests.get(f"{get_api_base()}{path}", timeout=15)
        if r.status_code == 200:
            return r.json()
        return {
            "error": f"HTTP {r.status_code}",
            "detail": r.text[:200],
            "error_type": "HTTPError",
            "status_code": r.status_code,
        }
    except requests.ConnectionError:
        return {"error": "Cannot connect to API server", "error_type": "ConnectionError"}
    except requests.Timeout:
        return {"error": "Request timed out", "error_type": "Timeout"}
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _http_post(path: str, data: dict | None = None) -> dict[str, Any] | list:
    """POST over HTTP to the API server (remote mode only)."""
    import requests

    try:
        r = requests.post(f"{get_api_base()}{path}", json=data or {}, timeout=120)
        if r.status_code in (200, 201):
            return r.json()
        return {
            "error": f"HTTP {r.status_code}",
            "detail": r.text[:200],
            "error_type": "HTTPError",
            "status_code": r.status_code,
        }
    except requests.ConnectionError:
        return {"error": "Cannot connect to API server", "error_type": "ConnectionError"}
    except requests.Timeout:
        return {"error": "Request timed out", "error_type": "Timeout"}
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _http_delete(path: str) -> dict[str, Any]:
    """DELETE over HTTP to the API server (remote mode only)."""
    import requests

    try:
        r = requests.delete(f"{get_api_base()}{path}", timeout=15)
        if r.status_code == 200:
            return r.json()
        return {
            "error": f"HTTP {r.status_code}",
            "error_type": "HTTPError",
            "status_code": r.status_code,
        }
    except requests.ConnectionError:
        return {"error": "Cannot connect to API server", "error_type": "ConnectionError"}
    except requests.Timeout:
        return {"error": "Request timed out", "error_type": "Timeout"}
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


class ShellCommands:
    """All commands are thin wrappers delegating to real domains."""

    @staticmethod
    def ps() -> list[dict[str, Any]]:
        """List running training jobs (processes)."""
        result = _api_get("/training/jobs")
        if isinstance(result, list):
            return result
        return []

    @staticmethod
    def kill(job_id: str) -> dict[str, Any]:
        """Stop a training job."""
        return _api_post(f"/training/jobs/{job_id}/stop")

    @staticmethod
    def models() -> list[dict[str, Any]]:
        """List available models.

        Single projection point between the API payload shape
        (``{model_id, status, device, ...}``) and the shell's render shape
        (``{name, id, type, loaded, ...}``). Original fields are preserved;
        normalized keys are additive. Contract pinned in
        ``tests/test_shell_commands.py``.
        """
        result = _api_get("/models")
        if isinstance(result, dict):
            result = result.get("data", result.get("models", result.get("available", [])))
        if not isinstance(result, list):
            return []
        out: list[dict[str, Any]] = []
        for item in result:
            if not isinstance(item, dict):
                continue
            mid = item.get("model_id") or item.get("name") or item.get("id") or "?"
            status = str(item.get("status", "")).lower()
            out.append(
                {
                    **item,
                    "name": item.get("name") or mid,
                    "id": item.get("id") or mid,
                    "type": item.get("type") or item.get("backend") or item.get("device") or "",
                    "loaded": bool(item.get("loaded", status == "loaded")),
                }
            )
        return out

    @staticmethod
    def load_model(model_name: str) -> dict[str, Any]:
        """Load a model by name."""
        from .config import is_remote_mode

        if not is_remote_mode():
            from . import local_api

            return local_api.dispatch_post(
                "/models/load", {"model_id": model_name, "device": "cpu"}
            )

        import requests

        try:
            r = requests.post(
                f"{get_api_base()}/models/load",
                json={"model_id": model_name, "device": "cpu"},
                timeout=600,
            )
            if r.status_code in (200, 201):
                return r.json()
            return {
                "error": f"HTTP {r.status_code}",
                "detail": r.text[:200],
                "error_type": "HTTPError",
                "status_code": r.status_code,
            }
        except requests.ConnectionError as e:
            return {"error": f"Cannot connect to API server: {e}", "error_type": "ConnectionError"}
        except requests.Timeout as e:
            return {"error": f"Request timed out: {e}", "error_type": "Timeout"}
        except Exception as e:
            return {"error": str(e), "error_type": type(e).__name__}

    @staticmethod
    def unload_model() -> dict[str, Any]:
        """Unload the current model."""
        return _api_post("/models/unload")

    @staticmethod
    def souls() -> list[dict[str, Any]]:
        """List available souls."""
        result = _api_get("/souls")
        if isinstance(result, dict):
            return result.get("souls", [])
        return []

    @staticmethod
    def switch_soul(name: str) -> dict[str, Any]:
        """Switch to a soul."""
        return _api_post("/souls/switch", {"name": name})

    @staticmethod
    def current_soul() -> dict[str, Any]:
        """Get the current soul."""
        result = _api_get("/souls/current")
        if isinstance(result, dict):
            return result
        return {"name": "unknown"}

    @staticmethod
    def health() -> dict[str, Any]:
        """System health check."""
        result = _api_get("/health")
        if isinstance(result, dict):
            return result
        return {"status": "unknown"}

    @staticmethod
    def health_detailed() -> dict[str, Any]:
        """Detailed system health."""
        result = _api_get("/health/detailed")
        if isinstance(result, dict):
            return result
        return {"status": "unknown"}

    @staticmethod
    def mole_report() -> dict[str, Any]:
        """Read the last Mole report — GET /mole/report, no probes run."""
        return _unwrap_data(_api_get("/mole/report"))

    @staticmethod
    def mole_run(window_s: float | None = None, skip: list[str] | None = None) -> dict[str, Any]:
        """Run the light Mole probes — POST /mole/run with an optional body."""
        body: dict[str, Any] = {}
        if window_s is not None:
            body["window_s"] = window_s
        if skip:
            body["skip"] = list(skip)
        return _unwrap_data(_api_post("/mole/run", body))

    @staticmethod
    def datasets() -> list[dict[str, Any]]:
        """List available datasets."""
        result = _api_get("/datasets")
        if isinstance(result, dict):
            return result.get("datasets", [])
        return []

    @staticmethod
    def list_knowledge(query: str = "") -> list[dict[str, Any]]:
        """List knowledge base entries."""
        if query:
            result = _api_get(f"/knowledge/search?query={query}")
            if isinstance(result, dict):
                return result.get("results", [])
        else:
            result = _api_get("/knowledge")
            if isinstance(result, list):
                return result
        return []

    @staticmethod
    def add_knowledge(content: str, topic: str = "shell") -> dict[str, Any]:
        """Add a fact to the knowledge base."""
        return _api_post("/knowledge", {"content": content, "topic": topic, "source": "shell"})

    @staticmethod
    def knowledge_stats() -> dict[str, Any]:
        """Knowledge base statistics."""
        result = _api_get("/knowledge/stats")
        if isinstance(result, dict):
            return result
        return {"total_items": 0}

    @staticmethod
    def checkpoints() -> list[dict[str, Any]]:
        """List saved checkpoints."""
        result = _api_get("/auto-train/checkpoints")
        if isinstance(result, dict):
            return result.get("checkpoints", [])
        return []

    @staticmethod
    def load_checkpoint(name: str) -> dict[str, Any]:
        """Load a checkpoint."""
        return _api_post(f"/auto-train/checkpoints/{name}/load")

    @staticmethod
    def delete_checkpoint(name: str) -> dict[str, Any]:
        """Delete a checkpoint."""
        return _api_delete(f"/auto-train/checkpoints/{name}")

    @staticmethod
    def finetuned_models() -> list[dict[str, Any]]:
        """List fine-tuned models."""
        result = _api_get("/training/finetuned-models")
        if isinstance(result, dict):
            return result.get("models", [])
        return []

    @staticmethod
    def load_finetuned(name: str) -> dict[str, Any]:
        """Load a fine-tuned model."""
        return _api_post(f"/training/finetuned-models/{name}/load")

    @staticmethod
    def delete_finetuned(name: str) -> dict[str, Any]:
        """Delete a fine-tuned model."""
        return _api_delete(f"/training/finetuned-models/{name}")

    # ── Training ─────────────────────────────────────────────────────────

    @staticmethod
    def train_quick(dataset: str, name: str = "") -> dict[str, Any]:
        """Start quick training on a dataset."""
        return _api_post("/training/quick", {"dataset": dataset, "name": name or None})

    @staticmethod
    def train_curriculum(path: str) -> dict[str, Any]:
        """Start a staged curriculum run (curriculum.json → one trainer, N stages)."""
        return _api_post("/training/curriculum", {"curriculum": path})

    @staticmethod
    def train_auto(
        soul_name: str = "",
        teacher: str = "gpt2",
        epochs: int = 10,
        source_text: str = "",
        dataset_id: str = "",
    ) -> dict[str, Any]:
        """Start auto-train (SloNet student learning)."""
        return _api_post(
            "/auto-train/start",
            {
                "soul_name": soul_name,
                "teacher_model": teacher,
                "epochs": epochs,
                "source_text": source_text,
                "dataset_id": dataset_id,
            },
        )

    @staticmethod
    def train_distill(
        dataset: str,
        teacher: str = "gpt2",
        name: str = "",
        temperature: float = 2.0,
        epochs: int = 5,
    ) -> dict[str, Any]:
        """Start knowledge distillation."""
        return _api_post(
            "/training/distill",
            {
                "dataset": dataset,
                "teacher_model": teacher,
                "name": name or None,
                "temperature": temperature,
                "epochs": epochs,
            },
        )

    @staticmethod
    def train_hf(
        model: str, dataset: str, name: str = "", epochs: int = 3, rank: int = 8
    ) -> dict[str, Any]:
        """Start LoRA fine-tuning on a .slnc model."""
        return _api_post(
            "/training/lora-finetune",
            {
                "model_path": model,
                "dataset": dataset,
                "name": name or None,
                "epochs": epochs,
                "rank": rank,
            },
        )

    @staticmethod
    def load_adapter(adapter_path: str, merge: bool = False) -> dict[str, Any]:
        """Load a LoRA adapter into the running model for inference."""
        return _api_post(
            "/training/load-adapter",
            {
                "adapter_path": adapter_path,
                "merge": merge,
            },
        )

    @staticmethod
    def unload_adapter() -> dict[str, Any]:
        """Unload the current LoRA adapter and revert to base model weights."""
        return _api_post("/training/unload-adapter")

    @staticmethod
    def train_status() -> list[dict[str, Any]]:
        """List all training jobs with status."""
        result = _api_get("/training/jobs")
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return result.get("jobs", [])
        return []

    @staticmethod
    def train_stop(job_id: str) -> dict[str, Any]:
        """Stop a running training job."""
        return _api_post(f"/training/jobs/{job_id}/stop")

    @staticmethod
    def train_delete(job_id: str) -> dict[str, Any]:
        """Delete a training job record."""
        return _api_delete(f"/training/jobs/{job_id}")

    @staticmethod
    def generate(prompt: str, max_tokens: int = 100) -> dict[str, Any]:
        """Generate text via the inference endpoint."""
        return _api_post(
            "/inference/generate",
            {
                "prompt": prompt,
                "max_new_tokens": max_tokens,
                "temperature": 0.7,
            },
        )

    @staticmethod
    def chat(messages: list[dict[str, str]]) -> dict[str, Any]:
        """Send a chat message."""
        return _api_post("/chat", {"messages": messages})

    @staticmethod
    def chat_stream(
        messages: list[dict[str, str]],
        session_id: str = "",
        max_tokens: int = 512,
        temperature: float = 0.7,
    ):
        """Stream a chat response token by token. Yields tokens as they arrive."""
        from .config import is_remote_mode

        if not is_remote_mode():
            from . import local_api

            yield from local_api.local_chat_stream(
                messages, session_id=session_id, max_tokens=max_tokens, temperature=temperature
            )
            return

        import requests

        try:
            payload = {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if session_id:
                payload["session_id"] = session_id
            with requests.post(
                f"{get_api_base()}/api/v1/inference/chat",
                json=payload,
                stream=True,
                timeout=(5, 300),
            ) as r:
                if r.status_code != 200:
                    yield {"error": f"HTTP {r.status_code}", "detail": r.text[:200]}
                    return
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        return
                    try:
                        import json

                        obj = json.loads(data)
                        if obj.get("done"):
                            return
                        token = obj.get("token", "")
                        if token:
                            yield token
                    except Exception:
                        continue
        except requests.ConnectionError:
            yield {"error": "Cannot connect to API server", "error_type": "ConnectionError"}
        except requests.Timeout:
            yield {"error": "Request timed out", "error_type": "Timeout"}
        except Exception as e:
            yield {"error": str(e), "error_type": type(e).__name__}

    @staticmethod
    def model_status() -> dict[str, Any]:
        """Get current model status."""
        result = _api_get("/info")
        if isinstance(result, dict):
            return result.get("data", result).get("model", result)
        return {"loaded": False}

    @staticmethod
    def system_metrics() -> dict[str, Any]:
        """System metrics (CPU, memory, disk)."""
        result = _api_get("/system/metrics")
        if isinstance(result, dict):
            return result
        return {}

    @staticmethod
    def tokenizer_stats() -> dict[str, Any]:
        """Tokenizer statistics."""
        result = _api_get("/tokenizer/stats")
        if isinstance(result, dict):
            return result
        return {}

    @staticmethod
    def set_precision(mode: str = "auto") -> dict[str, Any]:
        """Set compute precision (auto/fp32/fp16)."""
        return _api_post("/models/precision", {"mode": mode})

    @staticmethod
    def quantize_model(bits: int = 8, mode: str = "symmetric") -> dict[str, Any]:
        """Quantize the loaded model (bits: 4 or 8, mode: symmetric/asymmetric)."""
        return _api_post("/models/quantize", {"bits": bits, "mode": mode})

    @staticmethod
    def dequantize_model() -> dict[str, Any]:
        """Restore quantized model to float32."""
        return _api_post("/models/dequantize")

    # ── Operations ───────────────────────────────────────────────────────

    @staticmethod
    def operations(op_type: str = "") -> list[dict[str, Any]]:
        """List active and recent operations (training, inference, download, import)."""
        path = "/operations"
        if op_type:
            path += f"?type={op_type}"
        result = _api_get(path)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return (
                result.get("data", result).get("operations", [])
                if isinstance(result.get("data"), dict)
                else result.get("operations", [])
            )
        return []

    @staticmethod
    def cancel_operation(op_id: str) -> dict[str, Any]:
        """Cancel a running operation by ID."""
        return _api_post(f"/cancel/{op_id}")

    @staticmethod
    def cancel_all_operations(op_type: str = "") -> dict[str, Any]:
        """Cancel all active operations, optionally filtered by type."""
        path = "/cancel-all"
        if op_type:
            path += f"?type={op_type}"
        return _api_post(path)
