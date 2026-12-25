"""Model container — owns one loaded model's lifecycle.

Single door: safetensors weights → .slnc container (compiled by the streaming
compiler, one tensor at a time) → exposes the .slnc path + config for the
serving engine (SloNetChatProvider) to consume. The container is loader /
compiler only — it never loads an engine and never generates text.
Iteration/versioning is left to grib.

Usage::

    container = ModelContainer()
    container.load("gpt2")
    slnc = container.slnc_path   # → provider = SloNetChatProvider.from_slnc(slnc)
    container.unload()
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .model_resolver import find_safetensors, get_model_dir, load_model_config
from .slnc.compiler import StreamingSLNCCompiler

logger = logging.getLogger("slo.infrastructure.model_container")


class ModelContainer:
    """Container for a single loaded model's compiled artifact.

    Owns the load → ready → unload lifecycle. File handling (safetensors →
    .slnc conversion via the streaming compiler) is the container's
    responsibility. The serving engine (``SloNetChatProvider``) consumes the
    produced ``.slnc`` path and config — the container never loads weights or
    generates text itself.
    """

    def __init__(self) -> None:
        self._slnc_path: str | None = None
        self._model_id: str | None = None
        self._config: dict | None = None
        self._tokenizer: Any = None

    # ── lifecycle ──────────────────────────────────────────────────────

    def load(
        self,
        model_id: str,
        tokenizer: Any = None,
        verify: bool = False,
    ) -> bool:
        """Load *model_id* into this container.

        Resolves ``model.safetensors``, compiles to ``model.slnc`` if missing
        (one tensor at a time via the streaming compiler), and stores the
        resulting ``.slnc`` path + config for the serving engine. Returns True
        on success.

        Args:
            model_id: Model identifier (HF repo id or local dir name).
            tokenizer: Optional tokenizer with ``encode``/``decode``/
                ``eos_token_id``. Stored for the serving engine to use.
            verify: Run a trivial forward pass to verify the load.

        Returns:
            True if the model is compiled and ready to serve.
        """
        try:
            model_dir = get_model_dir(model_id)
            if not model_dir.exists():
                logger.warning(
                    "Model directory not found: %s", model_dir, extra={"tag": "MODEL"}
                )
                return False

            st_path = find_safetensors(model_dir)
            if st_path is None:
                # Check for pre-built .slnc directly
                slnc_direct = model_dir / "model.slnc"
                if slnc_direct.exists():
                    config = load_model_config(model_id)
                    self._slnc_path = str(slnc_direct)
                    self._config = config
                    self._model_id = model_id
                    self._tokenizer = tokenizer
                    logger.info(
                        "ModelContainer loaded pre-built .slnc %s", model_id,
                        extra={"tag": "MODEL"},
                    )
                    return True
                logger.warning(
                    "No model.safetensors for %s in %s", model_id, model_dir,
                    extra={"tag": "MODEL"},
                )
                return False

            config = load_model_config(model_id)
            slnc_path = st_path.with_suffix(".slnc")

            # Take charge of file handling: compile to .slnc if missing.
            if not slnc_path.exists():
                logger.info(
                    "Compiling %s → .slnc (streaming)", st_path.name,
                    extra={"tag": "MODEL"},
                )
                StreamingSLNCCompiler().compile_from_safetensors(
                    st_path, config, str(slnc_path)
                )

            self._slnc_path = str(slnc_path)
            self._config = config
            self._model_id = model_id
            self._tokenizer = tokenizer

            if verify:
                from domain.inference._internal.slonet_provider import SloNetChatProvider

                _ = SloNetChatProvider.from_slnc(
                    str(slnc_path),
                    model_id=model_id,
                    tokenizer=tokenizer,
                )

            logger.info(
                "ModelContainer loaded %s (ready=%s)", model_id, self.is_ready,
                extra={"tag": "MODEL"},
            )
            return True
        except Exception as exc:  # noqa: BLE001 — container surface, report failure
            logger.warning(
                "ModelContainer.load(%s) failed: %s", model_id, exc,
                extra={"tag": "MODEL"},
            )
            self._slnc_path = None
            self._config = None
            self._model_id = None
            self._tokenizer = None
            return False

    def unload(self) -> None:
        """Release the .slnc path, config, and tokenizer."""
        self._slnc_path = None
        self._config = None
        self._model_id = None
        self._tokenizer = None
        logger.debug("ModelContainer unloaded", extra={"tag": "MODEL"})

    # ── caller interface ───────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._slnc_path is not None

    @property
    def model_id(self) -> str | None:
        return self._model_id

    @property
    def slnc_path(self) -> str | None:
        """Path to the compiled ``.slnc`` file, or None if not loaded."""
        return self._slnc_path

    @property
    def config(self) -> dict | None:
        """Model config dict, or None if not loaded."""
        return self._config

    @property
    def tokenizer(self) -> Any:
        """Tokenizer instance, or None if not set."""
        return self._tokenizer

    def status(self) -> dict[str, Any]:
        """Structured status summary for operator/tooling consumption."""
        return {
            "model_id": self._model_id,
            "ready": self.is_ready,
            "slnc_path": self._slnc_path,
            "config": self._config or {},
        }
