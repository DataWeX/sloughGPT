"""Model container — owns one loaded model's lifecycle.

Single door: safetensors weights → .slnc container (compiled by the streaming
compiler, one tensor at a time) → mmap zero-copy load via ``NumpyEngine``.
The container takes charge of file handling and operates the engine, never the
provider. Iteration/versioning is left to grib.

Usage::

    container = ModelContainer()
    container.load("gpt2")
    text = container.generate("Hello world", max_new_tokens=20)
    container.unload()
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, AsyncGenerator

from .model_resolver import find_safetensors, get_model_dir, load_model_config
from .slnc.compiler import StreamingSLNCCompiler

logger = logging.getLogger("slo.infrastructure.model_container")


class ModelContainer:
    """Container for a single loaded model instance.

    Owns the load → ready → unload lifecycle. File handling (safetensors →
    .slnc conversion) is delegated to the streaming compiler; the engine is
    ``NumpyEngine`` (mmap, zero-copy), never a chat provider.
    """

    def __init__(self) -> None:
        self._engine: Any = None
        self._model_id: str | None = None
        self._config: dict | None = None

    # ── lifecycle ──────────────────────────────────────────────────────

    def load(
        self,
        model_id: str,
        tokenizer: Any = None,
        verify: bool = False,
    ) -> bool:
        """Load *model_id* into this container.

        Resolves ``model.safetensors``, compiles to ``model.slnc`` if missing
        (one tensor at a time via the streaming compiler), then loads the
        mmap'd ``NumpyEngine``. Returns True on success.

        Args:
            model_id: Model identifier (HF repo id or local dir name).
            tokenizer: Optional tokenizer with ``encode``/``decode``/
                ``eos_token_id``. If None, NumpyEngine loads MorphTokenizer.
            verify: Run a trivial forward pass to verify the load.

        Returns:
            True if the model is loaded and ready.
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

            from .numpy_engine import NumpyEngine

            self._engine = NumpyEngine.from_slnc(str(slnc_path), tokenizer=tokenizer)
            self._config = config
            self._model_id = model_id

            if verify:
                self._engine.generate("verify", max_new_tokens=1)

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
            self._engine = None
            self._config = None
            self._model_id = None
            return False

    def unload(self) -> None:
        """Release the engine and weights (mmap)."""
        self._engine = None
        self._config = None
        self._model_id = None
        logger.debug("ModelContainer unloaded", extra={"tag": "MODEL"})

    # ── caller interface ───────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        temperature: float = 0.7,
        top_k: int = 40,
        use_kv_cache: bool = True,
    ) -> str:
        """Generate text from *prompt* through the engine.

        Raises ``RuntimeError`` if no model is loaded.
        """
        if self._engine is None:
            raise RuntimeError("No model loaded in container; call load() first")
        return self._engine.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            use_kv_cache=use_kv_cache,
        )

    async def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        temperature: float = 0.7,
        top_k: int = 40,
    ) -> AsyncGenerator[str, None]:
        """Stream generated text token-by-token."""
        if self._engine is None:
            raise RuntimeError("No model loaded in container; call load() first")
        async for token in self._engine.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        ):
            yield token

    # ── status ─────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._engine is not None

    @property
    def model_id(self) -> str | None:
        return self._model_id

    @property
    def engine(self) -> Any:
        """The loaded engine (NumpyEngine), or None if not ready."""
        return self._engine

    def status(self) -> dict[str, Any]:
        """Structured status summary for operator/tooling consumption."""
        return {
            "model_id": self._model_id,
            "ready": self.is_ready,
            "engine": type(self._engine).__name__ if self._engine else None,
            "config": self._config or {},
        }
