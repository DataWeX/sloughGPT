"""
UnifiedTokenizer — single tokenizer for ALL modalities.

One interface, four encode methods, one unified vocabulary space:

    ┌─────────────┬──────────┬──────────┬────────────────────────────────┐
    │ RANGE       │ SIZE     │ MODALITY │ PURPOSE                        │
    ├─────────────┼──────────┼──────────┼────────────────────────────────┤
    │ [0, 65536)  │ 65,536   │ TEXT     │ SloBPE / TokenTree subwords    │
    │ [65536, 131072)│ 65,536 │ IMAGE    │ VQ-VAE codes (8192 used)      │
    │ [131072, 196608)│ 65,536│ AUDIO    │ EnCodec codes (8192 used)     │
    │ [196608, 262144)│ 65,536│ EXE/BIN  │ Byte-level tokens (256 used)   │
    │ [262144, 262160)│ 16     │ SPECIAL  │ Control tokens (BOS/EOS/etc) │
    └─────────────┴──────────┴──────────┴────────────────────────────────┘

vocab_size = 262,160

The model sees ONLY this unified token stream. No modality branches.
No cross-attention. No separate vision encoder in the forward pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

# ── Special token IDs (reserved range [262144, 262160)) ──
SPECIAL_TOKENS = {
    # Sequence control
    "BOS": 262144,
    "EOS": 262145,
    "PAD": 262146,
    "SEP": 262147,
    # Modality boundaries
    "IMG_BOS": 262148,
    "IMG_EOS": 262149,
    "AUD_BOS": 262150,
    "AUD_EOS": 262151,
    "EXE_BOS": 262152,
    "EXE_EOS": 262153,
    "CODE_BOS": 262154,
    "CODE_EOS": 262155,
    # Execution / Tool use
    "TOOL_CALL": 262156,
    "TOOL_RESULT": 262157,
    "EXEC_BOS": 262158,
    "EXEC_EOS": 262159,
}

# ── Modality base offsets ──
MODALITY_BASE = {
    "text": 0,
    "image": 65536,
    "audio": 131072,
    "exe": 196608,
}

# Codebook allocations within modality ranges
CODEBOOK_ALLOC = {
    "image": (65536, 73728),   # 8192 VQ-VAE codes
    "audio": (131072, 139264), # 8192 EnCodec codes
    "exe": (196608, 196864),   # 256 byte values
}

VOCAB_SIZE = 262160


def modality_of(token_id: int) -> str:
    """Which modality does this token belong to?"""
    if token_id < MODALITY_BASE["image"]:
        return "text"
    elif token_id < MODALITY_BASE["audio"]:
        return "image"
    elif token_id < MODALITY_BASE["exe"]:
        return "audio"
    elif token_id < SPECIAL_TOKENS["BOS"]:
        return "exe"
    else:
        return "special"


def is_special(token_id: int) -> bool:
    return SPECIAL_TOKENS["BOS"] <= token_id <= SPECIAL_TOKENS["EXEC_EOS"]


class UnifiedTokenizer:
    """
    Single tokenizer for all modalities.

    Each modality has its own encoding backend, but all emit tokens
    in the SAME unified vocabulary space. The model cannot tell them apart.
    """

    def __init__(
        self,
        text_tokenizer: Any | None = None,
        image_tokenizer: Any | None = None,
        audio_tokenizer: Any | None = None,
        exe_tokenizer: Any | None = None,
    ):
        # Lazy-load modality encoders
        self._text_tokenizer = text_tokenizer
        self._image_tokenizer = image_tokenizer
        self._audio_tokenizer = audio_tokenizer
        self._exe_tokenizer = exe_tokenizer

    # ── TEXT ──────────────────────────────────────────────────────────

    @property
    def text_tokenizer(self):
        if self._text_tokenizer is None:
            from domain.training._internal.token_tree import TokenTree

            try:
                self._text_tokenizer = TokenTree.load("models/token_tree.bin")
            except Exception:
                self._text_tokenizer = TokenTree()
        return self._text_tokenizer

    def encode_text(self, text: str, add_bos: bool = True, add_eos: bool = True) -> np.ndarray:
        """Text → tokens in [0, 65536)."""
        ids = self.text_tokenizer.encode(text)
        arr = np.array(ids, dtype=np.int64)
        if add_bos:
            arr = np.concatenate([[SPECIAL_TOKENS["BOS"]], arr])
        if add_eos:
            arr = np.concatenate([arr, [SPECIAL_TOKENS["EOS"]]])
        return arr

    def decode_text(self, tokens: np.ndarray, skip_special: bool = True) -> str:
        """Tokens → text."""
        special = {v for v in SPECIAL_TOKENS.values()}
        ids = [int(t) for t in tokens if not skip_special or int(t) not in special]
        return self.text_tokenizer.decode(ids)

    # ── IMAGE ─────────────────────────────────────────────────────────

    @property
    def image_tokenizer(self):
        if self._image_tokenizer is None:
            from domain.multimodal._internal.vqvae import VQVAEEncoder

            try:
                self._image_tokenizer = VQVAEEncoder.load("models/vqvae_encoder.npz")
            except Exception:
                # Return a stub that raises on use
                self._image_tokenizer = None
        return self._image_tokenizer

    def encode_image(self, image_path: str | Path) -> np.ndarray:
        """PNG/JPG → [IMG_BOS, codes..., IMG_EOS] in unified vocab [65536, 131072)."""
        tok = self.image_tokenizer
        if tok is None:
            raise RuntimeError(
                "Image tokenizer not available. Train VQ-VAE first: "
                "python -m domain.multimodal._internal.vqvae train_vqvae_on_directory"
            )
        codes = tok.encode_image(str(image_path))  # Returns [IMG_BOS, raw_codes..., IMG_EOS]
        # Shift raw codes into image range [65536, 73728)
        # codes[1:-1] are raw VQ-VAE indices [0, 8192)
        shifted = np.concatenate([
            [SPECIAL_TOKENS["IMG_BOS"]],
            codes[1:-1] + MODALITY_BASE["image"],
            [SPECIAL_TOKENS["IMG_EOS"]],
        ], dtype=np.int64)
        return shifted

    def decode_image(self, tokens: np.ndarray) -> Any:
        """[IMG_BOS, codes..., IMG_EOS] → PIL Image (for visualization)."""
        from PIL import Image

        tok = self.image_tokenizer
        if tok is None:
            raise RuntimeError("Image tokenizer not available.")
        # Shift back from image range to raw codes
        codes = tokens[1:-1] - MODALITY_BASE["image"]
        latents = tok.decode_tokens(codes)
        # Reconstruct image from latents (simplified — decoder needed for full fidelity)
        # For now, return the latent visualization as grayscale
        img_arr = latents.mean(axis=-1)  # Average over embed dim
        img_arr = (img_arr - img_arr.min()) / (img_arr.max() - img_arr.min() + 1e-8)
        img_arr = (img_arr * 255).astype(np.uint8)
        return Image.fromarray(img_arr, mode="L")

    # ── AUDIO ─────────────────────────────────────────────────────────

    @property
    def audio_tokenizer(self):
        if self._audio_tokenizer is None:
            # EnCodec audio tokenizer — placeholder, to be trained separately
            self._audio_tokenizer = None
        return self._audio_tokenizer

    def encode_audio(self, audio_path: str | Path) -> np.ndarray:
        """WAV/MP3 → [AUD_BOS, codes..., AUD_EOS] in unified vocab [131072, 196608)."""
        tok = self.audio_tokenizer
        if tok is None:
            raise RuntimeError(
                "Audio tokenizer not available. Train EnCodec first."
            )
        codes = tok.encode_audio(str(audio_path))
        shifted = np.concatenate([
            [SPECIAL_TOKENS["AUD_BOS"]],
            codes[1:-1] + MODALITY_BASE["audio"],
            [SPECIAL_TOKENS["AUD_EOS"]],
        ], dtype=np.int64)
        return shifted

    # ── EXECUTABLE ────────────────────────────────────────────────────

    @property
    def exe_tokenizer(self):
        if self._exe_tokenizer is None:
            self._exe_tokenizer = ByteEncoder()
        return self._exe_tokenizer

    def encode_exe(self, exe_path: str | Path) -> np.ndarray:
        """Binary → [EXE_BOS, byte_tokens..., EXE_EOS] in unified vocab [196608, 262144)."""
        tok = self.exe_tokenizer
        byte_tokens = tok.encode(str(exe_path))  # Returns [0, 255]
        shifted = np.concatenate([
            [SPECIAL_TOKENS["EXE_BOS"]],
            np.array(byte_tokens, dtype=np.int64) + MODALITY_BASE["exe"],
            [SPECIAL_TOKENS["EXE_EOS"]],
        ], dtype=np.int64)
        return shifted

    # ── UNIFIED API ───────────────────────────────────────────────────

    def encode(self, data: str | Path, modality: str = "auto") -> np.ndarray:
        """Unified entry point. Auto-detects modality from file extension."""
        if isinstance(data, str) and modality == "auto":
            if data.endswith((".png", ".jpg", ".jpeg", ".webp")):
                modality = "image"
            elif data.endswith((".wav", ".mp3", ".flac", ".ogg")):
                modality = "audio"
            elif data.endswith((".bin", ".exe", ".so", ".dll", ".elf")):
                modality = "exe"
            else:
                modality = "text"

        if modality == "text":
            return self.encode_text(data)
        elif modality == "image":
            return self.encode_image(data)
        elif modality == "audio":
            return self.encode_audio(data)
        elif modality == "exe":
            return self.encode_exe(data)
        else:
            raise ValueError(f"Unknown modality: {modality}")

    def decode(self, tokens: np.ndarray, modality: str = "auto") -> str | Any:
        """Decode tokens back to data. Modality inferred from first special token."""
        if modality == "auto":
            for t in tokens:
                t = int(t)
                if t == SPECIAL_TOKENS["IMG_BOS"]:
                    modality = "image"
                    break
                elif t == SPECIAL_TOKENS["AUD_BOS"]:
                    modality = "audio"
                    break
                elif t == SPECIAL_TOKENS["EXE_BOS"]:
                    modality = "exe"
                    break
            else:
                modality = "text"

        if modality == "text":
            return self.decode_text(tokens)
        elif modality == "image":
            return self.decode_image(tokens)
        elif modality == "audio":
            raise NotImplementedError("Audio decode not yet implemented")
        elif modality == "exe":
            raise NotImplementedError("EXE decode not yet implemented")
        else:
            raise ValueError(f"Unknown modality: {modality}")

    @property
    def vocab_size(self) -> int:
        return VOCAB_SIZE

    @property
    def bos_id(self) -> int:
        return SPECIAL_TOKENS["BOS"]

    @property
    def eos_id(self) -> int:
        return SPECIAL_TOKENS["EOS"]

    @property
    def pad_id(self) -> int:
        return SPECIAL_TOKENS["PAD"]

    @property
    def unk_id(self) -> int:
        return SPECIAL_TOKENS["PAD"]


class ByteEncoder:
    """Byte-level tokenizer for executables. Fixed, no training needed."""

    def encode(self, exe_path: str) -> list[int]:
        """Read binary file → list of byte values [0, 255]."""
        with open(exe_path, "rb") as f:
            data = f.read()
        return list(data)

    def decode(self, byte_ids: list[int]) -> bytes:
        """Decode byte values back to binary."""
        return bytes(byte_ids)

    @property
    def vocab_size(self) -> int:
        return 256


__all__ = [
    "UnifiedTokenizer",
    "SPECIAL_TOKENS",
    "MODALITY_BASE",
    "CODEBOOK_ALLOC",
    "VOCAB_SIZE",
    "modality_of",
    "is_special",
    "ByteEncoder",
]
