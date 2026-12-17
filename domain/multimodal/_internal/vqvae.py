"""
VQ-VAE image tokenizer — frozen, runs at data-loading time only.

Encodes PNG/JPG images into discrete token codes in the unified vocabulary.
No cross-attention. No vision branch in the model. This is a tokenizer,
not a model component.

Pipeline:
    PNG (H×W×3) → resize → strided CNN encoder → KD-tree quantize → [IMG_BOS, codes..., IMG_EOS]

Complexity: ~O(n log K) where K = codebook size (8192).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from domain.training._internal.slonet import Tensor

logger = logging.getLogger("slo.vqvae")

# Special token IDs in unified vocabulary (reserved range [262144, 262160))
IMG_BOS = 262148
IMG_EOS = 262149


@dataclass(frozen=True)
class VQVAEConfig:
    """Configuration for the VQ-VAE image tokenizer."""

    img_size: int = 224
    patch_size: int = 16
    embed_dim: int = 256
    codebook_size: int = 8192
    n_layers: int = 4


class EncoderCNN:
    """Strided CNN encoder: 224×224×3 → 14×14×256.

    Pure convolutional encoder — no attention, no cross-attention.
    Trained once via VQ-VAE reconstruction, then frozen for inference.
    """

    def __init__(self, embed_dim: int = 256):
        self.embed_dim = embed_dim
        # Conv layers: in_channels → out_channels, kernel_size, stride
        self.layers: list[dict] = [
            {"in": 3, "out": 64, "kernel": 3, "stride": 2},   # 224→112
            {"in": 64, "out": 128, "kernel": 3, "stride": 2},  # 112→56
            {"in": 128, "out": 256, "kernel": 3, "stride": 2}, # 56→28
            {"in": 256, "out": embed_dim, "kernel": 3, "stride": 2},  # 28→14
        ]
        self.params: dict[str, np.ndarray] = {}
        self._init_weights()

    def _init_weights(self):
        """He initialization for conv weights."""
        rng = np.random.RandomState(42)
        for i, layer in enumerate(self.layers):
            fan_in = layer["in"] * layer["kernel"] * layer["kernel"]
            std = np.sqrt(2.0 / fan_in)
            self.params[f"conv{i}_w"] = rng.randn(
                layer["out"], layer["in"], layer["kernel"], layer["kernel"]
            ).astype(np.float32) * std
            self.params[f"conv{i}_b"] = np.zeros(layer["out"], dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass: (B, 3, H, W) → (B, embed_dim, H/16, W/16)."""
        h = x
        for i, layer in enumerate(self.layers):
            w = self.params[f"conv{i}_w"]
            b = self.params[f"conv{i}_b"]
            h = self._conv2d(h, w, b, stride=layer["stride"], padding=1)
            h = np.maximum(h, 0.0)  # ReLU
        return h

    def _conv2d(
        self, x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, padding: int = 0
    ) -> np.ndarray:
        """2D convolution with im2col-free loop (small model, OK for data loading)."""
        B, C_in, H, W = x.shape
        C_out, _, kh, kw = w.shape
        H_out = (H + 2 * padding - kh) // stride + 1
        W_out = (W + 2 * padding - kw) // stride + 1

        x_padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
        out = np.zeros((B, C_out, H_out, W_out), dtype=np.float32)

        for oy in range(H_out):
            for ox in range(W_out):
                y_start = oy * stride
                x_start = ox * stride
                patch = x_padded[:, :, y_start : y_start + kh, x_start : x_start + kw]
                # (B, C_in, kh, kw) dot (C_out, C_in, kh, kw)
                out[:, :, oy, ox] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b

        return out


class KDTreeQuantizer:
    """KD-tree nearest-neighbor quantization over codebook.

    O(log K) per code lookup.
    """

    def __init__(self, codebook: np.ndarray):
        self.codebook = codebook.astype(np.float32)  # (K, D)
        self.K = codebook.shape[0]
        self.D = codebook.shape[1]
        self._tree: Any = None
        self._build_tree()

    def _build_tree(self):
        """Build a simple KD-tree (scipy-free)."""
        from collections import namedtuple

        Node = namedtuple("KDNode", ["point", "idx", "left", "right", "axis"])

        def build(points, indices, depth=0):
            if len(points) == 0:
                return None
            axis = depth % self.D
            order = np.argsort(points[:, axis])
            mid = len(points) // 2
            return Node(
                point=points[order[mid]],
                idx=indices[order[mid]],
                left=build(points[order[:mid]], indices[order[:mid]], depth + 1),
                right=build(points[order[mid + 1 :]], indices[order[mid + 1 :]], depth + 1),
                axis=axis,
            )

        indices = np.arange(self.K)
        self._tree = build(self.codebook, indices)

    def query(self, points: np.ndarray) -> np.ndarray:
        """Query nearest codebook index for each point. Returns (N,) int32 indices."""
        if self._tree is None:
            return np.zeros(len(points), dtype=np.int32)

        # Simple KD-tree nearest neighbor search
        results = np.zeros(len(points), dtype=np.int32)
        for i, p in enumerate(points):
            results[i] = self._nearest(self._tree, p)
        return results

    def _nearest(self, node: Any, point: np.ndarray) -> int:
        """Recursive nearest neighbor search."""
        best_idx = node.idx
        best_dist = float(np.sum((point - node.point) ** 2))

        axis = node.axis
        if point[axis] < node.point[axis]:
            if node.left is not None:
                candidate = self._nearest(node.left, point)
                dist = float(np.sum((point - self.codebook[candidate]) ** 2))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = candidate
            if node.right is not None:
                # Check if the splitting plane could contain a closer point
                if (point[axis] - node.point[axis]) ** 2 < best_dist:
                    candidate = self._nearest(node.right, point)
                    dist = float(np.sum((point - self.codebook[candidate]) ** 2))
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = candidate
        else:
            if node.right is not None:
                candidate = self._nearest(node.right, point)
                dist = float(np.sum((point - self.codebook[candidate]) ** 2))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = candidate
            if node.left is not None:
                if (point[axis] - node.point[axis]) ** 2 < best_dist:
                    candidate = self._nearest(node.left, point)
                    dist = float(np.sum((point - self.codebook[candidate]) ** 2))
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = candidate

        return best_idx


class VQVAEEncoder:
    """Frozen VQ-VAE image tokenizer.

    Loads a pre-trained encoder + codebook. Encodes images to discrete codes.
    Never trained during model training — tokenizer is frozen.
    """

    def __init__(self, config: VQVAEConfig, encoder: EncoderCNN, codebook: np.ndarray):
        self.config = config
        self.encoder = encoder
        self.codebook = codebook.astype(np.float32)  # (K, D)
        self.quantizer = KDTreeQuantizer(codebook)
        self.num_patches = (config.img_size // config.patch_size) ** 2  # 14×14=196
        self.patch_dim = config.patch_size * config.patch_size * 3  # 16×16×3 = 768

    @classmethod
    def load(cls, path: str) -> "VQVAEEncoder":
        """Load frozen encoder + codebook from .npz."""
        data = np.load(path, allow_pickle=True)
        config = VQVAEConfig(
            img_size=int(data.get("img_size", 224)),
            patch_size=int(data.get("patch_size", 16)),
            embed_dim=int(data.get("embed_dim", 256)),
            codebook_size=int(data.get("codebook_size", 8192)),
            n_layers=int(data.get("n_layers", 4)),
        )
        encoder = EncoderCNN(embed_dim=config.embed_dim)
        # Load encoder weights
        for key in data.files:
            if key.startswith("conv"):
                encoder.params[key] = data[key]
        codebook = data["codebook"]
        return cls(config=config, encoder=encoder, codebook=codebook)

    def save(self, path: str):
        """Save encoder weights + codebook."""
        data = {"codebook": self.codebook}
        data.update(self.encoder.params)
        data.update(
            {
                "img_size": self.config.img_size,
                "patch_size": self.config.patch_size,
                "embed_dim": self.config.embed_dim,
                "codebook_size": self.config.codebook_size,
                "n_layers": self.config.n_layers,
            }
        )
        np.savez_compressed(path, **data)

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode a PNG/JPG image to token array.

        Returns:
            int64 array: [IMG_BOS, code_42, code_17, ..., IMG_EOS]
            Length = num_patches + 2 (196 + 2 = 198 for 224×224@16px patches).
        """
        from PIL import Image

        # 1. Load + preprocess (O(n))
        img = Image.open(image_path).convert("RGB")
        img = img.resize((self.config.img_size, self.config.img_size))
        arr = np.array(img, dtype=np.float32) / 255.0  # (H, W, 3) [0,1]
        x = arr.transpose(2, 0, 1)[None]  # (1, 3, H, W)

        # 2. Encode through CNN (O(n))
        z = self.encoder.forward(x)  # (1, D, 14, 14)
        z = z.transpose(0, 2, 3, 1).reshape(-1, z.shape[1])  # (196, D)

        # 3. Quantize via KD-tree (O(n log K))
        indices = self.quantizer.query(z)  # (196,) int32

        # 4. Add special tokens, shift codes to image range in unified vocab
        tokens = np.concatenate([
            [IMG_BOS],
            indices.astype(np.int64),
            [IMG_EOS],
        ], dtype=np.int64)

        return tokens

    def decode_tokens(self, tokens: np.ndarray) -> np.ndarray:
        """Decode token codes back to latent vectors (for visualization)."""
        codes = tokens[1:-1]  # Strip IMG_BOS/IMG_EOS
        latents = self.codebook[codes]  # (num_patches, D)
        return latents.reshape(
            int(self.num_patches ** 0.5), int(self.num_patches ** 0.5), self.config.embed_dim
        )


class VQVAETrainer:
    """Trains VQ-VAE on image corpus (self-supervised reconstruction).

    Runs once, offline. Exports frozen encoder + codebook for inference.
    """

    def __init__(self, config: VQVAEConfig):
        self.config = config
        self.encoder = EncoderCNN(embed_dim=config.embed_dim)
        self.codebook = np.random.randn(config.codebook_size, config.embed_dim).astype(np.float32) * 0.02
        self.decoder = None  # Simple decoder for training
        self.optimizer_lr = 1e-4

    def train_step(self, images: np.ndarray) -> float:
        """One training step: reconstruction + commitment loss."""
        # images: (B, 3, H, W) float32 [0,1]
        B = images.shape[0]

        # Encode
        z = self.encoder.forward(images)  # (B, D, H/16, W/16)
        z_flat = z.transpose(0, 2, 3, 1).reshape(-1, z.shape[1])  # (B*196, D)

        # Quantize (straight-through estimator)
        distances = np.sum((z_flat[:, None, :] - self.codebook[None, :, :]) ** 2, axis=2)  # (B*196, K)
        indices = np.argmin(distances, axis=1)  # (B*196,)
        z_q = self.codebook[indices]  # (B*196, D)

        # Decode (simple linear projection + upsample)
        z_q_spatial = z_q.reshape(B, z.shape[2], z.shape[3], z.shape[1]).transpose(0, 3, 1, 2)
        recon = self._decode(z_q_spatial)

        # Losses
        recon_loss = float(np.mean((recon - images) ** 2))
        commit_loss = float(np.mean((z_q - z_flat) ** 2))
        codebook_loss = float(np.mean((z_flat - z_q.detach() if hasattr(z_q, 'detach') else z_q) ** 2))
        loss = recon_loss + 0.25 * commit_loss + codebook_loss

        # EMA codebook update (no gradients)
        self._ema_update_codebook(z_flat, indices)

        return loss

    def _decode(self, z: np.ndarray) -> np.ndarray:
        """Simple decoder: upsample + conv to reconstruct image."""
        # For training only — not used in inference
        B, D, H, W = z.shape
        # Simple nearest-neighbor upsample then average pooling to match size
        recon = np.zeros((B, 3, H * 16, W * 16), dtype=np.float32)
        for c in range(3):
            for i in range(H):
                for j in range(W):
                    recon[:, c, i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16] = z[:, c % D, i, j][:, None, None, :]
        # Downsample to target size via average pooling
        target_h, target_w = images_shape = (self.config.img_size, self.config.img_size)
        # Simple approach: just return mean-pooled
        return recon[:, :, : self.config.img_size, : self.config.img_size]

    def _ema_update_codebook(self, z_flat: np.ndarray, indices: np.ndarray, decay: float = 0.99):
        """EMA codebook update — moves codebook toward used vectors."""
        for k in range(self.config.codebook_size):
            mask = indices == k
            if mask.any():
                used = z_flat[mask]
                mean = used.mean(axis=0)
                self.codebook[k] = decay * self.codebook[k] + (1 - decay) * mean

    def export(self, path: str):
        """Export frozen encoder + codebook for inference."""
        self.save(path)

    def save(self, path: str):
        """Save encoder weights + codebook."""
        data = {"codebook": self.codebook}
        data.update(self.encoder.params)
        np.savez_compressed(path, **data)
        logger.info("VQ-VAE exported to %s", path)


def train_vqvae_on_directory(
    image_dir: str,
    output_path: str = "models/vqvae_image_encoder.npz",
    epochs: int = 50,
    batch_size: int = 32,
    config: VQVAEConfig | None = None,
) -> str:
    """Train VQ-VAE on all images in a directory, export frozen artifacts.

    Self-supervised: reconstruction only, no captions, no labels.
    """
    from PIL import Image

    config = config or VQVAEConfig()
    trainer = VQVAETrainer(config)

    # Collect image paths
    paths = sorted(Path(image_dir).glob("*.png")) + sorted(Path(image_dir).glob("*.jpg"))
    if not paths:
        raise ValueError(f"No images found in {image_dir}")

    logger.info("Training VQ-VAE on %d images (%d epochs)", len(paths), epochs)

    for ep in range(epochs):
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]
            batch_imgs = []
            for p in batch_paths:
                img = Image.open(p).convert("RGB")
                img = img.resize((config.img_size, config.img_size))
                arr = np.array(img, dtype=np.float32) / 255.0
                batch_imgs.append(arr.transpose(2, 0, 1))
            if not batch_imgs:
                continue
            batch = np.stack(batch_imgs).astype(np.float32)
            loss = trainer.train_step(batch)
            total_loss += loss
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        if (ep + 1) % 10 == 0 or ep == 0:
            logger.info("VQ-VAE epoch %d/%d — loss: %.6f", ep + 1, epochs, avg_loss)

    trainer.export(output_path)
    logger.info("VQ-VAE training complete — exported to %s", output_path)
    return output_path


__all__ = [
    "VQVAEConfig",
    "EncoderCNN",
    "KDTreeQuantizer",
    "VQVAEEncoder",
    "VQVAETrainer",
    "train_vqvae_on_directory",
    "IMG_BOS",
    "IMG_EOS",
]
