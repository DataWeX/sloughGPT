"""Mapped KV state — file-backed paged K/V storage.

One memory-mapped file holds K/V blocks. A dict maps
``(layer_idx, block_index)`` -> file offset for O(1) block lookup.
A uint32 FAT chains blocks per layer by block index.

Interface matches :class:`KVState` exactly — ``update`` /
``get_blocks`` / ``add_tokens`` / ``reset`` — so the decode engine
consumes blocks identically whether state lives in RAM or mmap.
"""

from __future__ import annotations

import mmap
import os
import struct
from array import array
from typing import Any

import numpy as np

_HEADER = 512
_FAT_FREE = 0xFFFFFFFF  # sentinel: block not in any chain / end of chain


class MappedKVState:
    """File-backed paged KV state backed by mmap + uint32 FAT.

    Block data lives in a memory-mapped file. The hash map
    ``(layer_idx, block_index) -> file offset`` lives in RAM, as does
    the uint32 FAT chain array. Block payloads are read/written through
    the mmap (zero-copy views where possible).
    """

    __slots__ = (
        "_path",
        "_fd",
        "_mm",
        "_n_layers",
        "_block_size",
        "_head_dim",
        "_n_heads",
        "_max_blocks",
        "_block_elems",
        "_block_bytes",
        "_fat_offset",
        "_data_offset",
        "_fat",
        "_map",
        "_heads",
        "_tails",
        "_lens",
        "_free",
        "_token_ids",
        "_paged_len",
    )

    def __init__(
        self,
        path: str,
        n_layers: int,
        n_heads: int = 0,
        head_dim: int = 0,
        block_size: int = 64,
        max_blocks: int = 100000,
    ) -> None:
        self._path = path
        self._n_layers = n_layers
        self._block_size = block_size
        self._head_dim = head_dim
        self._n_heads = n_heads
        self._max_blocks = max_blocks

        self._block_elems = 2 * n_heads * block_size * head_dim  # K + V floats
        self._block_bytes = self._block_elems * 4
        self._fat_offset = _HEADER
        self._data_offset = _HEADER + max_blocks * 4
        self._total = self._data_offset + max_blocks * self._block_bytes

        self._fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        size = os.fstat(self._fd).st_size
        if size < self._total:
            os.ftruncate(self._fd, self._total)
        self._mm = mmap.mmap(self._fd, self._total)

        # uint32 FAT: fat[block_index] = next block index or _FAT_FREE
        self._fat = array("I", bytes(self._mm[self._fat_offset : self._data_offset]))
        # In-RAM hash map: (layer_idx, block_index) -> file offset
        self._map: dict[tuple[int, int], int] = {}
        # Per-layer chain: head block index, tail block index, block count
        self._heads: list[int] = [-1] * n_layers
        self._tails: list[int] = [-1] * n_layers
        self._lens: list[int] = [0] * n_layers
        # Free block index stack (LIFO)
        self._free: list[int] = list(range(max_blocks))
        # Generated-token state
        self._token_ids: list[int] = []
        self._paged_len = 0

    # -- block address / FAT helpers -----------------------------------------

    def _block_offset(self, block_index: int) -> int:
        return self._data_offset + block_index * self._block_bytes

    def _fat_read(self, i: int) -> int:
        return self._fat[i]

    def _fat_write(self, i: int, val: int) -> None:
        self._fat[i] = val & 0xFFFFFFFF

    # -- KVState-compatible interface ---------------------------------------

    @property
    def n_layers(self) -> int:
        return self._n_layers

    @property
    def seq_len(self) -> int:
        return self._paged_len

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def is_paged(self) -> bool:
        return self._n_heads > 0

    @property
    def tokens(self) -> list[int]:
        return list(self._token_ids)

    @property
    def token_ids(self) -> list[int]:
        return list(self._token_ids)

    @property
    def position(self) -> int:
        return len(self._token_ids)

    def add_tokens(self, ids: int | list[int]) -> None:
        """Record generated token ids on the decode state."""
        if isinstance(ids, int):
            self._token_ids.append(ids)
        else:
            self._token_ids.extend(ids)

    extend_tokens = add_tokens

    def prefix_match(self, ids: list[int]) -> int:
        """Shared prefix length between ``ids`` and the stored token state."""
        n = 0
        for a, b in zip(self._token_ids, ids, strict=False):
            if a != b:
                break
            n += 1
        return n

    def update(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> None:
        """Append new K, V to the block list. No concat — no return value.

        Requires paged mode (n_heads > 0).
        """
        if self._n_heads == 0:
            raise ValueError(
                "MappedKVState is paged only; requires n_heads > 0"
            )
        n_new = k.shape[1]
        bs = self._block_size
        pos = 0
        while pos < n_new:
            take = min(bs - (self._paged_len % bs), n_new - pos)
            if not self._free:
                raise RuntimeError("MappedKVState: block budget exhausted")
            bi = self._free.pop()

            elems_per = self._n_heads * self._block_size * self._head_dim
            data = np.concatenate(
                [k[:, pos : pos + take], v[:, pos : pos + take]], axis=0
            )
            # Pad to a full block if this is a partial tail block
            if take < bs:
                pad = bs - take
                data = np.concatenate(
                    [data, np.zeros((data.shape[0], pad), dtype=np.float32)], axis=1
                )
            arr = np.frombuffer(
                self._mm,
                dtype=np.float32,
                count=self._block_elems,
                offset=self._block_offset(bi),
            )
            arr[:] = data.ravel()

            self._fat_write(bi, _FAT_FREE)
            self._map[(layer_idx, bi)] = self._block_offset(bi)

            # Chain into layer's FAT list
            if self._heads[layer_idx] == -1:
                self._heads[layer_idx] = bi
                self._tails[layer_idx] = bi
            else:
                self._fat_write(self._tails[layer_idx], bi)
                self._tails[layer_idx] = bi
            self._lens[layer_idx] += 1
            self._paged_len += take
            pos += take

    def get_blocks(
        self, layer_idx: int
    ) -> tuple[list[np.ndarray], list[np.ndarray], int]:
        """Return (k_blocks, v_blocks, n_valid_tokens)."""
        if self._n_heads == 0:
            return [], [], 0
        k_blocks: list[np.ndarray] = []
        v_blocks: list[np.ndarray] = []
        elems_per = self._n_heads * self._block_size * self._head_dim
        bi = self._heads[layer_idx]
        while bi != -1:
            off = self._block_offset(bi)
            full = np.frombuffer(
                self._mm, dtype=np.float32, count=self._block_elems, offset=off
            )
            k_blocks.append(
                full[:elems_per]
                .copy()
                .reshape(self._n_heads, self._block_size, self._head_dim)
            )
            v_blocks.append(
                full[elems_per:]
                .copy()
                .reshape(self._n_heads, self._block_size, self._head_dim)
            )
            bi = self._fat_read(bi)
        return k_blocks, v_blocks, self._paged_len

    def reset(self) -> None:
        """Clear paged blocks and the token state."""
        self._heads = [-1] * self._n_layers
        self._tails = [-1] * self._n_layers
        self._lens = [0] * self._n_layers
        self._free = list(range(self._max_blocks))
        self._map.clear()
        self._paged_len = 0
        self._token_ids = []

    def close(self) -> None:
        """Flush FAT and close the mmap / file descriptor."""
        # Persist FAT to the mmap backing file
        fat_bytes = self._fat.tobytes()
        self._mm[self._fat_offset : self._data_offset] = fat_bytes
        self._mm.close()
        os.close(self._fd)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
