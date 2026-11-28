"""Tests for training.chat_trainer — ChatTrainConfig and ChatTextDataset."""

from __future__ import annotations

import numpy as np
import pytest

from domain.training._internal.chat_trainer import (
    ChatTextDataset,
    ChatTrainConfig,
    _build_vocab,
    build_chat_model,
    train_on_text,
)
from domain.training._internal.slonet import SloTransformer

# ── ChatTrainConfig ────────────────────────────────────────────────────────


class TestChatTrainConfig:
    def test_default(self):
        config = ChatTrainConfig()
        assert config.n_embed == 128
        assert config.n_layer == 4
        assert config.epochs == 10

    def test_custom(self):
        config = ChatTrainConfig(n_embed=64, n_layer=2)
        assert config.n_embed == 64
        assert config.n_layer == 2


# ── ChatTextDataset ────────────────────────────────────────────────────────


class TestChatTextDataset:
    def test_init(self):
        text = "hello world"
        stoi = {"h": 1, "e": 2, "l": 3, "o": 4, " ": 5, "w": 6, "r": 7, "d": 8, "\x00": 0}
        dataset = ChatTextDataset(text, block_size=5, stoi=stoi)
        assert len(dataset) > 0

    def test_get_batch(self):
        text = "hello world " * 10
        stoi = {"h": 1, "e": 2, "l": 3, "o": 4, " ": 5, "w": 6, "r": 7, "d": 8, "\x00": 0}
        dataset = ChatTextDataset(text, block_size=5, stoi=stoi)
        rng = np.random.default_rng(42)
        x, y = dataset.get_batch(4, rng)
        assert x.shape == (4, 5)
        assert y.shape == (4, 5)


# ── _build_vocab ────────────────────────────────────────────────────────────


class TestBuildVocab:
    def test_build_vocab(self):
        pairs = [
            {"user_msg": "hello", "assistant_msg": "world"},
            {"user_msg": "test", "assistant_msg": "data"},
        ]
        stoi, itos = _build_vocab(pairs)
        assert "\x00" in stoi
        assert len(stoi) > 0
        assert len(itos) > 0


# ── train_on_text (raw-text entry — same loop, no User:/Assistant: template) ──


def _text_config(tmp_path, soul_name="test-text"):
    return ChatTrainConfig(
        n_embed=16,
        n_layer=1,
        n_head=2,
        block_size=16,
        dropout=0.0,
        epochs=1,
        lr=1e-3,
        batch_size=8,
        warmup_steps=0,
        eval_interval=1000,
        log_interval=1,
        val_split=0.1,
        checkpoint_dir=str(tmp_path),
        soul_name=soul_name,
    )


class TestBuildChatModel:
    """The shared constructor — a distillation student built from the same
    config as a teacher must be parameter-for-parameter architecture-identical
    (init-from-teacher weight copies zip the parameter lists)."""

    def test_matches_config(self, tmp_path):
        config = _text_config(tmp_path, "test-build")
        model = build_chat_model(config, vocab_size=68)
        assert isinstance(model, SloTransformer)
        dims = [p.data.shape for p in model.parameters()]
        assert all(len(d) >= 1 for d in dims)
        # embedding table is [vocab, n_embed]
        assert dims[0] == (68, config.n_embed)

    def test_same_config_same_architecture(self, tmp_path):
        config = _text_config(tmp_path, "test-build2")
        a = build_chat_model(config, vocab_size=40)
        b = build_chat_model(config, vocab_size=40)
        assert [p.data.shape for p in a.parameters()] == [p.data.shape for p in b.parameters()]


class TestTrainOnText:
    def test_trains_on_raw_text_without_template(self, tmp_path):
        """Raw text in → SloTransformer out; vocab is EXACTLY the text's chars.

        The template assertion is the point: train_chat_model formats pairs as
        'User: …\\nAssistant: …' — if train_on_text routed through that path,
        stoi would gain chars the raw text never contains (uppercase U, ':',
        etc.). This is the entry distillation's in-domain teacher needs: our
        corpus is plain text, and the corpus spec filters template
        contamination out — the training entry must not add it back.
        """
        text = "hello world " * 30
        config = _text_config(tmp_path)
        model, meta = train_on_text(text, config)

        assert isinstance(model, SloTransformer)
        ckpt = tmp_path / "test-text.soul"
        assert ckpt.exists()
        assert meta["checkpoint"] == str(ckpt)
        # vocab == raw text chars only (+ pad) — no template chars injected
        assert set(meta["stoi"]) == set(text) | {"\x00"}
        assert meta["vocab_size"] == len(set(text)) + 1
        assert meta["num_chars"] == len(text)
        assert meta["total_steps"] > 0
        assert np.isfinite(meta["final_loss"])

    def test_empty_text_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No training text"):
            train_on_text("", _text_config(tmp_path))

    def test_metadata_contract_matches_pair_entry(self, tmp_path):
        """Same keys as train_chat_model's metadata — consumers read either."""
        _, meta = train_on_text("abcdefghij " * 20, _text_config(tmp_path, "test-text2"))
        for key in (
            "checkpoint",
            "final_loss",
            "best_loss",
            "vocab_size",
            "epochs_completed",
            "total_steps",
            "train_losses",
            "stoi",
            "itos",
            "num_chars",
        ):
            assert key in meta, f"missing metadata key: {key}"
