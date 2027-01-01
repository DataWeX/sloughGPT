"""Regression tests for ``SloughGPTTrainer.generate`` and learning.

Two defects pinned here:

1. ``SloughGPTTrainer.generate`` omitted ``eos_token`` on the char-level path,
   so ``SloughGPTModel.generate``'s legacy default ``eos_token=0`` applied. In
   a character vocabulary token 0 is a real character, so generation stopped
   after one token instead of continuing.
2. The model learns when the epoch budget covers enough steps. ``max_steps``
   caps the budget and does not extend it, so a tiny corpus with ``epochs=1``
   trains only a handful of steps. These tests train with a sufficient budget
   and assert both learning and full-length generation.
"""

import numpy as np

from domain.models import SloughGPTModel
from domain.training._internal.train_pipeline import SloughGPTTrainer, TrainerConfig

REPEATED = "the cat sat on the mat. " * 200


def _build(tmp_path, max_steps=300, **overrides):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(REPEATED, encoding="utf-8")
    cfg = TrainerConfig(
        vocab_size=0,
        n_embed=64,
        n_layer=2,
        n_head=4,
        block_size=64,
        dropout=0.0,
        batch_size=32,
        epochs=1000,  # budget must reach max_steps; max_steps only caps it
        max_steps=max_steps,
        learning_rate=1e-3,
        warmup_steps=10,
        min_lr=1e-5,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_interval=100000,
        eval_interval=100000,
        checkpoint_interval=100000,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return SloughGPTTrainer(data_path=str(corpus), config=cfg)


def test_generate_passes_eos_none_on_char_path(tmp_path, monkeypatch):
    tr = _build(tmp_path, max_steps=1, n_embed=16, n_layer=1, n_head=2, block_size=16, batch_size=4)
    captured = {}

    def fake_generate(self, input_ids, *args, **kwargs):
        captured.update(kwargs)
        captured["input_ids"] = np.asarray(input_ids)
        return np.asarray(input_ids)

    monkeypatch.setattr(SloughGPTModel, "generate", fake_generate)
    out = tr.generate("hello", max_tokens=5, temperature=0.0)
    assert captured.get("eos_token") is None, (
        "char-level generate must not inherit the eos_token=0 default "
        "(token 0 is a real character in a char vocab)"
    )
    assert captured["max_new_tokens"] == 5
    ids = captured["input_ids"][0]
    assert out == "".join(tr.itos.get(int(t), "?") for t in ids)


def test_generate_passes_sampling_controls(tmp_path, monkeypatch):
    tr = _build(tmp_path, max_steps=1, n_embed=16, n_layer=1, n_head=2, block_size=16, batch_size=4)
    captured = {}

    def fake_generate(self, input_ids, *args, **kwargs):
        captured.update(kwargs)
        return np.asarray(input_ids)

    monkeypatch.setattr(SloughGPTModel, "generate", fake_generate)
    tr.generate("hello", max_tokens=5, temperature=0.9, top_k=10, top_p=0.9, repetition_penalty=1.2)
    assert captured["top_k"] == 10
    assert captured["top_p"] == 0.9
    assert captured["repetition_penalty"] == 1.2
    assert captured["eos_token"] is None


def test_generate_sampling_defaults_match_model(tmp_path, monkeypatch):
    tr = _build(tmp_path, max_steps=1, n_embed=16, n_layer=1, n_head=2, block_size=16, batch_size=4)
    captured = {}

    def fake_generate(self, input_ids, *args, **kwargs):
        captured.update(kwargs)
        return np.asarray(input_ids)

    monkeypatch.setattr(SloughGPTModel, "generate", fake_generate)
    tr.generate("hello", max_tokens=5)
    # Defaults preserve the model's effective defaults (no behaviour change).
    assert captured["top_k"] == 40
    assert captured["top_p"] == 0.95
    assert captured["repetition_penalty"] == 1.0


def test_trainer_learns_and_generates_full_continuation(tmp_path):
    np.random.seed(0)
    tr = _build(tmp_path, n_embed=96, n_layer=2, n_head=4)
    tr.train()
    tr.model.eval()

    ids = np.array([[tr.stoi[c] for c in REPEATED[:400]]], dtype=np.int64)
    logits, loss = tr.model.forward(ids[:, :-1], ids[:, 1:])
    acc = (logits.data.argmax(-1) == ids[:, 1:]).mean()
    assert float(loss.data) < 1.2, f"loss did not converge: {float(loss.data)}"
    assert float(acc) > 0.8, f"next-token accuracy too low: {float(acc)}"

    prompt = "the cat"
    out = tr.generate(prompt, max_tokens=30, temperature=0.0)
    assert out.startswith(prompt)
    assert len(out) == len(prompt) + 30, (
        f"generation truncated to {len(out) - len(prompt)} new tokens: {out!r}"
    )
    assert "sat" in out
