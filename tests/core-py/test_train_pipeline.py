"""Tests for domain.training._internal.train_pipeline.py (100% coverage target)."""

import json
import logging
import math
import os
import sys
import threading
import time
import warnings

import numpy as np
import pytest

from domain.training._internal import train_pipeline as tp
from domain.training._internal.lr_schedulers import create_scheduler
from domain.training._internal.slonet import SloAdam, SloAdamW
from domain.training._internal.train_pipeline import (
    CheckpointManager,
    SloughGPTTrainer,
    TextDataset,
    TrainerConfig,
    _build_training_state_metadata,
    _load_soul_checkpoint,
    _make_json_safe,
    _parse_training_state_metadata,
    prepare_data,
)

DATA_TEXT = (
    "the quick brown fox jumps over the lazy dog and runs across the meadow "
    "again and again while the dog sleeps soundly in the warm sun all day "
    "long. " * 8
)


@pytest.fixture
def data_path(tmp_path):
    p = tmp_path / "corpus.txt"
    p.write_text(DATA_TEXT, encoding="utf-8")
    return str(p)


def tiny_config(tmp_path, **overrides):
    cfg = TrainerConfig(
        vocab_size=0,
        n_embed=16,
        n_layer=1,
        n_head=2,
        block_size=8,
        dropout=0.0,
        batch_size=2,
        epochs=1,
        max_steps=None,
        gradient_accumulation_steps=1,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_interval=1,
        eval_interval=1000,
        checkpoint_interval=1000,
        warmup_steps=1,
        min_lr=1e-5,
        max_checkpoints=5,
        scheduler_type="cosine",
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def make_trainer(data_path, cfg):
    return SloughGPTTrainer(data_path, config=cfg)


# =============================================================================
# TextDataset
# =============================================================================


class TestTextDataset:
    def test_init_list_converts_to_int64(self):
        ds = TextDataset([1, 2, 3, 4, 5], block_size=2)
        assert ds.data.dtype == np.int64
        assert list(ds.data) == [1, 2, 3, 4, 5]

    def test_init_ndarray_passthrough(self):
        arr = np.array([1, 2, 3], dtype=np.float32)
        ds = TextDataset(arr, block_size=2)
        assert ds.data is arr

    def test_len(self):
        ds = TextDataset(list(range(10)), block_size=3)
        assert len(ds) == 7

    def test_len_short_data_floor_at_zero(self):
        ds = TextDataset(list(range(2)), block_size=5)
        assert len(ds) == 0

    def test_getitem_windows(self):
        ds = TextDataset(list(range(6)), block_size=3)
        x, y = ds[1]
        assert list(x) == [1, 2, 3]
        assert list(y) == [2, 3, 4]


# =============================================================================
# prepare_data
# =============================================================================


class TestPrepareData:
    def test_single_path(self, data_path):
        data, n_chars, stoi, itos = prepare_data(data_path, block_size=8)
        assert isinstance(data, np.ndarray)
        assert data.dtype == np.int64
        assert len(data) == len(DATA_TEXT)
        assert n_chars == len(set(DATA_TEXT))
        assert sorted(stoi) == sorted(set(DATA_TEXT))
        assert itos == dict(enumerate(sorted(set(DATA_TEXT))))

    def test_datasets_dir_fallback(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        d = tmp_path / "data" / "corpus2"
        d.mkdir(parents=True)
        (d / "input.txt").write_text(DATA_TEXT, encoding="utf-8")
        data, n_chars, stoi, itos = prepare_data("corpus2", block_size=8)
        assert len(data) == len(DATA_TEXT)
        assert n_chars == len(set(DATA_TEXT))

    def test_list_with_ratios(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        a = tmp_path / "data" / "a"
        b = tmp_path / "data" / "b"
        a.mkdir(parents=True)
        b.mkdir(parents=True)
        a_text = "".join(chr(65 + i) for i in range(12)) * 40
        b_text = "".join(chr(75 + i) for i in range(12)) * 40
        (a / "input.txt").write_text(a_text, encoding="utf-8")
        (b / "input.txt").write_text(b_text, encoding="utf-8")
        data, n_chars, stoi, itos = prepare_data([("a", 0.5), ("b", 1.0)], block_size=8)
        assert len(data) == int(len(a_text) * 0.5) + len(b_text)
        assert n_chars == len(set(a_text + b_text))

    def test_list_with_ratios_missing_dataset_warns(self, tmp_path, monkeypatch, caplog):
        monkeypatch.chdir(tmp_path)
        a = tmp_path / "data" / "a"
        a.mkdir(parents=True)
        (a / "input.txt").write_text(DATA_TEXT, encoding="utf-8")
        data, n_chars, stoi, itos = prepare_data([("a", 1.0), ("missing", 0.5)], block_size=8)
        assert len(data) == len(DATA_TEXT)
        assert any("not found" in r.message for r in caplog.records)

    def test_list_with_ratios_no_valid_raises(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="No valid datasets found"):
            prepare_data([("missing", 1.0)], block_size=8)

    def test_list_with_ratios_accepts_explicit_file_paths(self, tmp_path, monkeypatch):
        """Curriculum mixes carry file paths, not dataset names (card 20261115_081635).

        The tuple branch used to resolve only ``data/<name>/input.txt``, so
        every explicit path warned "not found" and a real curriculum run died
        with "No valid datasets found". Explicit path wins, dataset-dir
        fallback second — same precedence as the str branch.
        """
        monkeypatch.chdir(tmp_path)
        a = tmp_path / "corpus_a.txt"
        b = tmp_path / "corpus_b.txt"
        a_text = "".join(chr(65 + i) for i in range(12)) * 40
        b_text = "".join(chr(75 + i) for i in range(12)) * 40
        a.write_text(a_text, encoding="utf-8")
        b.write_text(b_text, encoding="utf-8")
        data, n_chars, stoi, itos = prepare_data(
            [("corpus_a.txt", 0.5), ("corpus_b.txt", 1.0)], block_size=8
        )
        assert len(data) == int(len(a_text) * 0.5) + len(b_text)
        assert n_chars == len(set(a_text + b_text))

    def test_list_with_ratios_mixes_dataset_dir_and_file_path(self, tmp_path, monkeypatch):
        """Replay mixes join completed-stage file paths with dataset names."""
        monkeypatch.chdir(tmp_path)
        d = tmp_path / "data" / "a"
        d.mkdir(parents=True)
        a_text = DATA_TEXT
        (d / "input.txt").write_text(a_text, encoding="utf-8")
        f = tmp_path / "stage1.txt"
        b_text = DATA_TEXT[:256]
        f.write_text(b_text, encoding="utf-8")
        data, _n, _stoi, _itos = prepare_data([("a", 0.5), ("stage1.txt", 0.5)], block_size=8)
        assert len(data) == int(len(a_text) * 0.5) + int(len(b_text) * 0.5)

    def test_list_with_ratios_jsonl_extracts_text_field(self, tmp_path, monkeypatch):
        """A .jsonl member of a mix contributes its records' text, not JSON."""
        import json as _json

        monkeypatch.chdir(tmp_path)
        recs = [{"text": "hello world " * 20}, {"other": "skip"}, {"text": "tail"}]
        f = tmp_path / "corpus.jsonl"
        f.write_text("\n".join(_json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        data, n_chars, stoi, _itos = prepare_data([("corpus.jsonl", 1.0)], block_size=8)
        chars = set(stoi)
        assert {"h", "e", "l", "o", " ", "w", "r", "d", "t", "a", "i"} <= chars
        assert "{" not in chars and '"' not in chars  # never the JSON syntax
        assert len(data) == len("hello world " * 20 + "\n" + "tail")

    def test_plain_list_accepts_explicit_file_paths(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        f = tmp_path / "direct_list.txt"
        f.write_text(DATA_TEXT, encoding="utf-8")
        data, n_chars, stoi, itos = prepare_data(["direct_list.txt"], block_size=8)
        assert len(data) == len(DATA_TEXT)

    def test_plain_list(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        a = tmp_path / "data" / "a"
        b = tmp_path / "data" / "b"
        a.mkdir(parents=True)
        b.mkdir(parents=True)
        a_text = DATA_TEXT
        b_text = DATA_TEXT[:256]
        (a / "input.txt").write_text(a_text, encoding="utf-8")
        (b / "input.txt").write_text(b_text, encoding="utf-8")
        data, n_chars, stoi, itos = prepare_data(["a", "b"], block_size=8)
        assert len(data) == len(a_text) + len(b_text)

    def test_plain_list_missing_skipped(self, tmp_path, monkeypatch, caplog):
        monkeypatch.chdir(tmp_path)
        a = tmp_path / "data" / "a"
        a.mkdir(parents=True)
        (a / "input.txt").write_text(DATA_TEXT, encoding="utf-8")
        data, n_chars, stoi, itos = prepare_data(["a", "nope"], block_size=8)
        assert len(data) == len(DATA_TEXT)
        assert any("not found" in r.message for r in caplog.records)

    def test_feed_source_loads_live_corpus(self, tmp_path, monkeypatch):
        from domain.training._internal import training_feed as tf

        seed_pairs = [
            {
                "messages": [
                    {"role": "user", "content": "can the model read from a live feed?"},
                    {
                        "role": "assistant",
                        "content": "yes, the training flow accepts a feed url or feed:source",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "how does the offset cursor behave across pages?"},
                    {
                        "role": "assistant",
                        "content": "each page reports next_offset so consumers resume where they stopped",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "what happens when the corpus grows mid training?"},
                    {
                        "role": "assistant",
                        "content": "the sampler refreshes on a timer and ingests new records",
                    },
                ]
            },
        ]
        corpus = tmp_path / "data" / "api_conversations" / "corpus.jsonl"
        corpus.parent.mkdir(parents=True)
        corpus.write_text("\n".join(json.dumps(r) for r in seed_pairs) + "\n", encoding="utf-8")
        monkeypatch.setattr(tf, "_REPO_ROOT", tmp_path)

        data, n_chars, stoi, itos = prepare_data("feed:api-conversations", block_size=16)
        expected_text = tf.load_feed_text("feed:api-conversations")
        assert isinstance(data, np.ndarray)
        assert data.dtype == np.int64
        assert len(data) == len(expected_text)
        assert n_chars == len(set(expected_text))
        assert stoi == {c: i for i, c in enumerate(sorted(set(expected_text)))}


# =============================================================================
# prepare_data — JSONL datasets (train-on-dataset, card 20261104_165743)
# =============================================================================


class TestPrepareDataJsonl:
    """A ``.jsonl`` corpus yields its records' ``text`` joined by newlines.

    Cached datasets (e.g. tinyshakespeare, 32,777 records) are JSONL with a
    ``text`` field per record — the trainer must read the text, never the
    JSON syntax around it.
    """

    TEXT_A = (
        "the quick brown fox jumps over the lazy dog and runs across the meadow "
        "again and again while the dog sleeps soundly in the warm sun all day long. "
    )
    TEXT_B = (
        "pack my box with five dozen liquor jugs sphinx of black quartz judge my vow "
        "how vexingly quick daft zebras jump over the lazy dwarf and the sun sets. "
    )

    def _write_jsonl(self, tmp_path, lines):
        p = tmp_path / "corpus.jsonl"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(p)

    def test_jsonl_reads_text_fields_not_json_syntax(self, tmp_path):
        path = self._write_jsonl(
            tmp_path,
            [json.dumps({"text": self.TEXT_A}), json.dumps({"text": self.TEXT_B})],
        )
        data, n_chars, stoi, itos = prepare_data(path, block_size=8)
        joined = self.TEXT_A + "\n" + self.TEXT_B
        assert len(data) == len(joined)
        assert n_chars == len(set(joined))
        assert stoi == {c: i for i, c in enumerate(sorted(set(joined)))}
        # JSON syntax must not leak into the vocabulary
        for syntax in ("{", "}", '"', ":"):
            assert syntax not in stoi

    def test_jsonl_skips_malformed_lines(self, tmp_path):
        path = self._write_jsonl(
            tmp_path,
            [
                json.dumps({"text": self.TEXT_A}),
                "{not valid json",
                json.dumps({"text": self.TEXT_B}),
            ],
        )
        data, *_ = prepare_data(path, block_size=8)
        joined = self.TEXT_A + "\n" + self.TEXT_B
        assert len(data) == len(joined)

    def test_jsonl_skips_records_without_text_field(self, tmp_path):
        path = self._write_jsonl(
            tmp_path,
            [
                json.dumps({"text": self.TEXT_A}),
                json.dumps({"role": "user", "content": "no text field here"}),
                json.dumps({"text": self.TEXT_B}),
            ],
        )
        data, *_ = prepare_data(path, block_size=8)
        joined = self.TEXT_A + "\n" + self.TEXT_B
        assert len(data) == len(joined)

    def test_jsonl_without_text_fields_reads_raw(self, tmp_path):
        """Grandfathered shapes (pair datasets) keep the pre-existing raw read.

        Only records with a ``text`` field are extracted; a jsonl without
        any trains exactly as it did before this branch existed.
        """
        pairs = [
            json.dumps({"user": "What is AI?", "assistant": "AI is artificial intelligence."})
        ] * 15
        path = self._write_jsonl(tmp_path, pairs)
        raw = "\n".join(pairs) + "\n"
        assert len(raw) >= 200  # passes validate_training_data on the raw read
        data, *_ = prepare_data(path, block_size=8)
        assert len(data) == len(raw)

    def test_empty_jsonl_raises_empty(self, tmp_path):
        p = tmp_path / "corpus.jsonl"
        p.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            prepare_data(str(p), block_size=8)

    def test_txt_path_still_read_raw(self, tmp_path):
        """Regression: plain-text files keep their byte-exact raw read."""
        p = tmp_path / "corpus.txt"
        p.write_text(DATA_TEXT, encoding="utf-8")
        data, n_chars, *_ = prepare_data(str(p), block_size=8)
        assert len(data) == len(DATA_TEXT)
        assert n_chars == len(set(DATA_TEXT))


# =============================================================================
# TrainerConfig
# =============================================================================


class TestTrainerConfig:
    def test_device_auto_defaults_to_cpu(self):
        cfg = TrainerConfig()
        assert cfg.device == "cpu"

    def test_explicit_device_kept(self):
        cfg = TrainerConfig(device="cuda")
        assert cfg.device == "cuda"


# =============================================================================
# _make_json_safe
# =============================================================================


class TestMakeJsonSafe:
    def test_ndarray_to_list(self):
        assert _make_json_safe(np.array([1, 2])) == [1, 2]

    def test_np_integer(self):
        assert _make_json_safe(np.int64(7)) == 7
        assert isinstance(_make_json_safe(np.int64(7)), int)

    def test_np_floating(self):
        assert _make_json_safe(np.float32(1.5)) == 1.5
        assert isinstance(_make_json_safe(np.float32(1.5)), float)

    def test_dict_recursion(self):
        assert _make_json_safe({"a": np.array([1]), "b": {"c": np.int64(2)}}) == {
            "a": [1],
            "b": {"c": 2},
        }

    def test_list_tuple(self):
        assert _make_json_safe([np.array([1]), (np.int64(2),)]) == [[1], [2]]

    def test_nan_to_none(self):
        assert _make_json_safe(float("nan")) is None

    def test_inf_to_none(self):
        assert _make_json_safe(float("inf")) is None

    def test_passthrough(self):
        assert _make_json_safe("hello") == "hello"


# =============================================================================
# _load_soul_checkpoint
# =============================================================================


class TestLoadSoulCheckpoint:
    def _make_profile(self, metadata=None):
        from domain.inference._internal.slo_format import SloProfile

        p = SloProfile(name="assistant")
        if metadata is not None:
            p.metadata = metadata
        return p

    def test_full_training_state(self, monkeypatch, tmp_path):
        from domain.inference._internal import slo_format

        profile = self._make_profile(
            metadata={
                "training_state": {
                    "step": 42,
                    "epoch": 3,
                    "accumulation_step": 1,
                    "optimizer": {"hyperparameters": {"lr": 0.001}},
                    "scheduler": {"last_lr": 0.0001},
                }
            }
        )
        monkeypatch.setattr(slo_format, "load_soul", lambda p: (profile, {"w": 1}))
        result = _load_soul_checkpoint(str(tmp_path / "x.soul"))
        assert result["model_state_dict"] == {"w": 1}
        assert result["step"] == 42
        assert result["epoch"] == 3
        assert result["accumulation_step"] == 1
        assert result["optimizer_state_dict"]["hyperparameters"]["lr"] == 0.001
        assert result["scheduler_state_dict"] == {"last_lr": 0.0001}

    def test_no_metadata(self, monkeypatch, tmp_path):
        from domain.inference._internal import slo_format

        profile = self._make_profile()
        monkeypatch.setattr(slo_format, "load_soul", lambda p: (profile, {"w": 1}))
        result = _load_soul_checkpoint(str(tmp_path / "x.soul"))
        assert result["step"] == 0
        assert result["epoch"] == 0
        assert "optimizer_state_dict" not in result
        assert "scheduler_state_dict" not in result

    def test_training_state_not_dict(self, monkeypatch, tmp_path):
        from domain.inference._internal import slo_format

        profile = self._make_profile(metadata={"training_state": "nope"})
        monkeypatch.setattr(slo_format, "load_soul", lambda p: (profile, {"w": 1}))
        result = _load_soul_checkpoint(str(tmp_path / "x.soul"))
        assert result["step"] == 0
        assert result["epoch"] == 0

    def test_real_save_resolves_state_ref_via_base_dir(self, tmp_path):
        """Phase-2 default write: the header only holds a ``state_ref`` — the
        loader must resolve it from the soul's own directory (base_dir) or the
        resume silently degrades to fresh momentum."""
        from domain.inference._internal.slo_format import SloProfile, save_soul
        from domain.training._internal.slonet import SloLinear, SloNet

        fat_state = {
            "step": 7,
            "epoch": 1,
            "completed_epochs": 1,
            "accumulation_step": 0,
            "optimizer": {
                "type": "SloAdamW",
                "hyperparameters": {"lr": 0.001, "betas": [0.9, 0.999]},
                "state": {
                    "0": {
                        "exp_avg": [[0.25, -0.5], [0.125, 0.75]],
                        "exp_avg_sq": [[0.0625, 0.015625], [0.00390625, 0.5]],
                    },
                },
            },
            "scheduler": {"type": "cosine", "initial_lr": 0.001},
        }
        net = SloNet(layers=[SloLinear(2, 2)], soul_name="RefRes")
        profile = SloProfile(name="RefRes")
        profile.metadata = {"training_state": fat_state}
        soul_path = tmp_path / "ref.soul"
        save_soul(net, str(soul_path), soul_profile=profile)

        result = _load_soul_checkpoint(str(soul_path))
        assert result["step"] == 7
        state = result["optimizer_state_dict"]["state"]
        np.testing.assert_allclose(state["0"]["exp_avg"], [[0.25, -0.5], [0.125, 0.75]])
        np.testing.assert_allclose(
            state["0"]["exp_avg_sq"], [[0.0625, 0.015625], [0.00390625, 0.5]]
        )
        # the ref itself proves the default write stripped the header
        from domain.inference._internal.slo_format import load_soul

        prof, _ = load_soul(str(soul_path))
        opt = prof.metadata["training_state"]["optimizer"]
        assert not opt.get("state") and "state_ref" in opt

    def test_periodic_save_resume_carries_moments(self, data_path, tmp_path):
        """End-to-end journey: a periodic save (moments on) ships a stripped
        header + sibling bytes; the resume bundle resolves the exact moments
        and a real resume continues from them."""
        cfg = tiny_config(tmp_path, max_steps=2, checkpoint_interval=1)
        t1 = make_trainer(data_path, cfg)
        t1.train()
        # non-final save → include_optimizer_state=True (the periodic shape)
        t1.save(str(tmp_path / "periodic"), include_optimizer_state=True)
        periodic = str(tmp_path / "periodic.soul")

        from domain.inference._internal.slo_format import load_soul

        prof, _ = load_soul(periodic)
        opt = prof.metadata["training_state"]["optimizer"]
        assert not opt.get("state"), "periodic header still embeds moments"
        assert "state_ref" in opt
        assert os.path.exists(periodic + ".optimizer.dat")

        bundle = CheckpointManager.load_from_path(periodic)
        moments = bundle["optimizer_state_dict"]["state"]
        flat = [v for entry in moments.values() for v in entry.values()]
        assert flat, "moments lost on the stripped-header save"
        assert any(np.any(np.asarray(v) != 0) for v in flat), "moments all zero"

        t2 = make_trainer(data_path, tiny_config(tmp_path, max_steps=4))
        r = t2.train(resume=True, resume_path=periodic)
        assert r.global_step == 4
        assert t2.global_step == 4


# =============================================================================
# _build_training_state_metadata
# =============================================================================


class TestBuildTrainingStateMetadata:
    def test_no_optimizer_no_scheduler(self):
        state = _build_training_state_metadata(step=5, epoch=1, accumulation_step=2)
        assert state == {
            "step": 5,
            "epoch": 1,
            "completed_epochs": 0,
            "accumulation_step": 2,
        }

    def test_completed_epochs_passed_through(self):
        state = _build_training_state_metadata(step=5, epoch=1, completed_epochs=4)
        assert state["completed_epochs"] == 4

    def test_with_optimizer_and_params(self):
        opt = SloAdam(lr=0.001, weight_decay=0.01)
        params = [np.array([1.0, 2.0])]
        state = _build_training_state_metadata(optimizer=opt, params=params, step=1, epoch=0)
        assert state["step"] == 1
        assert "optimizer" in state
        assert set(state["optimizer"]) == {"hyperparameters", "t", "state"}

    def test_with_optimizer_no_params(self):
        opt = SloAdam(lr=0.001, weight_decay=0.0)
        state = _build_training_state_metadata(optimizer=opt)
        assert "optimizer" in state

    def test_optimizer_state_excluded(self):
        opt = SloAdam(lr=0.001, weight_decay=0.01)
        params = [np.array([1.0, 2.0])]
        state = _build_training_state_metadata(
            optimizer=opt, params=params, step=1, epoch=0, include_optimizer_state=False
        )
        assert "optimizer" in state
        assert set(state["optimizer"]) == {"hyperparameters", "t"}
        assert "state" not in state["optimizer"]

    def test_optimizer_state_excluded_non_dict_state(self):
        class _Strange:
            def state_dict(self, params=None):
                return ["not", "a", "dict"]

        state = _build_training_state_metadata(optimizer=_Strange(), include_optimizer_state=False)
        assert state["optimizer"] == ["not", "a", "dict"]

    def test_optimizer_state_dict_raises_skipped(self):
        class _Boom:
            def state_dict(self, params=None):
                raise RuntimeError("no")

        state = _build_training_state_metadata(optimizer=_Boom())
        assert "optimizer" not in state

    def test_scheduler_state_dict(self):
        opt = SloAdam(lr=0.001, weight_decay=0.0)
        sched = create_scheduler(
            opt, scheduler_type="cosine", total_steps=10, warmup_steps=1, min_lr=1e-5
        )
        state = _build_training_state_metadata(scheduler=sched)
        assert "scheduler" in state

    def test_scheduler_state_dict_raises_skipped(self):
        class _Boom:
            def state_dict(self):
                raise RuntimeError("no")

        state = _build_training_state_metadata(scheduler=_Boom())
        assert "scheduler" not in state

    def test_initial_lr_overrides_optimizer_hyperparameters(self):
        """initial_lr replaces the scheduler-decayed lr in optimizer hyperparameters."""
        opt = SloAdam(lr=0.0, weight_decay=0.0)  # decayed lr = 0
        params = [np.array([1.0, 2.0])]
        state = _build_training_state_metadata(
            optimizer=opt,
            params=params,
            step=10,
            epoch=2,
            initial_lr=0.003,
        )
        assert state["optimizer"]["hyperparameters"]["lr"] == 0.003

    def test_initial_lr_stored_in_scheduler(self):
        """initial_lr is persisted in scheduler state for resume."""
        opt = SloAdam(lr=0.001, weight_decay=0.0)
        sched = create_scheduler(
            opt, scheduler_type="cosine", total_steps=100, warmup_steps=10, min_lr=1e-5
        )
        state = _build_training_state_metadata(
            scheduler=sched,
            initial_lr=0.003,
        )
        assert state["scheduler"]["initial_lr"] == 0.003

    def test_initial_lr_backward_compatible(self):
        """Omitting initial_lr preserves the (possibly decayed) optimizer lr."""
        opt = SloAdam(lr=0.0, weight_decay=0.0)
        params = [np.array([1.0, 2.0])]
        state = _build_training_state_metadata(optimizer=opt, params=params)
        assert state["optimizer"]["hyperparameters"]["lr"] == 0.0


# =============================================================================
# _parse_training_state_metadata
# =============================================================================


class TestParseTrainingStateMetadata:
    def test_empty(self):
        result = _parse_training_state_metadata({})
        assert result["step"] == 0
        assert result["epoch"] == 0
        assert result["accumulation_step"] == 0

    def test_optimizer_with_state_arrays(self):
        raw = {
            "training_state": {
                "step": 7,
                "epoch": 2,
                "accumulation_step": 0,
                "optimizer": {
                    "hyperparameters": {"lr": 0.001},
                    "state": {"param_0": {"m": [1.0, 2.0], "v": [0.5, 0.5]}},
                },
            }
        }
        result = _parse_training_state_metadata(raw)
        assert result["step"] == 7
        m = result["optimizer"]["state"]["param_0"]["m"]
        assert m.dtype == np.float64
        assert list(m) == [1.0, 2.0]
        assert list(result["optimizer"]["state"]["param_0"]["v"]) == [0.5, 0.5]

    def test_scheduler_present(self):
        raw = {
            "training_state": {
                "scheduler": {"last_lr": [0.0001]},
            }
        }
        result = _parse_training_state_metadata(raw)
        assert result["scheduler"] == {"last_lr": [0.0001]}

    def test_opt_raw_not_dict(self):
        raw = {"training_state": {"optimizer": "nope"}}
        result = _parse_training_state_metadata(raw)
        assert "optimizer" not in result

    def test_scalar_states_untouched(self):
        raw = {"training_state": {"optimizer": {"state": {"param_0": {"v": 3}}}}}
        result = _parse_training_state_metadata(raw)
        assert result["optimizer"]["state"]["param_0"]["v"] == 3


# =============================================================================
# CheckpointManager
# =============================================================================


def _manager(tmp_path):
    return CheckpointManager(str(tmp_path / "ck"))


class TestCheckpointManager:
    def test_init_creates_dir(self, tmp_path):
        m = CheckpointManager(str(tmp_path / "newdir"))
        assert m.checkpoint_dir.is_dir()

    def test_load_from_path_missing(self, tmp_path, caplog):
        m = _manager(tmp_path)
        assert m.load_from_path(str(tmp_path / "nope.soul")) is None
        assert any("not found" in r.message for r in caplog.records)

    def test_load_from_path_soul(self, data_path, tmp_path):
        m = _manager(tmp_path)
        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "ck" / "model")
        t.save(out)
        bundle = m.load_from_path(out + ".soul")
        assert "model_state_dict" in bundle

    def test_load_from_path_npz(self, tmp_path, monkeypatch):
        from domain.training._internal.slonet import save_checkpoint_npz

        m = _manager(tmp_path)
        path = str(m.checkpoint_dir / "step_7.npz")
        save_checkpoint_npz(path, {"w": np.array([1.0, 2.0])}, {"step": 7})
        bundle = m.load_from_path(path)
        assert bundle["step"] == 7

    def test_load_from_path_pt_rejected(self, tmp_path, caplog):
        m = _manager(tmp_path)
        p = tmp_path / "legacy.pt"
        p.write_bytes(b"x")
        assert m.load_from_path(str(p)) is None
        assert any("Unsupported checkpoint format" in r.message for r in caplog.records)

    def test_is_resumable_true_for_soul_and_npz(self, tmp_path):
        _manager(tmp_path)
        (tmp_path / "ck" / "model.soul").write_bytes(b"x")
        (tmp_path / "ck" / "model.npz").write_bytes(b"x")
        assert CheckpointManager.is_resumable(str(tmp_path / "ck" / "model.soul"))
        assert CheckpointManager.is_resumable(str(tmp_path / "ck" / "model.npz"))

    def test_is_resumable_false_for_missing_and_unsupported(self, tmp_path):
        _manager(tmp_path)
        (tmp_path / "ck" / "notes.txt").write_text("not a checkpoint")
        assert CheckpointManager.is_resumable(str(tmp_path / "ck" / "model.soul")) is False
        assert CheckpointManager.is_resumable(str(tmp_path / "ck" / "model.pt")) is False
        assert CheckpointManager.is_resumable(str(tmp_path / "ck" / "notes.txt")) is False
        assert CheckpointManager.is_resumable(str(tmp_path / "ck")) is False

    def test_load_latest_none(self, tmp_path):
        m = _manager(tmp_path)
        assert m.load_latest() is None

    def test_latest_path_none(self, tmp_path):
        m = _manager(tmp_path)
        assert m.latest_path() is None

    def test_latest_path_picks_newest(self, data_path, tmp_path):
        m = _manager(tmp_path)
        t = make_trainer(data_path, tiny_config(tmp_path))
        for ts in (1_700_000_000, 1_700_000_002):
            out = str(tmp_path / "ck" / f"model_{ts}")
            t.save(out)
        old = tmp_path / "ck" / "step_9.pt"
        old.write_bytes(b"x")
        os.utime(old, (100, 100))
        assert m.latest_path() == str(tmp_path / "ck" / "model_1700000002.soul")

    def test_latest_path_ignores_non_checkpoints(self, tmp_path):
        m = _manager(tmp_path)
        (tmp_path / "ck" / "notes.txt").write_text("not a checkpoint")
        assert m.latest_path() is None

    def test_load_latest_picks_newest(self, data_path, tmp_path, monkeypatch):
        m = _manager(tmp_path)
        t = make_trainer(data_path, tiny_config(tmp_path))
        for ts in (1_700_000_000, 1_700_000_002):
            out = str(tmp_path / "ck" / f"model_{ts}")
            t.save(out)
        old = tmp_path / "ck" / "step_9.pt"
        old.write_bytes(b"x")
        os.utime(old, (100, 100))
        bundle = m.load_latest()
        assert bundle is not None
        assert "model_state_dict" in bundle

    def test_latest_valid_path_skips_corrupt_newest(self, data_path, tmp_path, caplog):
        m = _manager(tmp_path)
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.save(str(tmp_path / "ck" / "model_100"))
        corrupt = tmp_path / "ck" / "model_200.soul"
        corrupt.write_bytes(b"not a soul file")
        os.utime(corrupt, (int(time.time()) + 1000, int(time.time()) + 1000))
        with caplog.at_level(logging.WARNING, logger="slo.trainer"):
            path = m.latest_valid_path()
        assert path == str(tmp_path / "ck" / "model_100.soul")
        assert any("Skipping unreadable checkpoint" in r.message for r in caplog.records)

    def test_load_latest_skips_corrupt_newest(self, data_path, tmp_path, caplog):
        m = _manager(tmp_path)
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.save(str(tmp_path / "ck" / "model_100"))
        corrupt = tmp_path / "ck" / "model_200.soul"
        corrupt.write_bytes(b"not a soul file")
        os.utime(corrupt, (int(time.time()) + 1000, int(time.time()) + 1000))
        with caplog.at_level(logging.WARNING, logger="slo.trainer"):
            bundle = m.load_latest()
        assert bundle is not None
        assert "model_state_dict" in bundle

    def test_load_latest_all_corrupt_returns_none(self, tmp_path, caplog):
        m = _manager(tmp_path)
        for i, ts in enumerate((1_700_000_000, 1_700_000_001)):
            p = tmp_path / "ck" / f"bad_{i}.soul"
            p.write_bytes(b"garbage")
            os.utime(p, (ts, ts))
        with caplog.at_level(logging.WARNING, logger="slo.trainer"):
            assert m.load_latest() is None
        assert any("Skipping unreadable checkpoint" in r.message for r in caplog.records)

    def test_load_latest_with_path_empty_returns_none_none(self, tmp_path):
        m = _manager(tmp_path)
        assert m.load_latest_with_path() == (None, None)

    def test_load_latest_with_path_returns_newest(self, data_path, tmp_path):
        m = _manager(tmp_path)
        t = make_trainer(data_path, tiny_config(tmp_path))
        for ts in (1_700_000_000, 1_700_000_002):
            out = str(tmp_path / "ck" / f"model_{ts}")
            t.save(out)
        path, bundle = m.load_latest_with_path()
        assert path == str(tmp_path / "ck" / "model_1700000002.soul")
        assert bundle is not None
        assert "model_state_dict" in bundle

    def test_load_latest_with_path_skips_corrupt_newest(self, data_path, tmp_path, caplog):
        m = _manager(tmp_path)
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.save(str(tmp_path / "ck" / "model_100"))
        corrupt = tmp_path / "ck" / "model_200.soul"
        corrupt.write_bytes(b"not a soul file")
        os.utime(corrupt, (int(time.time()) + 1000, int(time.time()) + 1000))
        with caplog.at_level(logging.WARNING, logger="slo.trainer"):
            path, bundle = m.load_latest_with_path()
        assert path == str(tmp_path / "ck" / "model_100.soul")
        assert bundle is not None
        assert "model_state_dict" in bundle
        assert any("Skipping unreadable checkpoint" in r.message for r in caplog.records)

    def test_load_latest_with_path_all_corrupt_returns_none_none(self, tmp_path, caplog):
        m = _manager(tmp_path)
        for i, ts in enumerate((1_700_000_000, 1_700_000_001)):
            p = tmp_path / "ck" / f"bad_{i}.soul"
            p.write_bytes(b"garbage")
            os.utime(p, (ts, ts))
        with caplog.at_level(logging.WARNING, logger="slo.trainer"):
            assert m.load_latest_with_path() == (None, None)
        assert any("Skipping unreadable checkpoint" in r.message for r in caplog.records)

    def test_latest_valid_and_load_latest_agree_with_path(self, data_path, tmp_path):
        m = _manager(tmp_path)
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.save(str(tmp_path / "ck" / "model_100"))
        path, bundle = m.load_latest_with_path()
        assert m.latest_valid_path() == path
        latest = m.load_latest()
        assert latest is not None
        assert latest["step"] == bundle["step"]
        assert latest["epoch"] == bundle["epoch"]

    def test_candidates_exclude_tmp_artifacts(self, tmp_path):
        m = _manager(tmp_path)
        real = tmp_path / "ck" / "step_9.npz"
        real.write_bytes(b"x")
        tmp = tmp_path / "ck" / "step_9.tmp.npz"
        tmp.write_bytes(b"partial")
        os.utime(tmp, (int(time.time()) + 1000, int(time.time()) + 1000))
        assert m.latest_path() == str(real)

    def test_save_checkpoint_npz_atomic_no_tmp_left(self, tmp_path):
        from domain.training._internal.slonet import load_checkpoint_npz, save_checkpoint_npz

        _manager(tmp_path)
        p = tmp_path / "ck" / "step_7.npz"
        out = save_checkpoint_npz(str(p), {"w": np.array([1.0, 2.0])}, {"step": 7})
        assert out == str(p)
        assert p.is_file()
        assert not list((tmp_path / "ck").glob("*.tmp.npz"))
        assert load_checkpoint_npz(str(p))["step"] == 7

    def test_save_checkpoint_npz_failure_leaves_no_artifact(self, tmp_path, monkeypatch):
        from domain.training._internal.slonet import save_checkpoint_npz

        _manager(tmp_path)

        def boom(*args, **kwargs):
            raise RuntimeError("disk full")

        monkeypatch.setattr(np, "savez_compressed", boom)
        p = tmp_path / "ck" / "step_7.npz"
        with pytest.raises(RuntimeError, match="disk full"):
            save_checkpoint_npz(str(p), {"w": np.array([1.0])}, {})
        assert not p.exists()
        assert not list((tmp_path / "ck").glob("*.tmp.npz"))


# =============================================================================
# SloughGPTTrainer — init / helpers
# =============================================================================


class TestTrainerInit:
    def test_is_training_default_and_stop(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert t.is_training is False
        t.stop()
        assert t.is_training is False

    def test_config_device_and_vocab(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path)
        t = make_trainer(data_path, cfg)
        assert t.config is cfg
        assert t.device == "cpu"
        assert t.config.device == "cpu"
        assert t.vocab_size == len(set(DATA_TEXT))

    def test_legacy_vocab_size(self, data_path, tmp_path):
        t = SloughGPTTrainer(
            data_path,
            n_embed=16,
            n_layer=1,
            n_head=2,
            block_size=8,
            vocab_size=48,
            max_steps=1,
            checkpoint_dir=str(tmp_path / "ck"),
        )
        assert t.vocab_size == 48
        assert t.config.vocab_size == 48

    def test_legacy_no_vocab_uses_data(self, data_path, tmp_path):
        t = SloughGPTTrainer(
            data_path,
            n_embed=16,
            n_layer=1,
            n_head=2,
            block_size=8,
            max_steps=1,
            checkpoint_dir=str(tmp_path / "ck"),
        )
        assert t.vocab_size == len(set(DATA_TEXT))

    def test_config_explicit_vocab_wins(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, vocab_size=64)
        t = make_trainer(data_path, cfg)
        assert t.vocab_size == 64

    def test_lora_applied(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path, use_lora=True, lora_rank=4, lora_alpha=8))
        assert t.config.use_lora is True
        params = {n for n, _ in t.model.named_parameters()}
        assert params

    def test_lora_no_target_modules_noop(self, data_path, tmp_path):
        # Intent: a target list matching nothing applies nothing (the old
        # arrangement asserted absence on a WRAPPED model and only passed
        # because the canonical enumeration hid adapter keys — the bug this
        # class now pins the fix for).
        from domain.training._internal.lora import LoRAConfig, apply_lora_to_model

        t = make_trainer(data_path, tiny_config(tmp_path))
        model = apply_lora_to_model(t.model, LoRAConfig(target_modules=["does_not_match"]))
        assert all("lora_" not in n for n, _ in model.named_parameters())
        assert not any("lora" in k for k in model.state_dict())

    def test_torch_free_cpu_only(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert t.device == "cpu"
        assert t.config.device == "cpu"
        assert not hasattr(t, "ddp_model")
        assert not hasattr(t.config, "use_distributed")
        assert not hasattr(t.config, "use_fsdp")
        assert not hasattr(t.config, "use_mixed_precision")

    def test_data_split(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        n = int(0.9 * len(t.data))
        assert len(t.train_data) == n
        assert len(t.val_data) == len(t.data) - n

    def test_experiment_tracker_stored(self, data_path, tmp_path):
        tracker = _RecordingTracker()
        t = SloughGPTTrainer(data_path, config=tiny_config(tmp_path), experiment_tracker=tracker)
        assert t._experiment_tracker is tracker


class TestLoRAEndToEnd:
    """LoRA must actually LoRA (card 20261101_052145 step 3).

    Three pre-existing seams, each pinned here before its fix:
    1. ``LoRALinear.forward`` detached its input — gradients died at every
       adapter's entry, so ``w1``/``w3`` adapters and ``ff_norm`` never trained.
    2. The trainer's target list used checkpoint-vocabulary names
       (``q_proj``…) while the runtime tree is ``W_q``/``W_k``/``W_v``/``W_o``
       — attention was never wrapped.
    3. The canonical state dict omitted ``lora_A``/``lora_B`` — trained
       adapter state could not survive save/load.
    4. Non-adapter params (embeddings, lm_head, norms) trained dense under
       ``use_lora`` — the frozen-base invariant now defaults at the choke
       point (``freeze_base=True``), pinned here: permanent by test,
       one walk at wrap time (no per-step cost), reversible via the flag.
    """

    def test_attention_projections_get_wrapped(self, data_path, tmp_path):
        from domain.training._internal.lora import LoRALinear

        t = make_trainer(data_path, tiny_config(tmp_path, use_lora=True, lora_rank=4, lora_alpha=8))
        attn = t.model.blocks[0].attn
        for proj in ("W_q", "W_k", "W_v", "W_o"):
            assert isinstance(getattr(attn, proj), LoRALinear), f"{proj} not LoRA-wrapped"
        ff = t.model.blocks[0].ff
        for proj in ("w1", "w2", "w3"):
            assert isinstance(getattr(ff, proj), LoRALinear), f"{proj} not LoRA-wrapped"

    def test_adapters_and_upstream_receive_updates(self, data_path, tmp_path):
        # escape hatch: the frozen-base default pins upstream byte-stability
        # in test_freeze_base_*; this keeps the ORIGINAL pre-freeze pin —
        # grads flow through adapters into upstream weights — reachable via
        # lora_freeze_base=False (dense-through-adapter experiments).
        cfg = tiny_config(
            tmp_path,
            use_lora=True,
            lora_rank=4,
            lora_alpha=8,
            max_steps=5,
            log_interval=1,
            lora_freeze_base=False,
        )
        t = make_trainer(data_path, cfg)
        w1 = t.model.blocks[0].ff.w1
        before_a = np.array(w1.lora_A.data, copy=True)
        before_b = np.array(w1.lora_B.data, copy=True)
        before_norm = np.array(t.model.blocks[0].ff_norm.weight.data, copy=True)
        t.train()
        assert not np.array_equal(before_b, w1.lora_B.data), "w1.lora_B never updated"
        assert not np.array_equal(before_a, w1.lora_A.data), "w1.lora_A never updated"
        assert not np.array_equal(before_norm, t.model.blocks[0].ff_norm.weight.data), (
            "ff_norm never updated — adapter input detach severs upstream grads"
        )

    def test_state_dict_carries_adapter_state(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path, use_lora=True, lora_rank=4, lora_alpha=8))
        sd = t.model.state_dict()
        assert "blocks.0.ff.w1.lora_A" in sd
        assert "blocks.0.ff.w1.lora_B" in sd
        assert "blocks.0.attn.W_q.lora_A" in sd
        # round-trip: lora_A is random-init, so equality after load proves the
        # adapter state actually flowed through the canonical state dict
        # (SloughGPTModel.load_state_dict returns None by design — the
        # invariant is the values, not the return)
        t2 = make_trainer(
            data_path, tiny_config(tmp_path, use_lora=True, lora_rank=4, lora_alpha=8)
        )
        t2.model.load_state_dict(dict(sd))
        assert np.array_equal(
            t2.model.blocks[0].ff.w1.lora_A.data, t.model.blocks[0].ff.w1.lora_A.data
        )
        assert np.array_equal(
            t2.model.blocks[0].attn.W_q.lora_A.data, t.model.blocks[0].attn.W_q.lora_A.data
        )

    def test_plain_state_dict_has_no_adapter_keys(self, data_path, tmp_path):
        # non-LoRA runs must keep byte-identical key sets (no adapter leak)
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert not any("lora" in k for k in t.model.state_dict())

    def _adapter_ids(self, model) -> set[int]:
        ids: set[int] = set()

        def walk(node, seen: set[int]) -> None:
            if id(node) in seen:
                return
            seen.add(id(node))
            if hasattr(node, "__dict__"):
                for attr in ("lora_A", "lora_B", "lora_s"):
                    tensor = getattr(node, attr, None)
                    if tensor is not None:
                        ids.add(id(tensor))
                for value in vars(node).values():
                    if not str(getattr(value, "__name__", value)).startswith("_") or hasattr(
                        value, "__dict__"
                    ):
                        if not isinstance(value, (str, bytes, int, float, bool, type)):
                            walk(value, seen)
            if isinstance(node, (list, tuple)):
                for value in node:
                    walk(value, seen)

        walk(model, set())
        return ids

    def test_freeze_base_is_default_reversible_performant(self, data_path, tmp_path):
        # permanent: every non-adapter param is frozen + byte-stable across
        # training; performant: freeze is one wrap-time walk (asserted by
        # construction — no per-step hook exists to test); reversible:
        # freeze_base=False opts out at the choke point.
        cfg = tiny_config(
            tmp_path, use_lora=True, lora_rank=4, lora_alpha=8, max_steps=5, log_interval=1
        )
        t = make_trainer(data_path, cfg)
        adapter_ids = self._adapter_ids(t.model)
        assert adapter_ids, "no adapter tensors found — wrap broken"
        params = list(t.model.parameters())
        plain = [p for p in params if id(p) not in adapter_ids]
        adapters = [p for p in params if id(p) in adapter_ids]
        assert plain, "expected non-adapter params (embed/head/norms)"
        for p in plain:
            assert p.requires_grad is False, "non-adapter param must be frozen under LoRA"
        for p in adapters:
            assert p.requires_grad is True, "adapter param must stay trainable"

        before_plain = [np.array(p.data, copy=True) for p in plain]
        before_adapters = [np.array(p.data, copy=True) for p in adapters]
        t.train()
        for p, arr in zip(plain, before_plain, strict=True):
            assert np.array_equal(p.data, arr), "frozen base tensor changed during training"
        assert any(
            not np.array_equal(p.data, arr)
            for p, arr in zip(adapters, before_adapters, strict=True)
        ), "adapters did not train"

        # reversible: escape hatch leaves the base trainable
        from domain.training._internal.lora import LoRAConfig, apply_lora_to_model

        t2 = make_trainer(data_path, tiny_config(tmp_path))
        model = apply_lora_to_model(
            t2.model, LoRAConfig(target_modules=["w1", "w2", "w3"]), freeze_base=False
        )
        assert model.layers[0].weight.requires_grad is True

    def test_disable_lora_pairs_trainer_evaluate(self, data_path, tmp_path):
        # step-4 protocol: reseeded so both evaluations draw IDENTICAL val
        # batches — the delta is then purely the adapter contribution on a
        # byte-identical frozen base (RNG state restored for sibling tests).
        from domain.training._internal.lora import disable_lora

        t = make_trainer(data_path, tiny_config(tmp_path, use_lora=True, lora_rank=4, lora_alpha=8))
        # lora_B is zero-init — fill so adapters measurably contribute
        for name, p in t.model.named_parameters():
            if "lora_" in name:
                p.data[...] = 0.05

        rng_state = np.random.get_state()
        try:
            np.random.seed(1337)
            eval_on = t.evaluate(num_batches=4)["eval_loss"]
            np.random.seed(1337)
            with disable_lora(t.model):
                eval_off = t.evaluate(num_batches=4)["eval_loss"]
        finally:
            np.random.set_state(rng_state)

        assert np.isfinite(eval_on) and np.isfinite(eval_off)
        assert not np.isclose(eval_on, eval_off), (
            "paired evals identical — adapters contributed nothing, "
            "or the reseed did not pin the batch draws"
        )


class _RecordingTracker:
    def __init__(self):
        self.metrics = []

    def log_metrics(self, metrics, step):
        self.metrics.append((dict(metrics), step))


class TestTrainerHelpers:
    def test_create_optimizer(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        opt = t._create_optimizer()
        assert isinstance(opt, SloAdamW)

    def test_create_scheduler_with_max_steps(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=12)
        t = make_trainer(data_path, cfg)
        assert t._create_scheduler() is not None

    def test_create_scheduler_without_max_steps(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert t._create_scheduler() is not None

    def test_training_model_defaults_to_model(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert t.training_model is t.model

    def test_training_model_returns_ddp(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert t.training_model is t.model
        assert not hasattr(t, "ddp_model")

    def test_get_batch_train_shape(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        x, y = t.get_batch("train")
        assert x.shape == (2, 8)
        assert y.shape == (2, 8)
        assert x.dtype == np.int64

    def test_get_batch_val(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        x, y = t.get_batch("val")
        assert x.shape == (2, 8)

    def test_setup_device(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert t._setup_device() == "cpu"


# =============================================================================
# SloughGPTTrainer — train_step / evaluate
# =============================================================================


class TestTrainStep:
    def test_train_step_returns_metrics(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        m = t.train_step()
        assert set(m) == {"loss", "raw_loss"}
        assert m["loss"] == m["raw_loss"]
        assert math.isfinite(m["loss"])
        assert t.accumulation_step == 0

    def test_accumulation_deferred(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path, gradient_accumulation_steps=2))
        m1 = t.train_step()
        assert t.accumulation_step == 1
        assert math.isfinite(m1["loss"])
        assert math.isclose(m1["loss"], m1["raw_loss"], rel_tol=1e-5)
        m2 = t.train_step()
        assert t.accumulation_step == 0
        assert math.isfinite(m2["loss"])

    def test_no_grad_clip_when_zero(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path, max_grad_norm=0.0))
        m = t.train_step()
        assert math.isfinite(m["loss"])

    def test_grad_clip_active(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path, max_grad_norm=0.001))
        m = t.train_step()
        assert math.isfinite(m["loss"])

    def test_scheduler_steps(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path, warmup_steps=0))
        lr_before = t.scheduler.get_last_lr()[0]
        t.train_step()
        lr_after = t.scheduler.get_last_lr()[0]
        assert lr_after != lr_before

    def test_ema_tracks_raw_loss_both_ways(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        m = t.train_step()
        assert m["loss"] == m["raw_loss"]
        assert t._ema_loss == m["raw_loss"]
        # Force a raw loss far above the EMA floor and confirm the reported
        # loss rises with it instead of freezing at a one-way minimum.
        t._ema_loss = 0.5
        m2 = t.train_step()
        assert m2["raw_loss"] > 0.5
        assert m2["loss"] > 0.5
        assert math.isclose(
            m2["loss"],
            t._ema_alpha * m2["raw_loss"] + (1 - t._ema_alpha) * 0.5,
            rel_tol=1e-6,
        )

    def test_evaluate(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        ev = t.evaluate(num_batches=1)
        assert set(ev) == {"eval_loss", "eval_ppl"}
        assert math.isclose(ev["eval_ppl"], float(np.exp(ev["eval_loss"])), rel_tol=1e-6)


# =============================================================================
# SloughGPTTrainer — restore
# =============================================================================


class TestRestore:
    def test_restore_round_trip_soul(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t1 = make_trainer(data_path, cfg)
        t1.train()
        souls = list((tmp_path / "ckpts").glob("*.soul"))
        assert souls
        bundle = CheckpointManager.load_from_path(str(souls[0]))
        t2 = make_trainer(data_path, tiny_config(tmp_path))
        t2._restore_from_checkpoint_bundle(bundle)
        assert t2.global_step == 2
        assert t2.current_epoch == 0
        assert t2.stoi == t1.stoi
        assert t2.itos == t1.itos
        assert t2.vocab_size == len(t1.stoi)

    def test_restore_strict_failure_retries_non_strict(self, data_path, tmp_path, caplog):
        t = make_trainer(data_path, tiny_config(tmp_path))
        calls = {"n": 0}
        orig = t.model.load_state_dict

        class _Incomp:
            missing_keys = ["tok_emb.weight"]
            unexpected_keys = ["x"]

        def flaky(state_dict, strict=True, **kw):
            calls["n"] += 1
            if strict:
                raise RuntimeError("strict failed")
            orig(state_dict, strict=False)
            return _Incomp()

        t.model.load_state_dict = flaky
        bundle = {"model_state_dict": {"tok_emb.weight": np.zeros((64, 16))}, "step": 3, "epoch": 0}
        t._restore_from_checkpoint_bundle(bundle)
        assert calls["n"] == 2
        assert any("Partial load" in r.message for r in caplog.records)

    def test_restore_optimizer_failure_ignored(self, data_path, tmp_path, caplog):
        t = make_trainer(data_path, tiny_config(tmp_path))

        def boom_opt(state, params=None):
            raise ValueError("opt boom")

        def boom_sched(state):
            raise ValueError("sched boom")

        t.optimizer.load_state_dict = boom_opt
        t.scheduler.load_state_dict = boom_sched
        bundle = {
            "model_state_dict": {},
            "optimizer_state_dict": {"t": 1, "state": {}},
            "scheduler_state_dict": {"bogus": 1},
            "step": 1,
            "epoch": 0,
        }
        t._restore_from_checkpoint_bundle(bundle)
        assert any("optimizer_state_dict" in r.message for r in caplog.records)
        assert any("scheduler_state_dict" in r.message for r in caplog.records)
        assert t.global_step == 1

    def test_restore_updates_vocab_from_stoi(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        bundle = {
            "model_state_dict": {},
            "stoi": {"a": 0, "b": 1},
            "itos": {0: "a", 1: "b"},
            "step": 0,
            "epoch": 0,
        }
        t._restore_from_checkpoint_bundle(bundle)
        assert t.vocab_size == 2


class TestProgressDenominator:
    def test_no_max_steps(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert t._progress_denominator(10) == 10

    def test_max_steps_smaller(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path, max_steps=4, epochs=3))
        assert t._progress_denominator(10) == 4

    def test_max_steps_larger_capped(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path, max_steps=500, epochs=3))
        assert t._progress_denominator(10) == 30


# =============================================================================
# SloughGPTTrainer — train()
# =============================================================================


class TestTrain:
    def test_happy_path(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        r = t.train()
        assert r.success is True
        assert r.global_step == 2
        assert r.total_steps == 2
        assert r.epochs_completed == 0  # 2 of many steps — no epoch completed
        assert math.isfinite(r.final_loss)
        assert r.model_path
        assert os.path.exists(r.model_path)
        assert t.is_training is False

    def test_eval_and_best_checkpoint(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=1, eval_interval=1, checkpoint_interval=1)
        t = make_trainer(data_path, cfg)
        r = t.train()
        assert r.success is True
        assert r.global_step == 1
        assert t._best_val_loss != float("inf")
        assert t._best_model_path is not None
        assert t._patience_counter == 0

    def test_trains_from_feed_source(self, tmp_path, monkeypatch):
        from domain.training._internal import training_feed as tf

        seed_pairs = [
            {
                "messages": [
                    {"role": "user", "content": "can the model read from a live feed?"},
                    {
                        "role": "assistant",
                        "content": "yes, the training flow accepts a feed url or feed:source",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "how does the offset cursor behave across pages?"},
                    {
                        "role": "assistant",
                        "content": "each page reports next_offset so consumers resume where they stopped",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "what happens when the corpus grows mid training?"},
                    {
                        "role": "assistant",
                        "content": "the sampler refreshes on a timer and ingests new records",
                    },
                ]
            },
        ]
        corpus = tmp_path / "data" / "api_conversations" / "corpus.jsonl"
        corpus.parent.mkdir(parents=True)
        corpus.write_text("\n".join(json.dumps(r) for r in seed_pairs) + "\n", encoding="utf-8")
        monkeypatch.setattr(tf, "_REPO_ROOT", tmp_path)

        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer("feed:api-conversations", cfg)
        r = t.train()
        assert r.success is True
        assert r.global_step == 2
        assert math.isfinite(r.final_loss)
        assert os.path.exists(r.model_path)
        assert t.is_training is False

    def test_save_best_only_skips_worse_periodic_saves(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=3, checkpoint_interval=1, save_best_only=True)
        t = make_trainer(data_path, cfg)
        losses = iter([1.0, 2.0, 3.0])
        real_save = t.save_checkpoint
        periodic = []

        def fake_step():
            loss = next(losses)
            t._last_train_loss = loss
            return {"loss": loss}

        def tracking_save(metrics=None, is_final=False):
            if not is_final:
                periodic.append(float(metrics["loss"]))
            real_save(metrics, is_final=is_final)

        t.train_step = fake_step
        t.save_checkpoint = tracking_save
        r = t.train()
        assert r.success is True
        assert r.global_step == 3
        assert periodic == [1.0]  # only the first (best) periodic save
        assert t._best_checkpoint_loss == 1.0

    def test_save_best_only_off_saves_every_periodic(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=3, checkpoint_interval=1, save_best_only=False)
        t = make_trainer(data_path, cfg)
        losses = iter([3.0, 2.0, 1.0])
        real_save = t.save_checkpoint
        periodic = []

        def fake_step():
            loss = next(losses)
            t._last_train_loss = loss
            return {"loss": loss}

        def tracking_save(metrics=None, is_final=False):
            if not is_final:
                periodic.append(float(metrics["loss"]))
            real_save(metrics, is_final=is_final)

        t.train_step = fake_step
        t.save_checkpoint = tracking_save
        r = t.train()
        assert r.success is True
        assert periodic == [3.0, 2.0, 1.0]  # every periodic save written

    def test_checkpoint_interval_zero_disables_periodic_saves(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=3, checkpoint_interval=0)
        t = make_trainer(data_path, cfg)
        real_save = t.save_checkpoint
        periodic = []

        def tracking_save(metrics=None, is_final=False):
            if not is_final:
                periodic.append(float(metrics["loss"]))
            real_save(metrics, is_final=is_final)

        t.save_checkpoint = tracking_save
        r = t.train()
        assert r.success is True
        assert r.global_step == 3
        assert periodic == []  # checkpoint_interval=0 disables periodic saves
        assert t._last_checkpoint_path is not None
        assert os.path.exists(t._last_checkpoint_path)

    def test_early_stopping(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=4, eval_interval=1, early_stopping_patience=1)
        t = make_trainer(data_path, cfg)
        values = iter([5.0, 6.0])

        def fake_evaluate(num_batches=50):
            v = next(values)
            return {"eval_loss": v, "eval_ppl": float(np.exp(v))}

        t.evaluate = fake_evaluate
        events = []
        r = t.train(on_progress=events.append)
        assert t._early_stopped is True
        assert any(e.get("done") and e["done_reason"].startswith("early_stopping") for e in events)
        assert r.success is True
        assert t._best_val_loss == 5.0

    def test_on_progress_events(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        events = []
        t.train(on_progress=events.append)
        assert events
        ev = events[0]
        assert set(ev) >= {
            "global_step",
            "epoch",
            "epochs",
            "steps_per_epoch",
            "progress_percent",
            "train_loss",
            "eval_loss",
            "learning_rate",
            "done",
            "done_reason",
            "total_steps",
            "steps_per_sec",
            "eta_s",
            "elapsed_s",
        }
        assert ev["epochs"] == 1
        assert ev["progress_percent"] < 100
        assert ev["total_steps"] >= ev["global_step"]
        assert ev["eta_s"] is None or ev["eta_s"] >= 0

    def test_on_progress_exception_caught(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=1)
        t = make_trainer(data_path, cfg)

        def boom(**kw):
            raise RuntimeError("callback exploded")

        r = t.train(on_progress=boom)
        assert r.success is True

    def test_cancel_event(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=5)
        t = make_trainer(data_path, cfg)
        cancel = threading.Event()
        cancel.set()
        r = t.train(cancel_event=cancel)
        assert r.global_step == 0
        assert r.success is True

    def test_pause_event_resumes(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        pause = threading.Event()
        pause.set()

        def clear():
            time.sleep(0.3)
            pause.clear()

        th = threading.Thread(target=clear)
        th.start()
        try:
            r = t.train(pause_event=pause)
        finally:
            th.join()
        assert r.global_step == 2
        assert r.success is True

    def test_experiment_tracker_called(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2, eval_interval=1)
        tracker = _RecordingTracker()
        t = SloughGPTTrainer(data_path, config=cfg, experiment_tracker=tracker)
        t.train()
        assert any(m[0].get("meta/total_parameters") for m in tracker.metrics)
        assert any("train/best_eval_loss" in m[0] for m in tracker.metrics)
        assert any("eval/loss" in m[0] for m in tracker.metrics)
        assert any("eval/perplexity" in m[0] for m in tracker.metrics)

    def test_stop_between_epochs(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=None, epochs=2)
        t = make_trainer(data_path, cfg)
        t.train_data = t.train_data[:64]

        def stop_after_epoch0(ev):
            if ev["epoch"] >= 1:
                t.stop()

        r = t.train(on_progress=stop_after_epoch0)
        assert r.success is True
        assert r.global_step == 4
        assert t.is_training is False

    def test_pause_cancelled_during_wait(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=3)
        t = make_trainer(data_path, cfg)
        pause = threading.Event()
        pause.set()
        cancel = threading.Event()

        def set_cancel():
            time.sleep(0.2)
            cancel.set()

        th = threading.Thread(target=set_cancel)
        th.start()
        try:
            r = t.train(cancel_event=cancel, pause_event=pause)
        finally:
            th.join()
        assert r.success is True
        assert r.global_step == 0

    def test_resume_from_soul_restores_step(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t1 = make_trainer(data_path, cfg)
        t1.train()
        souls = list((tmp_path / "ckpts").glob("*.soul"))
        t2 = make_trainer(data_path, tiny_config(tmp_path, max_steps=2))
        r = t2.train(resume=True, resume_path=str(souls[0]))
        assert r.global_step == 2
        assert t2.global_step == 2

    def test_resume_without_path_uses_latest(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t1 = make_trainer(data_path, cfg)
        t1.train()
        t2 = make_trainer(data_path, tiny_config(tmp_path, max_steps=2))
        r = t2.train(resume=True, resume_path=None)
        assert r.global_step == 2

    def test_resume_no_checkpoint_warns_and_starts_fresh(self, data_path, tmp_path, caplog):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        with caplog.at_level(logging.WARNING, logger="slo.trainer"):
            r = t.train(resume=True, resume_path=None)
        assert r.global_step == 2
        assert r.success is True
        assert any(
            "Resume requested but no checkpoint found" in rec.message for rec in caplog.records
        )

    def test_resume_explicit_bad_path_raises(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        missing = str(tmp_path / "ck" / "does_not_exist.soul")
        with pytest.raises(ValueError, match="Cannot resume from"):
            t.train(resume=True, resume_path=missing)

    def test_resume_explicit_unsupported_ext_raises(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        bad = tmp_path / "ck" / "legacy.pt"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"x")
        with pytest.raises(ValueError, match="Cannot resume from"):
            t.train(resume=True, resume_path=str(bad))

    def test_resume_explicit_corrupt_path_raises(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        bad = tmp_path / "ck" / "corrupt.soul"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"not a soul file")
        with pytest.raises(ValueError, match="Cannot resume from.*unreadable"):
            t.train(resume=True, resume_path=str(bad))

    def test_resume_with_preloaded_bundle_restores_step(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t1 = make_trainer(data_path, cfg)
        t1.train()
        souls = list((tmp_path / "ckpts").glob("*.soul"))
        bundle = CheckpointManager.load_from_path(str(souls[0]))
        t2 = make_trainer(data_path, tiny_config(tmp_path, max_steps=2))
        r = t2.train(resume=True, resume_checkpoint=bundle)
        assert r.global_step == 2
        assert t2.global_step == 2

    def test_resume_checkpoint_takes_precedence_over_path(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t1 = make_trainer(data_path, cfg)
        t1.train()
        souls = list((tmp_path / "ckpts").glob("*.soul"))
        bundle = CheckpointManager.load_from_path(str(souls[0]))
        corrupt = tmp_path / "ck" / "corrupt.soul"
        corrupt.parent.mkdir(parents=True, exist_ok=True)
        corrupt.write_bytes(b"not a soul file")
        t2 = make_trainer(data_path, tiny_config(tmp_path, max_steps=2))
        r = t2.train(resume=True, resume_path=str(corrupt), resume_checkpoint=bundle)
        assert r.global_step == 2

    def test_resume_checkpoint_without_resume_raises(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        with pytest.raises(ValueError, match="resume_checkpoint requires resume=True"):
            t.train(resume=False, resume_checkpoint={})

    def test_resume_checkpoint_non_dict_raises(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = make_trainer(data_path, cfg)
        with pytest.raises(ValueError, match="resume_checkpoint must be a checkpoint bundle dict"):
            t.train(resume=True, resume_checkpoint="models/some.soul")

    def test_max_steps_break(self, data_path, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=1)
        t = make_trainer(data_path, cfg)
        r = t.train()
        assert r.global_step == 1
        assert r.epochs_completed == 0  # single step — epoch not completed


# =============================================================================
# SloughGPTTrainer — save_checkpoint / save / generate
# =============================================================================


class TestSaveCheckpoint:
    def test_save_checkpoint_writes_soul(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.save_checkpoint({"eval_loss": 1.5})
        assert t._last_checkpoint_path is not None
        assert t._last_checkpoint_path.endswith(".soul")
        assert os.path.exists(t._last_checkpoint_path)
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(t._last_checkpoint_path)
        assert profile.metadata["vocab_size"] == t.vocab_size
        assert profile.metadata["chars"] is not None

    def test_save_checkpoint_chars_fallback(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.itos = {0: "a", 1: "b"}
        t.vocab_size = 5
        t.save_checkpoint()
        assert t._last_checkpoint_path is not None
        assert os.path.exists(t._last_checkpoint_path)

    def test_periodic_checkpoint_keeps_optimizer_state(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.save_checkpoint({"eval_loss": 1.5})
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(t._last_checkpoint_path)
        ts = profile.metadata["training_state"]
        assert "state" in ts["optimizer"]

    def test_final_checkpoint_strips_optimizer_state(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.save_checkpoint({"eval_loss": 0.1}, is_final=True)
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(t._last_checkpoint_path)
        ts = profile.metadata["training_state"]
        assert "hyperparameters" in ts["optimizer"]
        assert "state" not in ts["optimizer"]

    def test_save_leaves_no_tmp_files(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.save(str(tmp_path / "ck" / "model"))
        assert (tmp_path / "ck" / "model.soul").is_file()
        assert (tmp_path / "ck" / "model.soul.meta.json").is_file()
        assert not [p for p in (tmp_path / "ck").iterdir() if p.suffix == ".tmp"]

    def test_save_with_soul_suffix_does_not_double_extend(self, data_path, tmp_path):
        """Four callers pass an already-suffixed path (local_api, legacy.py,
        execution.py, from_feedback.py: ``models/<stem>_trained.soul``) — a
        second append produced ``qt_trained.soul.soul`` + ``.soul.soul.meta.json``
        (job_cbc6162a). save() owns the extension: exactly one ``.soul``."""
        t = make_trainer(data_path, tiny_config(tmp_path))
        target = str(tmp_path / "qt_trained.soul")
        t.save(target)
        assert (tmp_path / "qt_trained.soul").is_file()
        assert (tmp_path / "qt_trained.soul.meta.json").is_file()
        assert not (tmp_path / "qt_trained.soul.soul").exists(), "double extension written"
        assert not (tmp_path / "qt_trained.soul.soul.meta.json").exists()

    def test_save_soul_meta_failure_raises_and_leaves_no_sidecar(
        self, data_path, tmp_path, monkeypatch
    ):
        import domain.inference._internal.slo_format as slo_format

        def boom(*args, **kwargs):
            raise RuntimeError("meta write failed")

        # WAL contract (save_soul): weights land first via atomic_writer,
        # then the sidecar via atomic_write — "the sidecar rides on rename
        # atomicity alone". json.dump is no longer on the path (the sidecar
        # uses json.dumps + atomic_write), so patch the sidecar write
        # itself. The failure must propagate; the .soul STAYS (it is the
        # primary artifact and the sidecar is re-derivable from it); no
        # sidecar and no .tmp litter.
        monkeypatch.setattr(slo_format, "atomic_write", boom)
        t = make_trainer(data_path, tiny_config(tmp_path))
        with pytest.raises(RuntimeError, match="meta write failed"):
            t.save(str(tmp_path / "ck" / "model"))
        assert (tmp_path / "ck" / "model.soul").is_file()
        assert not (tmp_path / "ck" / "model.soul.meta.json").exists()
        assert not [p for p in (tmp_path / "ck").iterdir() if p.suffix == ".tmp"]

    def _monotonic_time(self, monkeypatch, base):
        ticks = iter(range(base, base + 20))

        def fake_time():
            return next(ticks)

        monkeypatch.setattr("domain.training._internal.train_pipeline.time.time", fake_time)
        # INFO/DEBUG log records (if the CLI configured an active slo.trainer
        # logger) each consume a fake time.time tick via Logger.makeRecord,
        # which would break the timestamp arithmetic below. Disable the logger
        # (checked before Python 3.12's isEnabledFor _cache) so only the
        # intended time.time calls are counted.
        monkeypatch.setattr(logging.getLogger("slo.trainer"), "disabled", True)

    def test_rolling_save_keeps_max_checkpoints(self, data_path, tmp_path, monkeypatch):
        t = make_trainer(data_path, tiny_config(tmp_path, max_checkpoints=3))
        self._monotonic_time(monkeypatch, 1_700_000_000)
        written = []
        for i in range(7):
            t.save_checkpoint({"eval_loss": 1.0 + i})
            written.append(os.path.basename(t._last_checkpoint_path))
        souls = sorted(p.name for p in (tmp_path / "ckpts").glob("*.soul"))
        assert len(souls) == 3
        assert souls == sorted(set(written[-3:]))
        metas = list((tmp_path / "ckpts").glob("*.soul.meta.json"))
        assert len(metas) == 3

    def test_final_save_keeps_single_file(self, data_path, tmp_path, monkeypatch):
        t = make_trainer(data_path, tiny_config(tmp_path, max_checkpoints=3))
        self._monotonic_time(monkeypatch, 1_700_000_000)
        for i in range(3):
            t.save_checkpoint({"eval_loss": 1.0 + i})
        assert len(list((tmp_path / "ckpts").glob("*.soul"))) == 3
        t.save_checkpoint({"eval_loss": 0.1}, is_final=True)
        souls = list((tmp_path / "ckpts").glob("*.soul"))
        assert len(souls) == 1
        assert souls[0].name == os.path.basename(t._last_checkpoint_path)
        assert os.path.exists(t._last_checkpoint_path)
        assert t._best_model_path == t._last_checkpoint_path
        metas = list((tmp_path / "ckpts").glob("*.soul.meta.json"))
        assert len(metas) == 1

    def test_final_save_rewires_best_model_path(self, data_path, tmp_path, monkeypatch):
        t = make_trainer(data_path, tiny_config(tmp_path, max_checkpoints=5))
        self._monotonic_time(monkeypatch, 1_700_000_000)
        t.save_checkpoint({"eval_loss": 1.0})
        best = t._last_checkpoint_path
        t._best_model_path = best
        t.save_checkpoint({"eval_loss": 2.0})
        t.save_checkpoint({"eval_loss": 3.0})
        assert os.path.exists(best)
        t.save_checkpoint({"eval_loss": 0.1}, is_final=True)
        assert not os.path.exists(best)
        assert os.path.exists(t._best_model_path)
        assert t._best_model_path == t._last_checkpoint_path

    def test_rolling_prune_resets_best_path_when_pruned(self, data_path, tmp_path, monkeypatch):
        t = make_trainer(data_path, tiny_config(tmp_path, max_checkpoints=2))
        self._monotonic_time(monkeypatch, 1_700_000_000)
        t.save_checkpoint({"eval_loss": 1.0})
        best = t._last_checkpoint_path
        t._best_model_path = best
        t.save_checkpoint({"eval_loss": 2.0})
        t.save_checkpoint({"eval_loss": 3.0})
        assert not os.path.exists(best)
        assert t._best_model_path is None

    def test_prune_missing_dir_is_noop(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.config.checkpoint_dir = str(tmp_path / "nope")
        t._prune_stale_checkpoints()
        assert not (tmp_path / "nope").exists()


class TestFeedLiveRefresh:
    """Live feed ingestion: FeedBatchSampler streams new records mid-training."""

    def _seed_feed_corpus(self, tmp_path):
        from domain.training._internal import training_feed as tf

        seed_pairs = [
            {
                "messages": [
                    {"role": "user", "content": "can the model read from a live feed?"},
                    {
                        "role": "assistant",
                        "content": "yes, the training flow accepts a feed url or feed:source",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "how does the offset cursor behave across pages?"},
                    {
                        "role": "assistant",
                        "content": "each page reports next_offset so consumers resume where they stopped",
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "what happens when the corpus grows mid training?"},
                    {
                        "role": "assistant",
                        "content": "the sampler refreshes on a timer and ingests new records",
                    },
                ]
            },
        ]
        corpus = tmp_path / "data" / "api_conversations" / "corpus.jsonl"
        corpus.parent.mkdir(parents=True)
        corpus.write_text("\n".join(json.dumps(r) for r in seed_pairs) + "\n", encoding="utf-8")
        return str(corpus), tf

    def test_sampler_disabled_by_default(self, tmp_path, monkeypatch):
        _corpus, tf = self._seed_feed_corpus(tmp_path)
        monkeypatch.setattr(tf, "_REPO_ROOT", tmp_path)
        t = make_trainer("feed:api-conversations", tiny_config(tmp_path, max_steps=2))
        assert t._feed_sampler is None

    def test_sampler_enabled_with_refresh_interval(self, tmp_path, monkeypatch):
        _corpus, tf = self._seed_feed_corpus(tmp_path)
        monkeypatch.setattr(tf, "_REPO_ROOT", tmp_path)
        cfg = tiny_config(tmp_path, max_steps=3, feed_refresh_interval=0.01)
        t = make_trainer("feed:api-conversations", cfg)
        assert t._feed_sampler is not None
        assert t._feed_sampler.stats()["pairs"] == 3
        x, y = t.get_batch("train")
        assert x.shape == (cfg.batch_size, cfg.block_size)
        assert y.shape == (cfg.batch_size, cfg.block_size)
        assert x.dtype == np.int64
        # val stays on the fixed initial snapshot
        vx, vy = t.get_batch("val")
        assert vx.shape == (cfg.batch_size, cfg.block_size)

    def test_new_records_stream_into_training(self, tmp_path, monkeypatch):
        corpus, tf = self._seed_feed_corpus(tmp_path)
        monkeypatch.setattr(tf, "_REPO_ROOT", tmp_path)
        cfg = tiny_config(tmp_path, max_steps=6, feed_refresh_interval=0.01)
        t = make_trainer("feed:api-conversations", cfg)
        assert t._feed_sampler.stats()["pairs"] == 3

        extra = {
            "messages": [
                {"role": "user", "content": "does a newly appended record get ingested?"},
                {
                    "role": "assistant",
                    "content": "yes, the sampler refreshes past its cursor and grows the window",
                },
            ]
        }
        with open(corpus, "a", encoding="utf-8") as f:
            f.write(json.dumps(extra) + "\n")
        time.sleep(0.05)  # let the refresh timer elapse before training

        r = t.train()
        assert r.success is True
        assert r.global_step == 6
        assert math.isfinite(r.final_loss)
        assert t._feed_sampler.stats()["pairs"] == 4

    def test_interval_on_non_feed_data_path_is_ignored(self, data_path, tmp_path, caplog):
        cfg = tiny_config(tmp_path, max_steps=2, feed_refresh_interval=0.01)
        t = make_trainer(data_path, cfg)
        assert t._feed_sampler is None
        assert "is not a feed spec" in caplog.text

    def test_legacy_param_flows_into_config(self, tmp_path, monkeypatch):
        _corpus, tf = self._seed_feed_corpus(tmp_path)
        monkeypatch.setattr(tf, "_REPO_ROOT", tmp_path)
        t = SloughGPTTrainer(
            "feed:api-conversations",
            config=None,
            n_embed=16,
            n_layer=1,
            n_head=2,
            block_size=8,
            batch_size=2,
            epochs=1,
            max_steps=2,
            lr=3e-4,
            feed_refresh_interval=0.01,
            checkpoint_dir=str(tmp_path / "ckpts"),
        )
        assert t.config.feed_refresh_interval == 0.01
        assert t._feed_sampler is not None


class TestSave:
    def test_save_sou(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "model_out")
        t.save(out)
        assert os.path.exists(out + ".soul")
        assert os.path.exists(out + ".soul.meta.json")

    def test_save_format_param_deprecated(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "model_fmt")
        with pytest.warns(DeprecationWarning, match="format.*deprecated"):
            t.save(out, format="npz")
        assert os.path.exists(out + ".soul")
        assert not os.path.exists(out + ".npz")

    def test_save_format_sou_deprecated(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "model_fmt_sou")
        with pytest.warns(DeprecationWarning, match="format.*deprecated"):
            t.save(out, format="sou")
        assert os.path.exists(out + ".soul")

    def test_save_without_format_no_warning(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "model_fmt_default")
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            t.save(out)
        assert not any(
            issubclass(w.category, DeprecationWarning) and "format" in str(w.message) for w in rec
        )
        assert os.path.exists(out + ".soul")

    def test_save_sou_embeds_training_state(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.global_step = 3
        t.current_epoch = 1
        out = str(tmp_path / "model_ts")
        t.save(out)
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(out + ".soul")
        ts = profile.metadata["training_state"]
        assert ts["step"] == 3
        assert ts["epoch"] == 1
        assert "optimizer" in ts

    def test_save_sou_embeds_final_train_loss(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t._last_train_loss = 3.5
        out = str(tmp_path / "model_loss")
        t.save(out)
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(out + ".soul")
        assert profile.final_train_loss == 3.5

    def test_save_sou_untrained_losses_are_null(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "model_fresh")
        t.save(out)
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(out + ".soul")
        assert profile.final_train_loss is None
        assert profile.final_val_loss is None

    def test_save_sou_drops_optimizer_state(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "model_noopt")
        t.save(out, include_optimizer_state=False)
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(out + ".soul")
        ts = profile.metadata["training_state"]
        assert "optimizer" in ts
        assert "hyperparameters" in ts["optimizer"]
        assert "state" not in ts["optimizer"]

    def test_save_keeps_optimizer_state_by_default(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        t.global_step = 5
        out = str(tmp_path / "model_fullopt")
        t.save(out)
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(out + ".soul")
        ts = profile.metadata["training_state"]
        assert ts["step"] == 5
        assert "state" in ts["optimizer"]


class TestGenerate:
    def test_generate_returns_text(self, data_path, tmp_path):
        np.random.seed(0)
        t = make_trainer(data_path, tiny_config(tmp_path))
        prompt = "the quick"
        text = t.generate(prompt, max_tokens=4, temperature=0.8)
        assert isinstance(text, str)
        assert len(text) == len(prompt) + 4
        charset = set(DATA_TEXT)
        assert set(text) <= charset

    def test_generate_unknown_chars_map_to_token_zero(self, data_path, tmp_path):
        t = make_trainer(data_path, tiny_config(tmp_path))
        text = t.generate("~~~unknown", max_tokens=1)
        assert "unknown" in text
        assert text.startswith(t.itos[0] * 3)


# =============================================================================
# SloughGPTTrainer — TokenTree tokenizer integration
# =============================================================================


class TestTokenizerTraining:
    def test_prepare_data_with_tokenizer(self, tmp_path):
        from domain.training._internal.token_tree import TokenTree

        p = tmp_path / "c.txt"
        p.write_text(DATA_TEXT, encoding="utf-8")
        tree = TokenTree().train(DATA_TEXT, vocab_size=64, embed_dim=0)
        data, vocab_size, stoi, itos = prepare_data(str(p), tokenizer=tree)
        assert vocab_size == tree.vocab_size
        assert stoi == tree.stoi
        assert itos == tree.itos
        assert data.dtype == np.int64
        assert data.shape[0] < len(DATA_TEXT)  # BPE compresses below char count

    def test_trainer_uses_tokenizer_vocab(self, data_path, tmp_path):
        from domain.training._internal.token_tree import TokenTree

        tree = TokenTree().train(DATA_TEXT, vocab_size=64, embed_dim=0)
        cfg = tiny_config(tmp_path)
        t = SloughGPTTrainer(data_path, config=cfg, tokenizer=tree)
        assert t.vocab_size == tree.vocab_size
        assert t.stoi == tree.stoi
        assert t.itos == tree.itos
        assert t.tokenizer is tree
        assert len(t.data) < len(DATA_TEXT)

    def test_generate_round_trip_through_tokenizer(self, data_path, tmp_path):
        from domain.training._internal.token_tree import TokenTree

        tree = TokenTree().train(DATA_TEXT, vocab_size=64, embed_dim=0)
        t = SloughGPTTrainer(data_path, config=tiny_config(tmp_path), tokenizer=tree)
        np.random.seed(0)
        text = t.generate("the quick", max_tokens=4, temperature=0.8)
        assert isinstance(text, str)
        # Every generated token decodes through the tree without gaps
        assert len(text) > 0

    def test_save_embeds_tokenizer(self, data_path, tmp_path):
        from domain.inference._internal.slo_format import load_soul
        from domain.training._internal.token_tree import TokenTree

        tree = TokenTree().train(DATA_TEXT, vocab_size=64, embed_dim=0)
        t = SloughGPTTrainer(data_path, config=tiny_config(tmp_path), tokenizer=tree)
        out = str(tmp_path / "tok")
        t.save(out)
        profile, _ = load_soul(out + ".soul")
        meta = profile.metadata["tokenizer"]
        assert meta["type"] == "token_tree"
        assert meta["tree"]["vocab"] == tree.vocab
        assert profile.metadata["vocab_size"] == tree.vocab_size

    def test_save_without_tokenizer_no_key(self, data_path, tmp_path):
        from domain.inference._internal.slo_format import load_soul

        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "plain")
        t.save(out)
        profile, _ = load_soul(out + ".soul")
        assert "tokenizer" not in profile.metadata

    def test_from_soul_round_trip_tree_tokenizer(self, data_path, tmp_path):
        from domain.inference._internal.slonet_provider import SloNetChatProvider
        from domain.training._internal.token_tree import TokenTree

        tree = TokenTree().train(DATA_TEXT, vocab_size=64, embed_dim=0)
        t = SloughGPTTrainer(data_path, config=tiny_config(tmp_path), tokenizer=tree)
        out = str(tmp_path / "tok")
        t.save(out)

        provider = SloNetChatProvider.from_soul(out + ".soul", model_id="tree-model")
        assert provider._tokenizer is not None
        assert provider._tokenizer.vocab_size == tree.vocab_size
        # BPE-level encoding round-trips through the reconstructed tree
        prompt = "the quick brown fox"
        ids = provider._tokenizer.encode(prompt)
        assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
        assert provider._tokenizer.decode(ids) == prompt
        assert len(ids) < len(prompt)


# =============================================================================
# main()
# =============================================================================


class TestMain:
    def _run_main(self, monkeypatch, argv, trainer_cls):
        calls = {"init": None, "train": [], "generate": []}

        class _Fake:
            def __init__(self, **kw):
                calls["init"] = kw

            def train(self, **kw):
                calls["train"].append(kw)
                return tp.TrainResult(
                    success=True, global_step=1, total_steps=1, final_loss=0.5, epochs_completed=1
                )

            def generate(self, prompt, max_tokens=200, temperature=0.8):
                calls["generate"].append((prompt, max_tokens, temperature))
                return "gen"

        monkeypatch.setattr(tp, "SloughGPTTrainer", _Fake)
        monkeypatch.setattr(sys, "argv", ["train_pipeline.py"] + argv)
        tp.main()
        return calls

    def test_main_default(self, monkeypatch, tmp_path, data_path):
        calls = self._run_main(
            monkeypatch, ["--data", data_path, "--max-steps", "1"], tp.SloughGPTTrainer
        )
        assert calls["init"]["max_steps"] == 1
        assert calls["init"]["n_embed"] == 128
        assert calls["train"] == [{}]
        assert calls["generate"] == [("First", 200, 0.8)]

    def test_main_resume_path(self, monkeypatch, tmp_path, data_path):
        calls = self._run_main(
            monkeypatch, ["--data", data_path, "--resume", "ck.soul"], tp.SloughGPTTrainer
        )
        assert calls["train"] == [{"resume": True, "resume_path": "ck.soul"}]

    def test_main_resume_latest(self, monkeypatch, tmp_path, data_path):
        calls = self._run_main(
            monkeypatch, ["--data", data_path, "--resume-latest"], tp.SloughGPTTrainer
        )
        assert calls["train"] == [{"resume": True, "resume_path": None}]

    def test_main_lora_flags(self, monkeypatch, tmp_path, data_path):
        calls = self._run_main(
            monkeypatch,
            ["--data", data_path, "--lora", "--lora-rank", "4", "--lora-alpha", "8.0"],
            tp.SloughGPTTrainer,
        )
        assert calls["init"]["use_lora"] is True
        assert calls["init"]["lora_rank"] == 4
        assert calls["init"]["lora_alpha"] == 8.0

    def test_main_resume_conflict_errors(self, monkeypatch, tmp_path, data_path):
        monkeypatch.setattr(
            sys,
            "argv",
            ["train_pipeline.py", "--data", data_path, "--resume", "a.soul", "--resume-latest"],
        )
        with pytest.raises(SystemExit):
            tp.main()


# =============================================================================
# load_corpus_text — single corpus-resolution path (tokenizer seam)
# =============================================================================


class TestLoadCorpusText:
    def test_plain_file(self, tmp_path):
        from domain.training._internal.train_pipeline import load_corpus_text

        p = tmp_path / "corpus.txt"
        p.write_text(DATA_TEXT, encoding="utf-8")
        assert load_corpus_text(str(p)) == DATA_TEXT

    def test_jsonl_text_extraction(self, tmp_path):
        from domain.training._internal.train_pipeline import load_corpus_text

        text_a = "alpha beta gamma delta epsilon zeta eta theta iota kappa. "
        text_b = "lambda mu nu xi omicron pi rho sigma tau upsilon phi. "
        p = tmp_path / "corpus.jsonl"
        p.write_text(
            json.dumps({"text": text_a}) + "\n" + json.dumps({"text": text_b}) + "\n",
            encoding="utf-8",
        )
        assert load_corpus_text(str(p)) == text_a + "\n" + text_b

    def test_dataset_name_resolution(self, tmp_path, monkeypatch):
        from domain.training._internal.train_pipeline import load_corpus_text

        monkeypatch.chdir(tmp_path)
        d = tmp_path / "data" / "corpus2"
        d.mkdir(parents=True)
        (d / "input.txt").write_text(DATA_TEXT, encoding="utf-8")
        assert load_corpus_text("corpus2") == DATA_TEXT

    def test_missing_source_error_parity(self, tmp_path):
        from domain.training._internal.train_pipeline import load_corpus_text

        missing = str(tmp_path / "missing.txt")
        with pytest.raises(FileNotFoundError) as exc_load:
            load_corpus_text(missing)
        with pytest.raises(FileNotFoundError) as exc_prepare:
            prepare_data(missing, block_size=8)
        assert str(exc_load.value) == str(exc_prepare.value)

    @pytest.mark.parametrize("source_kind", ["file", "dataset_name", "list", "ratio_list"])
    def test_parity_with_prepare_data(self, tmp_path, monkeypatch, source_kind):
        """prepare_data's char vocabulary is exactly the chars of load_corpus_text."""
        from domain.training._internal.train_pipeline import load_corpus_text

        monkeypatch.chdir(tmp_path)
        d = tmp_path / "data" / "corpus2"
        d.mkdir(parents=True)
        (d / "input.txt").write_text(DATA_TEXT, encoding="utf-8")
        f = tmp_path / "direct.txt"
        f.write_text(DATA_TEXT, encoding="utf-8")

        sources = {
            "file": str(f),
            "dataset_name": "corpus2",
            "list": ["corpus2"],
            "ratio_list": [("corpus2", 1.0)],
        }
        source = sources[source_kind]
        data, _n, stoi, _itos = prepare_data(source, block_size=8)
        text = load_corpus_text(source)
        assert sorted(stoi) == sorted(set(text))
        assert len(data) == len(text)


# =============================================================================
# dataset_signature — content-addressed dataset identity (card 20261104_081626)
# =============================================================================


class TestDatasetSignature:
    """The trainer records *what it trained on*, not *where the file was*.

    ``ModelLoader`` already implements the consumer half: family aliases
    (``sloughgpt``/``slonet``/…) require the same ``base_model`` AND the same
    non-empty ``dataset_signature``. These tests pin the missing producer half.
    """

    def test_static_file_records_nonempty_signature(self, data_path, tmp_path):
        """A static corpus yields a signature in the written identity."""
        from domain.inference._internal.slo_format import read_soul_identity

        t = make_trainer(data_path, tiny_config(tmp_path))
        assert t.dataset_signature, "signature must be computed at init, not at save"
        out = str(tmp_path / "ck" / "model")
        t.save(out)
        identity = read_soul_identity(out + ".soul")
        assert identity.get("dataset_signature") == t.dataset_signature
        assert len(identity["dataset_signature"]) == 64

    def test_signature_ignores_path(self, tmp_path):
        """Same bytes at two paths → same signature; the path is never hashed."""
        a = tmp_path / "one" / "corpus.txt"
        b = tmp_path / "two" / "renamed_corpus.txt"
        a.parent.mkdir()
        b.parent.mkdir()
        a.write_text(DATA_TEXT, encoding="utf-8")
        b.write_text(DATA_TEXT, encoding="utf-8")

        ta = make_trainer(str(a), tiny_config(tmp_path))
        tb = make_trainer(str(b), tiny_config(tmp_path))
        assert ta.dataset_signature == tb.dataset_signature

    def test_signature_discriminates_content(self, tmp_path):
        """Different bytes → different signature (no false interchangeability)."""
        a = tmp_path / "a.txt"
        b = tmp_path / "b.txt"
        a.write_text(DATA_TEXT, encoding="utf-8")
        b.write_text(DATA_TEXT + " and distinctly more text", encoding="utf-8")

        ta = make_trainer(str(a), tiny_config(tmp_path))
        tb = make_trainer(str(b), tiny_config(tmp_path))
        assert ta.dataset_signature != tb.dataset_signature

    def test_signature_stable_across_runs(self, data_path, tmp_path):
        """Two trainers over the same file agree — retraining proves equivalence."""
        t1 = make_trainer(data_path, tiny_config(tmp_path))
        t2 = make_trainer(data_path, tiny_config(tmp_path))
        assert t1.dataset_signature == t2.dataset_signature

    def test_integrity_hash_covers_signature(self, data_path, tmp_path):
        """The artifact hash must include the signature, or identity lies."""
        from domain.inference._internal.slo_format import read_soul_identity

        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "ck" / "model")
        t.save(out)
        identity = read_soul_identity(out + ".soul")
        assert identity.get("integrity_hash"), "integrity_hash must be recorded"

        # A profile WITHOUT the signature must hash differently.
        from domain.inference import create_soul_profile

        with_sig = create_soul_profile(name="x", dataset_signature=t.dataset_signature)
        without = create_soul_profile(name="x", dataset_signature="")
        assert with_sig.compute_hash() != without.compute_hash()

    def test_recipe_recorded_in_metadata(self, data_path, tmp_path):
        """The hashing recipe is stamped so a future change can't silently
        invalidate every recorded signature."""
        from domain.inference._internal.slo_format import load_soul

        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "ck" / "model")
        t.save(out)
        profile, _ = load_soul(out + ".soul")
        assert profile.metadata.get("dataset_signature_recipe") == "blake2b256/tokens/v1"

    def test_live_feed_source_records_no_signature(self, tmp_path, monkeypatch):
        """A live stream can't be proven equivalent — refuse, don't guess.

        Two runs over the same feed URL ingest different records, so a
        signature would claim interchangeability that doesn't hold. The
        loader already treats ``""`` as *refuse*, which is the honest answer.
        """
        from domain.inference._internal.slo_format import load_soul
        from domain.training._internal import training_feed as tf

        corpus = tmp_path / "data" / "api_conversations" / "corpus.jsonl"
        corpus.parent.mkdir(parents=True)
        # validate_training_data enforces a 200-char floor, so the seed record
        # has to be a real conversation rather than "ping"/"pong".
        corpus.write_text(
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Can the training flow read from a live feed and keep "
                                "ingesting records while the run is still going?"
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": (
                                "Yes — the feed sampler refreshes on a timer and pulls "
                                "new records in, so the corpus can grow mid-training "
                                "without restarting the job."
                            ),
                        },
                    ]
                }
            )
            + "\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(tf, "_REPO_ROOT", tmp_path)

        t = make_trainer("feed:api-conversations", tiny_config(tmp_path))
        assert t.dataset_signature == "", "live source must not claim an identity"
        out = str(tmp_path / "ck" / "model")
        t.save(out)
        profile, _ = load_soul(out + ".soul")
        assert profile.dataset_signature == ""
        assert profile.metadata.get("dataset_signature_reason") == ("live-source-not-reproducible")

    def test_signature_recipe_is_versioned(self, data_path, tmp_path):
        """The recipe string carries a version so a bump is a visible event."""
        t = make_trainer(data_path, tiny_config(tmp_path))
        assert "/v1" in t.dataset_signature_recipe


# =============================================================================
# backfill_soul_dataset_signature — repair pre-card souls (card 20261117_111044)
# =============================================================================


class TestDatasetSignatureBackfill:
    """A soul saved BEFORE card 20261104_081626 carries no signature, so the
    loader refuses it for dataset/family lookups. This repairs it honestly:
    recompute from the recorded ``training_dataset``, back up first, never
    overwrite an existing signature, never sign a live stream.
    """

    class _DummyModel:
        def state_dict(self):
            return {"w": np.zeros(4, dtype=np.float32)}

    @staticmethod
    def _legacy_soul(tmp_path, *, dataset: str, signature: str = "") -> str:
        from domain.inference import create_soul_profile, save_soul

        profile = create_soul_profile(
            name="legacy",
            base_model="sloughgpt",
            training_dataset=dataset,
            dataset_signature=signature,
        )
        path = str(tmp_path / "legacy.soul")
        save_soul(TestDatasetSignatureBackfill._DummyModel(), path, soul_profile=profile)
        return path

    def test_backfill_matches_producer_signature(self, data_path, tmp_path):
        """The core claim: the back-filled value equals what the trainer
        records fresh for the same corpus — otherwise the loader would be
        comparing two different hash conventions."""
        from domain.inference._internal.slo_format import load_soul, read_soul_identity
        from domain.training._internal.train_pipeline import backfill_soul_dataset_signature

        soul = self._legacy_soul(tmp_path, dataset=data_path)
        result = backfill_soul_dataset_signature(soul)

        identity = read_soul_identity(soul)
        producer = make_trainer(data_path, tiny_config(tmp_path))
        assert result["dataset_signature"] == producer.dataset_signature
        assert identity["dataset_signature"] == producer.dataset_signature
        assert len(identity["dataset_signature"]) == 64

        profile, _ = load_soul(soul)
        assert profile.metadata.get("dataset_signature_recipe") == "blake2b256/tokens/v1"

    def test_backfill_creates_restorable_backup(self, data_path, tmp_path):
        from pathlib import Path

        from domain.training._internal.train_pipeline import backfill_soul_dataset_signature

        soul = self._legacy_soul(tmp_path, dataset=data_path)
        original = Path(soul).read_bytes()
        result = backfill_soul_dataset_signature(soul)

        backup = Path(result["backup_path"])
        assert backup.is_file()
        assert backup.read_bytes() == original  # byte-identical restore point

    def test_backfill_refuses_live_source(self, tmp_path):
        from domain.training._internal.train_pipeline import backfill_soul_dataset_signature

        soul = self._legacy_soul(tmp_path, dataset="feed:api-conversations")
        with pytest.raises(ValueError, match="live source"):
            backfill_soul_dataset_signature(soul)

    def test_backfill_refuses_existing_signature(self, data_path, tmp_path):
        from pathlib import Path

        from domain.training._internal.train_pipeline import backfill_soul_dataset_signature

        soul = self._legacy_soul(tmp_path, dataset=data_path, signature="d" * 64)
        before = Path(soul).read_bytes()
        with pytest.raises(ValueError, match="already"):
            backfill_soul_dataset_signature(soul)
        assert Path(soul).read_bytes() == before  # refusal leaves the file alone


class TestSaveCheckpointMixDataPath:
    """``save_checkpoint`` must accept the curriculum's mix spec.

    A stage mix is ``[(path, ratio), ...]`` (what ``compute_stage_mix``
    hands the trainer); checkpoint naming assumed ``str`` and raised
    ``TypeError: argument should be a str ... not 'list'`` — found by the
    calibration run, which uses the real trainer end-to-end
    (card 20261115_081635).
    """

    def test_mix_list_produces_checkpoint_named_after_first_corpus(self, tmp_path):
        corpus = tmp_path / "mixdir" / "corpus.txt"
        corpus.parent.mkdir()
        corpus.write_text(DATA_TEXT, encoding="utf-8")
        t = make_trainer(str(corpus), tiny_config(tmp_path))
        # exactly what compute_stage_mix / run_curriculum pass as data_path
        t.data_path = [(str(corpus), 1.0)]

        t.save_checkpoint({}, is_final=True)

        saved = list((tmp_path / "ckpts").glob("*.soul"))
        assert saved, "mix data_path must still produce a .soul checkpoint"
        assert saved[0].name.startswith("mixdir_")  # named after first corpus dir

    def test_str_data_path_naming_unchanged(self, tmp_path):
        """The str path is the historical behaviour — byte-identical."""
        corpus = tmp_path / "singledir" / "corpus.txt"
        corpus.parent.mkdir()
        corpus.write_text(DATA_TEXT, encoding="utf-8")
        t = make_trainer(str(corpus), tiny_config(tmp_path))

        t.save_checkpoint({}, is_final=True)

        saved = list((tmp_path / "ckpts").glob("*.soul"))
        assert saved and saved[0].name.startswith("singledir_")


class TestSaveEwcSnapshot:
    """``save_ewc_snapshot`` must honour ewc.py's ``loss_fn(outputs, targets)``.

    The closure handed to ``save_task_snapshot`` declared
    ``_loss_fn(model, batch)`` and unpacked the batch itself, but ewc.py
    calls ``loss_fn(outputs, targets)`` at every site (Fisher estimate,
    optimal-loss pass, ``forward_and_ewc``): a ``(batch, block)`` target
    array unpacked into two names raised ``too many values to unpack
    (expected 2)``, the exception was swallowed by ``except Exception``,
    and every trainer EWC snapshot silently failed — curriculum stage
    boundaries and the default post-run snapshot alike (found by the
    calibration run, card 20261115_081635 follow-up).

    ``batch_size`` must exceed 2 in this test: at batch_size=2 the unpack
    silently succeeds with the wrong x/y instead of raising.
    """

    def test_snapshot_saved_and_recorded(self, tmp_path, data_path):
        cfg = tiny_config(tmp_path, use_ewc=True, batch_size=4, ewc_num_samples=4)
        t = make_trainer(data_path, cfg)
        assert t._ewc is not None

        ok = t.save_ewc_snapshot("stage1", "stage one")

        assert ok is True, (
            "save_ewc_snapshot failed — _loss_fn must match ewc.py's "
            "loss_fn(outputs, targets) contract"
        )
        assert t._ewc.current_task == "stage1"
        assert "stage1" in t._ewc.task_snapshots
        snap = t._ewc.task_snapshots["stage1"]
        assert snap.num_samples > 0
        assert np.isfinite(snap.optimal_loss)


# =============================================================================
# BatchArray spine — adapters enter SloughGPTTrainer (ADR-002 §2/§4)
# =============================================================================


class TestBatchArraySpine:
    """The deferred spine (ADR-002 §4): the trainer's data door accepts a
    ``BatchArray``, so the chat-sft seed trains through the ONE loader —
    never a second data path beside the str/list doors (card 20261101_052145)."""

    @pytest.fixture
    def seed_array(self):
        from pathlib import Path

        from domain.training._internal.chat_sft_adapter import build

        seed = Path(__file__).resolve().parents[1] / "fixtures" / "chat_sft_seed.jsonl"
        return build(seed)

    def test_load_corpus_text_renders_records_not_json(self, seed_array):
        from domain.training._internal.train_pipeline import load_corpus_text

        text = load_corpus_text(seed_array)
        assert "User:" in text and "Tool call:" in text
        assert '{"id"' not in text  # never train on JSON syntax

    def test_prepare_data_parity_for_batch_array(self, seed_array):
        """Same parity invariant as the str/list doors: vocab == the text's chars."""
        from domain.training._internal.train_pipeline import load_corpus_text

        data, _n, stoi, _itos = prepare_data(seed_array, block_size=8)
        text = load_corpus_text(seed_array)
        assert sorted(stoi) == sorted(set(text))
        assert len(data) == len(text)

    def test_heldout_records_never_reach_the_trainer_text(self):
        """build()'s default split holds at the trainer door: the held-out
        marker (seed-064) is absent from train text, present in split=None."""
        from pathlib import Path

        from domain.training._internal.chat_sft_adapter import build
        from domain.training._internal.train_pipeline import load_corpus_text

        seed = Path(__file__).resolve().parents[1] / "fixtures" / "chat_sft_seed.jsonl"
        marker = "power of 16"  # seed-064, split=heldout
        assert marker not in load_corpus_text(build(seed))
        assert marker in load_corpus_text(build(seed, split=None))

    def test_trainer_constructs_and_steps_from_batch_array(self, seed_array, tmp_path):
        cfg = tiny_config(tmp_path, max_steps=2)
        t = SloughGPTTrainer(seed_array, config=cfg)
        assert len(t.train_data) > 0
        t.train()
        assert t.global_step >= 1
        assert t._last_train_loss is not None
        # static array → content-addressed identity (not "live, no signature")
        assert t.dataset_signature

    def test_trainer_init_boots_adapter_registry(self, data_path, tmp_path, monkeypatch):
        """ADR-002 §4: the trainer's real boot calls BOOT_MODULES — a broken
        adapter dies at construction, never mid-epoch."""
        import domain.training._internal.adapter_registry as ar

        calls = []
        monkeypatch.setattr(ar, "boot", lambda: calls.append("booted") or [])
        make_trainer(data_path, tiny_config(tmp_path))
        assert calls, "trainer construction must boot the adapter registry"

    def test_spec_paths_declares_source_not_records(self, seed_array):
        paths = tp._spec_paths(seed_array)
        assert paths == [str(seed_array.source)]
        assert not any("User:" in p for p in paths)  # never dump the corpus

    def test_soul_metadata_records_source_path(self, seed_array, tmp_path):
        from domain.inference._internal.slo_format import read_soul_identity

        t = SloughGPTTrainer(seed_array, config=tiny_config(tmp_path))
        out = str(tmp_path / "ck" / "model")
        t.save(out)
        identity = read_soul_identity(out + ".soul")
        assert identity.get("training_dataset") == str(seed_array.source)


# =============================================================================
# Content-addressed model versions (card 20261125_124628)
# =============================================================================


class TestSaveStampsModelVersion:
    def _version(self, path):
        from domain.inference._internal.slo_format import load_soul

        profile, _ = load_soul(path)
        return profile.metadata["version"]

    def test_save_stamps_version_record(self, data_path, tmp_path):
        from domain.training._internal.model_versions import WEIGHTS_RECIPE, state_dict_version

        t = make_trainer(data_path, tiny_config(tmp_path))
        out = str(tmp_path / "ckpts" / "v1")
        t.save(out)

        version = self._version(out + ".soul")
        assert len(version["id"]) == 64
        int(version["id"], 16)  # hex
        assert version["id"] == state_dict_version(t.model.state_dict())
        assert version["recipe"] == WEIGHTS_RECIPE
        assert version["parent"] == "genesis"
        assert version["kind"] == "fine-tune"
        assert version["merged"] is True

    def test_distinct_weights_get_distinct_ids(self, data_path, tmp_path):
        t1 = make_trainer(data_path, tiny_config(tmp_path))
        t1.save(str(tmp_path / "ckpts" / "a"))
        t2 = make_trainer(data_path, tiny_config(tmp_path))
        t2.save(str(tmp_path / "ckpts" / "b"))
        assert self._version(str(tmp_path / "ckpts" / "a.soul"))["id"] != self._version(
            str(tmp_path / "ckpts" / "b.soul")
        )

    def test_resume_records_parent(self, data_path, tmp_path):
        t1 = make_trainer(data_path, tiny_config(tmp_path))
        v1_path = str(tmp_path / "ckpts" / "v1")
        t1.save(v1_path)
        v1_id = self._version(v1_path + ".soul")["id"]

        bundle = _load_soul_checkpoint(v1_path + ".soul")
        assert bundle["version"]["id"] == v1_id

        t2 = make_trainer(data_path, tiny_config(tmp_path))
        t2._restore_from_checkpoint_bundle(bundle)
        # Train a step so the resumed weights actually move — otherwise the
        # version id (a content hash of the weights) is unchanged by design.
        t2.train_step()
        v2_path = str(tmp_path / "ckpts" / "v2")
        t2.save(v2_path)

        version = self._version(v2_path + ".soul")
        assert version["parent"] == v1_id
        assert version["id"] != v1_id
