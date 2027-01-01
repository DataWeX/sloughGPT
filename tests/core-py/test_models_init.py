"""Tests for domain.models — ModelInterface, ModelLoader, SloughGPTModel."""

import numpy as np
import pytest

from domain.training._internal.slonet import Tensor


def _ids(out):
    """Token ids from a generate result (Tensor .data or ndarray)."""
    return out.data if isinstance(out, Tensor) else np.asarray(out)


class TestModelLoader:
    def test_register_and_load_external(self):
        from domain.models import ModelLoader

        class DummyModel:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        ModelLoader.register("test_dummy", DummyModel)
        result = ModelLoader._load_external_model("test_dummy", {"foo": "bar"})
        assert isinstance(result, DummyModel)
        assert result.kwargs["foo"] == "bar"

    def test_register_loader_dispatch(self):
        from domain.models import ModelLoader

        def my_loader(path, device, **kwargs):
            return {"path": path, "device": device}

        ModelLoader.register_loader(".myext", my_loader)
        result = ModelLoader.load("/tmp/test.myext")
        assert result["path"] == "/tmp/test.myext"
        assert result["device"] == "cpu"

    def test_unknown_external_model_raises(self):
        from domain.models import ModelLoader

        with pytest.raises(ValueError, match="Unknown model_type"):
            ModelLoader._load_external_model("nonexistent_type", {})

    def test_gguf_without_llama_cpp_raises(self):
        from domain.models import ModelLoader

        try:
            import llama_cpp  # noqa: F401

            pytest.skip("llama-cpp-python installed, can't test ImportError")
        except ImportError:
            with pytest.raises(NotImplementedError, match="llama-cpp-python"):
                ModelLoader._load_gguf("/tmp/model.gguf", device="cpu")


class TestSloughGPTModel:
    @pytest.fixture
    def small_model(self):
        from domain.models import SloughGPTModel

        return SloughGPTModel(
            vocab_size=256,
            n_embed=32,
            n_layer=2,
            n_head=2,
            block_size=16,
            max_seq_len=64,
        )

    def test_config(self, small_model):
        cfg = small_model.config()
        assert cfg["vocab_size"] == 256
        assert cfg["n_embed"] == 32
        assert cfg["n_layer"] == 2
        assert cfg["n_head"] == 2
        assert cfg["model_type"] == "sloughgpt"

    def test_num_parameters(self, small_model):
        assert small_model.num_parameters() > 0

    def test_get_model_size_mb(self, small_model):
        size = small_model.get_model_size_mb()
        assert size > 0

    def test_state_dict_has_config(self, small_model):
        sd = small_model.state_dict()
        assert "config" in sd
        assert sd["config"]["vocab_size"] == 256

    def test_state_dict_load_state_dict_roundtrip(self, small_model):
        sd = small_model.state_dict()
        from domain.models import SloughGPTModel

        new_model = SloughGPTModel(
            vocab_size=256,
            n_embed=32,
            n_layer=2,
            n_head=2,
            block_size=16,
            max_seq_len=64,
        )
        new_model.load_state_dict(sd)
        # Verify params match
        for (k1, p1), (k2, p2) in zip(
            small_model.state_dict().items(),
            new_model.state_dict().items(),
            strict=False,
        ):
            if k1 == "config":
                continue
            assert k1 == k2
            np.testing.assert_array_equal(p1.data, p2.data)

    def test_to_device(self, small_model):
        result = small_model.to("cuda")
        assert result is small_model
        assert small_model._device == "cuda"

    def test_eval(self, small_model):
        result = small_model.eval()
        assert result is small_model

    def test_generate_returns_int64_token_ids(self, small_model):
        # Regression: generate used to wrap token IDs in the float32-only autograd
        # Tensor, upcasting int64 ids to float32. The public generate must return
        # an int64 Tensor whose .data (and np.asarray) is integer-valued.
        small_model.eval()
        prompt = np.array([[1, 2, 3, 4]], dtype=np.int64)

        greedy = small_model.generate(prompt, max_new_tokens=8, temperature=0.0, eos_token=None)
        assert isinstance(greedy, Tensor), f"expected Tensor, got {type(greedy).__name__}"
        arr = _ids(greedy)
        assert arr.dtype == np.int64
        assert arr.shape == (1, 4 + 8)
        assert np.issubdtype(arr.dtype, np.integer)

        sampled = small_model.generate(
            prompt, max_new_tokens=8, temperature=0.9, top_k=16, eos_token=None
        )
        assert isinstance(sampled, Tensor)
        arr = _ids(sampled)
        assert arr.dtype == np.int64
        assert arr.shape == (1, 4 + 8)
        # every token must be a valid vocab index (usable for detokenize/embedding)
        assert _ids(sampled).min() >= 0
        assert _ids(sampled).max() < 256

        # 1-D input and int32 input still yield int64 ids
        one_d = small_model.generate(
            np.array([1, 2, 3], dtype=np.int64), max_new_tokens=4, temperature=0.0, eos_token=None
        )
        assert _ids(one_d).dtype == np.int64
        int32_in = small_model.generate(
            np.array([[1, 2]], dtype=np.int32), max_new_tokens=4, temperature=0.0, eos_token=None
        )
        assert _ids(int32_in).dtype == np.int64

    def test_train_mode(self, small_model):
        result = small_model.train_mode()
        assert result is small_model

    def test_clear_kv_cache(self, small_model):
        small_model.clear_kv_cache()  # should not raise

    def test_freeze_embeddings(self, small_model):
        small_model.freeze_embeddings()
        assert small_model.layers[0].weight.requires_grad is False

    def test_forward(self, small_model):
        input_ids = np.array([[1, 2, 3, 4]], dtype=np.int32)
        logits, loss = small_model.forward(input_ids)
        assert logits is not None
        # No targets → loss is None
        assert loss is None

    def test_forward_with_targets(self, small_model):
        input_ids = np.array([[1, 2, 3, 4]], dtype=np.int32)
        targets = np.array([[2, 3, 4, 5]], dtype=np.int32)
        logits, loss = small_model.forward(input_ids, targets=targets)
        assert logits is not None
        assert loss is not None

    def test_generate(self, small_model):
        input_ids = np.array([[1, 2, 3]], dtype=np.int32)
        result = small_model.generate(input_ids, max_new_tokens=5)
        assert isinstance(result, Tensor), f"expected Tensor, got {type(result).__name__}"
        arr = np.asarray(result)
        assert arr.ndim == 2
        assert arr.shape[0] == 1
        assert arr.shape[1] > 3  # generated at least some tokens

    def test_generate_forwards_eos_token_and_kwargs(self, small_model, monkeypatch):
        """`eos_token` and sampling kwargs must reach SloTransformer.generate.

        Regression: the override hardcoded ``eos_token=0`` and silently
        discarded ``**kwargs``, so callers requesting ``eos_token=None``
        (full-length samples) or ``repetition_penalty`` got neither.
        """
        from domain.training._internal import slonet

        captured: dict = {}

        def fake_generate(self, input_ids, **kw):
            captured.update(kw)
            return slonet.Tensor(np.asarray(input_ids))

        monkeypatch.setattr(slonet.SloTransformer, "generate", fake_generate)
        small_model.generate(
            np.array([[1, 2, 3]], dtype=np.int32),
            max_new_tokens=4,
            eos_token=None,
            repetition_penalty=1.5,
        )
        assert captured.get("eos_token") is None, "eos_token kwarg was dropped"
        assert captured.get("repetition_penalty") == 1.5, "sampling kwargs were dropped"


class TestAliases:
    """Symbols still re-exported from domain.models.

    The pre-rename compatibility aliases (RMSNorm, SloughGPTAttention,
    SloughGPTBlock, SwiGLU -> their Slo* canonicals) were removed from
    domain/models/__init__.py. The canonical classes live on in
    domain/training/_internal/slonet.py (SloRMSNorm:2612,
    SloTransformerBlock:2660, SloMultiHeadAttention:3078, SloFeedForward:3516)
    and nothing outside this file imported the aliases, so their identity
    assertions were dropped rather than re-pointed -- `assert X is X` on two
    names for the same class would assert nothing.
    """

    def test_rotate_half_callable(self):
        from domain.models import rotate_half

        assert callable(rotate_half)

    def test_apply_rotary_pos_emb_callable(self):
        from domain.models import apply_rotary_pos_emb

        assert callable(apply_rotary_pos_emb)
