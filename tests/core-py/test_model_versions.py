"""Content-addressed model versions (card 20261125_124628).

The version id is the model's identity, so these tests pin the properties that
make it trustworthy: deterministic, order-independent, layout-normalised, and
sensitive to every way two weight sets can differ (value, dtype, shape, name).
The non-array skip is pinned too — ``SloughGPTModel.state_dict()`` carries a
``config`` dict that must not perturb the id.
"""

from __future__ import annotations

import re

import numpy as np

from domain.training._internal.model_versions import (
    WEIGHTS_RECIPE,
    state_dict_version,
    version_metadata,
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sd() -> dict[str, np.ndarray]:
    return {
        "tok_emb.weight": np.arange(24, dtype=np.float32).reshape(4, 6),
        "blocks.0.ff.w1.weight": np.linspace(-1, 1, 30, dtype=np.float32).reshape(5, 6),
    }


class TestStateDictVersion:
    def test_is_64_hex(self):
        assert _HEX64.match(state_dict_version(_sd()))

    def test_deterministic(self):
        assert state_dict_version(_sd()) == state_dict_version(_sd())

    def test_key_order_does_not_matter(self):
        a = _sd()
        b = {
            "blocks.0.ff.w1.weight": a["blocks.0.ff.w1.weight"],
            "tok_emb.weight": a["tok_emb.weight"],
        }
        assert list(a) != list(b)
        assert state_dict_version(a) == state_dict_version(b)

    def test_value_change_changes_id(self):
        a = _sd()
        b = _sd()
        b["tok_emb.weight"] = b["tok_emb.weight"] + 1
        assert state_dict_version(a) != state_dict_version(b)

    def test_dtype_change_changes_id(self):
        a = {"w": np.ones(4, dtype=np.float32)}
        b = {"w": np.ones(4, dtype=np.float64)}
        assert state_dict_version(a) != state_dict_version(b)

    def test_shape_change_changes_id(self):
        # Identical element count and bytes, different layout — must not collide.
        a = {"w": np.arange(24, dtype=np.float32).reshape(4, 6)}
        b = {"w": np.arange(24, dtype=np.float32).reshape(6, 4)}
        assert state_dict_version(a) != state_dict_version(b)

    def test_name_change_changes_id(self):
        a = {"w": np.ones(4, dtype=np.float32)}
        b = {"v": np.ones(4, dtype=np.float32)}
        assert state_dict_version(a) != state_dict_version(b)

    def test_layout_does_not_change_id(self):
        a = np.arange(24, dtype=np.float32).reshape(4, 6)
        non_contiguous = np.ascontiguousarray(a.T).T
        assert not non_contiguous.flags.c_contiguous
        assert state_dict_version({"w": a}) == state_dict_version({"w": non_contiguous})

    def test_non_array_entries_are_skipped(self):
        # SloughGPTModel.state_dict() appends its config dict; architecture that
        # matters is already in the shapes, so the dict must not perturb the id.
        plain = _sd()
        with_config = dict(plain, config={"n_embed": 16, "n_layer": 1})
        assert state_dict_version(plain) == state_dict_version(with_config)

    def test_torch_like_tensor_matches_numpy(self):
        class _FakeTensor:
            def __init__(self, array):
                self._array = array

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self._array

        array = np.arange(6, dtype=np.float32)
        assert state_dict_version({"w": _FakeTensor(array)}) == state_dict_version({"w": array})

    def test_empty_state_dict_is_stable(self):
        assert state_dict_version({}) == state_dict_version({})
        assert _HEX64.match(state_dict_version({}))


class TestVersionMetadata:
    def test_fine_tune_defaults(self):
        record = version_metadata(_sd(), parent="genesis")
        assert record["id"] == state_dict_version(_sd())
        assert record["recipe"] == WEIGHTS_RECIPE
        assert record["kind"] == "fine-tune"
        assert record["merged"] is True
        assert record["parent"] == "genesis"

    def test_adapter_is_separable(self):
        record = version_metadata(_sd(), parent="abc", kind="adapter", merged=False)
        assert record["kind"] == "adapter"
        assert record["merged"] is False
        assert record["parent"] == "abc"

    def test_parent_omitted_when_none(self):
        assert "parent" not in version_metadata(_sd())

    def test_version_record_is_inside_integrity_hash(self):
        from domain.inference._internal.slo_format import create_soul_profile

        profile = create_soul_profile(
            name="x", version_metadata=version_metadata(_sd(), parent="genesis")
        )
        with_version = profile.compute_hash()
        del profile.metadata["version"]
        assert profile.compute_hash() != with_version
