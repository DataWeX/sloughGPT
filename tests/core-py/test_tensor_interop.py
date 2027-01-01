"""Tensor interop: np.asarray, dtype, tolist/flatten, and int64 preservation.

Guarantees the "generate returns a Tensor" contract stays usable from
ndarray-style code: ``np.asarray(tensor)`` yields the values (not an object
array of reprs), the dtype is exposed, and int64 token ids survive via
``_raw``/``.long()`` (the default ctor intentionally upcasts to float32).
"""

import numpy as np

from domain.training._internal.slonet import Tensor


def test_tensor_array_interop():
    t = Tensor(np.array([[1, 2], [3, 4]], dtype=np.int64), _raw=True)
    assert t.dtype == np.int64
    arr = np.asarray(t)
    assert arr.dtype == np.int64
    np.testing.assert_array_equal(arr, t.data)
    assert t.tolist() == [[1, 2], [3, 4]]
    assert t.flatten().tolist() == [1, 2, 3, 4]
    # dtype cast through __array__
    assert np.asarray(t, dtype=np.float32).dtype == np.float32


def test_tensor_default_ctor_upcasts_and_long_restores_int64():
    # Documented: the default ctor upcasts non-float32 to float32; use
    # _raw=True or .long() to keep int64.
    t = Tensor(np.array([1, 2, 3], dtype=np.int64))
    assert t.dtype == np.float32
    assert t.long().dtype == np.int64
