"""Utilities for testing datamodel classes"""

import enum
import math
import pickle
from collections.abc import Mapping
from typing import Any, Callable, Optional
from unittest import TestCase

import astropy.io.fits
import astropy.table
import numpy as np

__all__ = ("assertObjectsEqual", "assertPickleRoundTrip")


def assertObjectsEqual(testCase: TestCase, left: Any, right: Any, path: str = "obj", _memo=None):
    """Assert that two objects are equal, recursing through their contents

    This is intended for comparing an object with a copy of itself (e.g., one
    that has been round-tripped through pickle), for classes that don't
    implement ``__eq__``. Objects are compared by type and then, depending on
    the type, by value, element-by-element or attribute-by-attribute.
    Floating-point ``NaN`` values compare equal to each other.

    Parameters
    ----------
    testCase : `unittest.TestCase`
        Test case, for making assertions.
    left, right : `Any`
        Objects to compare.
    path : `str`, optional
        Description of the objects being compared, for error messages.
    """
    if _memo is None:
        _memo = set()
    key = (id(left), id(right))
    if key in _memo:
        return  # Already compared these, or in the process of doing so (reference cycle)
    _memo.add(key)

    testCase.assertIs(type(left), type(right), msg=path)
    if left is None:
        return
    if isinstance(left, enum.Enum):
        testCase.assertEqual(left, right, msg=path)
        return
    if isinstance(left, np.ndarray):
        testCase.assertEqual(left.dtype, right.dtype, msg=path)
        testCase.assertEqual(left.shape, right.shape, msg=path)
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right), err_msg=path)
        if isinstance(left, np.ma.MaskedArray):
            np.testing.assert_array_equal(np.ma.getmaskarray(left), np.ma.getmaskarray(right), err_msg=path)
        elif hasattr(left, "__dict__"):
            # Subclass with attributes; ignore private attributes (e.g., astropy's FITS_rec caches)
            leftAttrs = {kk: vv for kk, vv in vars(left).items() if not kk.startswith("_")}
            rightAttrs = {kk: vv for kk, vv in vars(right).items() if not kk.startswith("_")}
            assertObjectsEqual(testCase, leftAttrs, rightAttrs, f"{path}.__dict__", _memo)
        return
    if isinstance(left, astropy.table.Table):
        testCase.assertEqual(left.colnames, right.colnames, msg=path)
        np.testing.assert_array_equal(left.as_array(), right.as_array(), err_msg=path)
        assertObjectsEqual(testCase, dict(left.meta), dict(right.meta), f"{path}.meta", _memo)
        return
    if isinstance(left, astropy.table.Row):
        np.testing.assert_array_equal(left.as_void(), right.as_void(), err_msg=path)
        return
    if isinstance(left, (float, np.floating)) and math.isnan(left):
        testCase.assertTrue(math.isnan(right), msg=path)
        return
    if isinstance(left, (str, bytes, int, float, complex, bool, np.generic, type, set, frozenset)):
        testCase.assertEqual(left, right, msg=path)
        return
    if isinstance(left, astropy.io.fits.Header):
        testCase.assertEqual(
            [tuple(card) for card in left.cards], [tuple(card) for card in right.cards], msg=path
        )
        return
    if isinstance(left, astropy.io.fits.HDUList):
        testCase.assertEqual(len(left), len(right), msg=path)
        for ii, (ll, rr) in enumerate(zip(left, right)):
            assertObjectsEqual(testCase, ll, rr, f"{path}[{ii}]", _memo)
        return
    if isinstance(left, astropy.io.fits.hdu.base._BaseHDU):
        assertObjectsEqual(testCase, left.header, right.header, f"{path}.header", _memo)
        if left.data is None or right.data is None:
            testCase.assertIs(left.data, right.data, msg=f"{path}.data")
        else:
            np.testing.assert_array_equal(left.data, right.data, err_msg=f"{path}.data")
        return
    if type(left).__module__.startswith("pandas.") and hasattr(left, "equals"):
        # pandas DataFrame or Series; avoid importing pandas, which isn't a dependency
        testCase.assertTrue(left.equals(right), msg=path)
        return
    if isinstance(left, Mapping):
        testCase.assertEqual(set(left.keys()), set(right.keys()), msg=path)
        for kk in left.keys():
            assertObjectsEqual(testCase, left[kk], right[kk], f"{path}[{kk!r}]", _memo)
        if hasattr(left, "__dict__"):  # Mapping subclass with attributes
            assertObjectsEqual(testCase, vars(left), vars(right), f"{path}.__dict__", _memo)
        return
    if isinstance(left, (list, tuple)):
        testCase.assertEqual(len(left), len(right), msg=path)
        for ii, (ll, rr) in enumerate(zip(left, right)):
            assertObjectsEqual(testCase, ll, rr, f"{path}[{ii}]", _memo)
        return
    if hasattr(left, "__dict__"):
        assertObjectsEqual(testCase, vars(left), vars(right), f"{path}.__dict__", _memo)
        return
    testCase.assertEqual(left, right, msg=path)


def assertPickleRoundTrip(
    testCase: TestCase,
    obj: Any,
    compare: Optional[Callable[[Any, Any], None]] = None,
) -> Any:
    """Assert that an object survives a round-trip through pickle

    Parameters
    ----------
    testCase : `unittest.TestCase`
        Test case, for making assertions.
    obj : `Any`
        Object to pickle and unpickle.
    compare : callable, optional
        Function that asserts that the original object and the unpickled copy
        are equal. Called with the original and the copy. If not provided, we
        use `assertObjectsEqual`.

    Returns
    -------
    copy : `Any`
        Unpickled copy of the object.
    """
    copy = pickle.loads(pickle.dumps(obj))
    testCase.assertIs(type(copy), type(obj))
    if compare is None:
        assertObjectsEqual(testCase, obj, copy)
    else:
        compare(obj, copy)
    return copy
