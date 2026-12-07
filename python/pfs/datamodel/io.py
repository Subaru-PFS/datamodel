"""Input/output helpers"""

from typing import Optional

import astropy.io.fits
import numpy as np

__all__ = ("BinTableReader",)


# Numpy dtypes for FITS binary table variable-length array element codes
_VARIABLE_DTYPES = {
    "B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8", "A": "S1"
}


class BinTableReader:
    """Read rows of a FITS binary table efficiently

    astropy converts an entire variable-length array column when any element
    of it is accessed, which is slow. Here we read variable-length arrays for
    individual rows directly from the heap. Fixed-width columns are read (and
    cached) as whole columns, which is fast.

    Parameters
    ----------
    hdu : `astropy.io.fits.BinTableHDU`
        FITS binary table.
    """

    def __init__(self, hdu: astropy.io.fits.BinTableHDU):
        self.data = hdu.data
        self.names = list(hdu.columns.names)
        self.numRows = len(self.data)
        self._columns: dict[str, np.ndarray] = {}
        self._variable: dict[str, str] = {}  # Element code of variable-length array columns
        for col in hdu.columns:
            code = getattr(col.format, "p_format", None)
            if code in _VARIABLE_DTYPES:
                self._variable[col.name] = code
            elif code:
                self._variable[col.name] = ""  # Unsupported: use astropy's conversion
        self._raw: Optional[np.ndarray] = None
        self._heap: Optional[np.ndarray] = None
        try:
            if hdu.fileinfo() is None:
                pass  # Not read from a file: use astropy's conversion
            elif self.data._heapsize == 0:
                # Avoid _get_heap_data, which converts every column when there's no heap
                self._heap = np.zeros(0, dtype=np.ubyte)
            elif self.data._get_raw_data() is not None:
                self._heap = self.data._get_heap_data()
            if self._heap is not None:
                # Raw records: variable-length arrays appear as (count, offset) descriptors
                self._raw = np.ndarray.view(self.data, np.ndarray)
        except AttributeError:
            # Private astropy API changed: fall back to astropy's own conversion
            self._raw = None
            self._heap = None

    def column(self, name: str) -> np.ndarray:
        """Return an entire fixed-width column

        Parameters
        ----------
        name : `str`
            Column name.

        Returns
        -------
        array : `numpy.ndarray`
            Column values.
        """
        if name not in self._columns:
            self._columns[name] = np.asarray(self.data.field(name))
        return self._columns[name]

    def array(self, name: str, row: int) -> np.ndarray:
        """Return a single element of a column

        Parameters
        ----------
        name : `str`
            Column name.
        row : `int`
            Row index.

        Returns
        -------
        value : `numpy.ndarray`
            Element value.
        """
        if name not in self._variable:
            return self.column(name)[row]
        if self._heap is None or not self._variable[name]:
            return np.asarray(self.data.field(name)[row])
        count, offset = self._raw[name][row]
        dtype = np.dtype(_VARIABLE_DTYPES[self._variable[name]])
        array = np.frombuffer(self._heap, dtype=dtype, count=int(count), offset=int(offset))
        return array.astype(dtype.newbyteorder("="))

    def elements(self, name: str) -> list:
        """Return all elements of a column as a list

        Parameters
        ----------
        name : `str`
            Column name.

        Returns
        -------
        values : `list`
            Column values; variable-length arrays are `numpy.ndarray`.
        """
        if name in self._variable:
            return [self.array(name, ii) for ii in range(self.numRows)]
        return list(self.column(name))

    def string(self, name: str, row: int) -> str:
        """Return a single element of a string column

        Parameters
        ----------
        name : `str`
            Column name.
        row : `int`
            Row index.

        Returns
        -------
        value : `str`
            String value.
        """
        if name not in self._variable:
            value = self.column(name)[row]
            return value.decode() if isinstance(value, bytes) else str(value)
        if self._heap is None or self._variable[name] != "A":
            return "".join(np.char.decode(self.data.field(name)[row].astype("S")))
        count, offset = self._raw[name][row]
        return bytes(self._heap[int(offset):int(offset) + int(count)]).decode()

    def groupRows(self, name: str) -> dict[object, np.ndarray]:
        """Group the rows by the value of a column

        Parameters
        ----------
        name : `str`
            Column name.

        Returns
        -------
        groups : `dict` mapping value to `numpy.ndarray` of `int`
            Row indices for each value, in the original order.
        """
        values = self.column(name)
        order = np.argsort(values, kind="stable")
        unique, starts = np.unique(values[order], return_index=True)
        return dict(zip(unique.tolist(), np.split(order, starts[1:])))
