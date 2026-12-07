import sys
import unittest

import astropy.io.fits
import numpy as np

import lsst.utils.tests
from pfs.datamodel.io import BinTableReader


class BinTableReaderTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12345)
        self.length = [3, 0, 5, 1]
        self.floats = [self.rng.uniform(size=ll).astype(np.float32) for ll in self.length]
        self.ints = [self.rng.integers(1000, size=ll).astype(np.int64) for ll in self.length]
        self.strings = ["a string", "", "with\nnewline", "x"]
        self.hdu = astropy.io.fits.BinTableHDU.from_columns(
            [
                astropy.io.fits.Column("index", "J", array=np.arange(len(self.length))),
                astropy.io.fits.Column("label", "8A", array=["b", "a", "b", "c"]),
                astropy.io.fits.Column("floats", "PE()", array=self.floats),
                astropy.io.fits.Column("ints", "QK()", array=self.ints),
                astropy.io.fits.Column("strings", "PA()", array=self.strings),
            ],
            name="TABLE",
        )

    def checkReader(self, reader: BinTableReader):
        """Check that the reader returns the values written"""
        self.assertEqual(reader.numRows, len(self.length))
        self.assertEqual(reader.names, ["index", "label", "floats", "ints", "strings"])
        np.testing.assert_array_equal(reader.column("index"), np.arange(len(self.length)))
        for ii in range(len(self.length)):
            np.testing.assert_array_equal(reader.array("floats", ii), self.floats[ii])
            self.assertEqual(reader.array("floats", ii).dtype, np.float32)
            np.testing.assert_array_equal(reader.array("ints", ii), self.ints[ii])
            self.assertEqual(reader.array("ints", ii).dtype, np.int64)
            self.assertEqual(reader.string("strings", ii), self.strings[ii])
        self.assertEqual([reader.string("label", ii) for ii in range(len(self.length))], ["b", "a", "b", "c"])
        elements = reader.elements("floats")
        for ee, ff in zip(elements, self.floats):
            np.testing.assert_array_equal(ee, ff)
        groups = reader.groupRows("label")
        self.assertEqual(set(groups.keys()), {"a", "b", "c"})
        np.testing.assert_array_equal(groups["b"], [0, 2])

    def testMemory(self):
        """Test reading a table in memory (uses astropy's conversion)"""
        self.checkReader(BinTableReader(self.hdu))

    def testFile(self):
        """Test reading a table from a file (reads the heap directly)"""
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            astropy.io.fits.HDUList([astropy.io.fits.PrimaryHDU(), self.hdu]).writeto(filename)
            with astropy.io.fits.open(filename) as fits:
                reader = BinTableReader(fits["TABLE"])
                self.assertIsNotNone(reader._heap)  # Using the fast path
                self.checkReader(reader)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    setup_module(sys.modules["__main__"])
    unittest.main(failfast=True)
