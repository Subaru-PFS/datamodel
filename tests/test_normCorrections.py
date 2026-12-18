import os
import sys
import unittest

import numpy as np

import lsst.utils.tests

from pfs.datamodel import Identity, MaskHelper, PfsArm, PfsMerged
from pfs.datamodel.normCorrections import NormCorrections, LATEST_NORM_CORRECTION_VERSION


class NormCorrectionsTestCase(lsst.utils.tests.TestCase):
    """Test NormCorrections"""
    def setUp(self):
        self.rng = np.random.RandomState(12345)
        self.numFibers = 50
        self.length = 100
        self.fiberId = np.arange(1, 1 + self.numFibers, dtype=int)
        self.norm = self.rng.uniform(1, 2, size=(self.numFibers, self.length))

    def makeSpectra(self, cls=PfsArm, identity=None):
        """Make spectra with the norm ``self.norm`` and no corrections"""
        if identity is None:
            identity = Identity(visit=12345, arm="r", spectrograph=1)
        flux = self.rng.uniform(size=(self.numFibers, self.length))
        return cls(
            identity,
            self.fiberId,
            np.tile(np.linspace(600, 900, self.length), (self.numFibers, 1)),  # wavelength
            flux,
            np.zeros_like(flux, dtype=np.int32),  # mask
            np.zeros_like(flux),  # sky
            self.norm.copy(),
            np.zeros((self.numFibers, 3, self.length)),  # covar
            MaskHelper(BAD=0, SAT=1, NO_DATA=2),
            {},  # metadata
        )

    def makeFactor(self, fraction=1.0, scale=0.01):
        """Make a correction factor, NaN (not applied) for a fraction of the fibers"""
        factor = 1.0 + self.rng.normal(0, scale, size=self.numFibers)
        factor[self.rng.uniform(size=self.numFibers) > fraction] = np.nan
        return factor

    def testVersion0(self):
        """Files without a version:  pfiCorrection and a separate blackSpotCorrection"""
        pfsArm = self.makeSpectra()
        corrections = pfsArm.normCorrections
        self.assertEqual(corrections.version, 0)
        self.assertEqual(corrections.names, ["pfi", "blackSpot"])
        self.assertFloatsEqual(corrections.total(), 1.0)

        # As PfiCorrectionTask and BlackSpotCorrectionTask do it
        pfi = self.makeFactor(0.8)
        blackSpot = self.makeFactor(0.3, 0.2)
        applied = np.isfinite(pfi)
        pfsArm.norm[applied] *= pfi[applied, None]
        pfsArm.notes.pfiCorrection[:] = pfi - 1
        applied = np.isfinite(blackSpot)
        pfsArm.norm[applied] *= blackSpot[applied, None]
        pfsArm.notes.blackSpotCorrection[:] = blackSpot

        rtol = 1.0e-6  # the notes are float32
        expect = np.nan_to_num(pfi, nan=1.0)*np.nan_to_num(blackSpot, nan=1.0)
        self.assertFloatsAlmostEqual(corrections.total(), expect, rtol=rtol)
        self.assertFloatsAlmostEqual(pfsArm.norm, self.norm*expect[:, None], rtol=rtol)
        corrections.validate()  # nothing to check in version 0

        removed = corrections.remove(["pfi"])
        np.testing.assert_array_equal(removed, np.isfinite(pfi))
        self.assertTrue(np.all(np.isnan(pfsArm.notes.pfiCorrection)))
        self.assertFloatsAlmostEqual(corrections.total(), np.nan_to_num(blackSpot, nan=1.0), rtol=rtol)

        corrections.remove()
        self.assertFloatsAlmostEqual(pfsArm.norm, self.norm, rtol=rtol)
        self.assertFalse(np.any(corrections.remove()))  # removing again is harmless
        self.assertFloatsAlmostEqual(pfsArm.norm, self.norm, rtol=rtol)

    def testVersion1(self):
        """Apply and remove the version 1 terms"""
        pfsArm = self.makeSpectra()
        corrections = pfsArm.normCorrections
        corrections.version = 1
        self.assertEqual(LATEST_NORM_CORRECTION_VERSION, 1)
        self.assertEqual(corrections.names, ["thetaPhi", "fine", "blackSpot"])

        factors = dict(thetaPhi=self.makeFactor(0.9), fine=self.makeFactor(0.9, 0.003),
                       blackSpot=self.makeFactor(0.2, 0.2))
        for name, factor in factors.items():
            corrections.apply(name, factor, source=f"calib-{name}")
        with self.assertRaises(RuntimeError):
            corrections.apply("thetaPhi", factors["thetaPhi"])  # already applied

        rtol = 1.0e-6
        expect = {name: np.nan_to_num(ff, nan=1.0) for name, ff in factors.items()}
        product = expect["thetaPhi"]*expect["fine"]*expect["blackSpot"]
        self.assertFloatsAlmostEqual(pfsArm.norm, self.norm*product[:, None], rtol=rtol)
        self.assertFloatsAlmostEqual(1 + np.nan_to_num(pfsArm.notes.pfiCorrection), product, rtol=rtol)
        corrections.validate()
        self.assertEqual(corrections.getTerm("fine").source, "calib-fine")
        self.assertIn("thetaPhi", corrections.describe())

        # An inconsistent total
        pfsArm.notes.pfiCorrection[3] += 0.01
        with self.assertRaises(ValueError):
            corrections.validate()
        pfsArm.notes.pfiCorrection[3] -= 0.01

        # Remove a subset
        corrections.remove(["thetaPhi", "fine"])
        corrections.validate()
        self.assertFloatsAlmostEqual(pfsArm.norm, self.norm*expect["blackSpot"][:, None], rtol=rtol)
        self.assertTrue(np.all(np.isnan(pfsArm.notes.corrThetaPhi)))
        self.assertFloatsAlmostEqual(corrections.total(), expect["blackSpot"], rtol=rtol)

        corrections.remove()
        corrections.validate()
        self.assertFloatsAlmostEqual(pfsArm.norm, self.norm, rtol=rtol)
        self.assertTrue(np.all(np.isnan(pfsArm.notes.pfiCorrection)))

    def testChangeVersion(self):
        """Can't change version while a term that the new version lacks is applied"""
        pfsArm = self.makeSpectra()
        pfsArm.notes.pfiCorrection[:] = 0.01
        with self.assertRaises(RuntimeError):
            pfsArm.normCorrections.version = 1
        pfsArm.normCorrections.remove(["pfi"])
        pfsArm.notes.blackSpotCorrection[:] = 0.9  # common to both versions
        pfsArm.normCorrections.version = 1
        self.assertFloatsAlmostEqual(pfsArm.notes.pfiCorrection, -0.1, rtol=1.0e-6)  # the total
        with self.assertRaises(ValueError):
            pfsArm.normCorrections.version = 12345

    def testIO(self):
        """The version, terms and sources survive writing and reading"""
        pfsArm = self.makeSpectra()
        pfsArm.normCorrections.version = 1
        factor = self.makeFactor()
        pfsArm.normCorrections.apply("thetaPhi", factor, source="12345678-1234-1234-1234-123456789abc")
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            pfsArm.writeFits(filename)
            copy = PfsArm.readFits(filename)
        corrections = copy.normCorrections
        self.assertEqual(corrections.version, 1)
        self.assertEqual(corrections.getTerm("thetaPhi").source, "12345678-1234-1234-1234-123456789abc")
        self.assertFloatsAlmostEqual(corrections.getTerm("thetaPhi").factor, np.nan_to_num(factor, nan=1.0),
                                     rtol=1.0e-6)
        corrections.validate()

    def makeMerged(self):
        """Make a PfsMerged with b and r arms, overlapping in the middle of the spectrum

        Returns the merged spectra and the weight of r in each pixel.
        """
        merged = self.makeSpectra(PfsMerged, Identity(visit=12345))
        weightRed = np.clip((np.arange(self.length) - 0.4*self.length)/(0.2*self.length), 0, 1)
        weightRed = np.tile(weightRed, (self.numFibers, 1))
        merged.armCoord = weightRed.copy()  # b is slot 0, r is slot 1
        merged.armCoord[:, -3:] = np.nan  # no data
        return merged, weightRed

    def setArmCorrections(self, merged):
        """Record (without applying them) version-1 corrections for the b and r arms of a PfsMerged

        Returns the product of each arm's factors.
        """
        product = {}
        for arm in "br":
            merged.metadata[f"PFS.NORMCORR.VERSION.{arm.upper()}"] = 1
            product[arm] = np.ones(self.numFibers)
            for column in ("corrThetaPhi", "corrFine", "blackSpotCorrection"):
                factor = self.makeFactor(0.9)
                getattr(merged.notes, f"{column}_{arm}")[:] = factor
                product[arm] *= np.nan_to_num(factor, nan=1.0)
            getattr(merged.notes, f"pfiCorrection_{arm}")[:] = product[arm] - 1
        return product

    def testMerged(self):
        """A PfsMerged removes each arm's terms, weighted as the arms were combined"""
        merged, weightRed = self.makeMerged()
        product = self.setArmCorrections(merged)
        corrections = merged.normCorrections
        self.assertEqual(corrections.version, 1)
        corrections.validate()
        self.assertIn("arm r", corrections.describe())

        expect = (1 - weightRed)*product["b"][:, None] + weightRed*product["r"][:, None]
        expect[:, -3:] = 1.0
        rtol = 1.0e-6
        self.assertFloatsAlmostEqual(corrections.total(), expect, rtol=rtol)

        removed = corrections.remove()
        self.assertTrue(np.all(removed))
        self.assertFloatsAlmostEqual(merged.norm, self.norm/expect, rtol=rtol)
        self.assertTrue(np.all(np.isnan(merged.notes.corrThetaPhi_r)))
        self.assertTrue(np.all(np.isnan(merged.notes.pfiCorrection_b)))
        self.assertFalse(np.any(corrections.remove()))  # removing again is harmless

        # One arm can be read, but not changed
        with self.assertRaises(RuntimeError):
            merged.getNormCorrections("r").remove()
        with self.assertRaises(ValueError):
            merged.getNormCorrections("x")

    def testMergedSubset(self):
        """Remove some of the terms from a PfsMerged"""
        merged, weightRed = self.makeMerged()
        self.setArmCorrections(merged)
        corrections = merged.normCorrections
        theta = {arm: np.nan_to_num(getattr(merged.notes, f"corrThetaPhi_{arm}"), nan=1.0) for arm in "br"}
        corrections.remove(["thetaPhi"])
        expect = (1 - weightRed)*theta["b"][:, None] + weightRed*theta["r"][:, None]
        expect[:, -3:] = 1.0
        self.assertFloatsAlmostEqual(merged.norm, self.norm/expect, rtol=1.0e-6)
        corrections.validate()

    def testMergedIO(self):
        """armCoord and the per-arm corrections survive writing and reading"""
        merged, weightRed = self.makeMerged()
        product = self.setArmCorrections(merged)
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            merged.writeFits(filename)
            copy = PfsMerged.readFits(filename)
        self.assertFloatsAlmostEqual(copy.armCoord[:, :-3], merged.armCoord[:, :-3], atol=0.5e-4)
        self.assertTrue(np.all(np.isnan(copy.armCoord[:, -3:])))
        self.assertFloatsAlmostEqual(copy.getNormCorrections("r").total(), product["r"], rtol=1.0e-6)
        self.assertEqual(copy.normCorrections.version, 1)

        # Sub-selection keeps armCoord
        select = np.zeros(self.numFibers, dtype=bool)
        select[::3] = True
        sub = merged[select]
        self.assertFloatsEqual(sub.armCoord[:, :-3], merged.armCoord[select, :-3])

    def testMergedNoArmCoord(self):
        """Without armCoord we can't remove the corrections"""
        merged = self.makeSpectra(PfsMerged, Identity(visit=12345))
        with self.assertRaises(RuntimeError):
            merged.normCorrections.remove()

    def testView(self):
        """NormCorrections is a view, not a copy"""
        pfsArm = self.makeSpectra()
        corrections = NormCorrections(pfsArm)
        pfsArm.notes.blackSpotCorrection[0] = 0.5
        self.assertEqual(corrections.getTerm("blackSpot").factor[0], 0.5)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    setup_module(sys.modules["__main__"])
    unittest.main(failfast=True, argv=[os.path.basename(__file__)])
