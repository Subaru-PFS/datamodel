"""Tests of pickling of datamodel classes

Classes that have their own test files with suitable fixtures are tested in
those files (e.g., ``PfsConfig`` in ``test_PfsConfig.py``); this covers the
remainder.
"""

import sys
import unittest

import astropy.io.fits
import astropy.table
import numpy as np

import lsst.utils.tests

from pfs.datamodel import (
    CalibIdentity,
    FiberStatus,
    Identity,
    MaskHelper,
    Observations,
    Target,
    TargetType,
)
from pfs.datamodel.drp import (
    LineMeasurements,
    LsfLineMeasurements,
    PfsArm,
    PfsArmNotes,
    PfsCalibrated,
    PfsMerged,
    PfsMergedNotes,
    PfsObject,
    PfsObjectNotes,
    PfsReference,
    PfsSingle,
    PfsSingleNotes,
)
from pfs.datamodel.pfsConfig import CobraCommand, InstrumentStatusFlag, TargetValidation
from pfs.datamodel.pfsCoZCandidates import PfsCoZCandidates
from pfs.datamodel.pfsDetectorMap import (
    Box,
    DifferentialDetectorMap,
    DistortedDetectorMap,
    DoubleDetectorMap,
    DoubleDistortion,
    GlobalDetectorModelScaling,
    LayeredDetectorMap,
    MultipleDistortionsDetectorMap,
    OpticalModelDetectorMap,
    PolynomialDetectorMap,
    PolynomialDistortion,
    Spline,
    SplinedDetectorMap,
)
from pfs.datamodel.pfsFiberKernel import PfsFiberKernel
from pfs.datamodel.pfsFiberProfiles import PfsFiberProfiles
from pfs.datamodel.pfsFiberTrace import PfsFiberTrace
from pfs.datamodel.pfsFocalPlaneFunction import (
    PfsBlockedOversampledSpline,
    PfsConstantFocalPlaneFunction,
    PfsConstantPerFiber,
    PfsFiberPolynomials,
    PfsFluxCalib,
    PfsFocalPlanePolynomial,
    PfsOversampledSpline,
    PfsPolynomialPerFiber,
)
from pfs.datamodel.pfsSimpleSpectrum import PfsSimpleSpectrum
from pfs.datamodel.pfsTable import Column, EmptyTable
from pfs.datamodel.pfsZCandidates import PfsZCandidates, ZLError, ZLWarning
from pfs.datamodel.tests import assertPickleRoundTrip
from pfs.datamodel.wavelengthArray import WavelengthArray


class PickleTestCase(lsst.utils.tests.TestCase):
    """Test that datamodel classes can be pickled"""

    def setUp(self):
        self.rng = np.random.default_rng(12345)
        self.numFibers = 5
        self.length = 100
        self.fiberId = np.arange(1, self.numFibers + 1, dtype=int) * 3
        self.identity = Identity(visit=12345, arm="r", spectrograph=1, pfsDesignId=0x1234567890ABCDEF)
        self.calibIdentity = CalibIdentity(obsDate="2026-12-07", spectrograph=1, arm="r", visit0=12345)
        self.box = Box(0, 0, 4095, 4175)
        self.metadata = {"KEY": "VALUE", "NUMBER": 12345}

    def checkPickle(self, obj):
        """Check that pickling works

        Parameters
        ----------
        obj : `object`
            Object to pickle.

        Returns
        -------
        copy : `object`
            Unpickled copy of the object.
        """
        return assertPickleRoundTrip(self, obj)

    def testIdentity(self):
        """Test pickling of identity classes and enums"""
        self.checkPickle(self.identity)
        self.checkPickle(Identity(visit=12345))
        self.checkPickle(self.calibIdentity)
        for value in (
            TargetType.SCIENCE,
            FiberStatus.BROKENFIBER,
            InstrumentStatusFlag(1),
            TargetValidation(0),
            CobraCommand(0),
            ZLError.NO_ERROR,
            ZLWarning.PDF_PEAK_NOT_FOUND | ZLWarning.LBFGSPP_ERROR,
        ):
            with self.subTest(value=repr(value)):
                self.assertIs(self.checkPickle(value), value)
        self.checkPickle(MaskHelper(BAD=0, SAT=1))
        self.checkPickle(Column("name", np.float32, "Documentation", np.nan))

    def makeSplinedDetectorMap(self) -> SplinedDetectorMap:
        """Make a SplinedDetectorMap with random values"""
        knots = np.linspace(0, 4175, 10)
        return SplinedDetectorMap(
            self.calibIdentity,
            self.box,
            self.fiberId,
            [Spline(knots, self.rng.uniform(0, 4095, size=knots.size)) for _ in self.fiberId],
            [Spline(knots, np.sort(self.rng.uniform(600, 900, size=knots.size))) for _ in self.fiberId],
            self.rng.normal(size=self.numFibers),
            self.rng.normal(size=self.numFibers),
            self.metadata,
        )

    def testDetectorMaps(self):
        """Test pickling of the various detectorMap classes"""
        rr = self.rng.uniform
        base = self.makeSplinedDetectorMap()
        order = 2
        numCoeff = (order + 1) * (order + 2) // 2
        scaling = GlobalDetectorModelScaling(
            fiberPitch=6.0,
            dispersion=0.05,
            wavelengthCenter=750.0,
            minFiberId=1,
            maxFiberId=651,
            height=4176,
            buffer=0.05,
        )
        distortions = [
            PolynomialDistortion(order, self.box, rr(size=numCoeff), rr(size=numCoeff)),
            DoubleDistortion(
                order, self.box, rr(size=numCoeff), rr(size=numCoeff), rr(size=numCoeff), rr(size=numCoeff)
            ),
        ]
        detectorMaps = [
            base,
            DifferentialDetectorMap(
                self.calibIdentity,
                self.box,
                base,
                order,
                scaling,
                0.0,
                rr(size=numCoeff),
                rr(size=numCoeff),
                rr(size=6),
                self.metadata,
            ),
            DistortedDetectorMap(
                self.calibIdentity,
                self.box,
                base,
                order,
                rr(size=numCoeff),
                rr(size=numCoeff),
                rr(size=6),
                self.metadata,
            ),
            DoubleDetectorMap(
                self.calibIdentity,
                self.box,
                base,
                order,
                rr(size=numCoeff),
                rr(size=numCoeff),
                rr(size=numCoeff),
                rr(size=numCoeff),
                self.metadata,
            ),
            PolynomialDetectorMap(
                self.calibIdentity, self.box, base, order, rr(size=numCoeff), rr(size=numCoeff), self.metadata
            ),
            MultipleDistortionsDetectorMap(self.calibIdentity, self.box, base, distortions, self.metadata),
            LayeredDetectorMap(
                self.calibIdentity,
                self.box,
                rr(size=self.numFibers),
                rr(size=self.numFibers),
                base,
                distortions,
                True,
                rr(size=6),
                self.metadata,
            ),
            OpticalModelDetectorMap(
                self.calibIdentity,
                self.fiberId,
                6.0,
                1.0,
                0.05,
                600.0,
                rr(size=self.numFibers),
                rr(size=self.numFibers),
                distortions[:1],
                rr(size=(3, 4)),
                rr(size=(3, 4)),
                rr(size=(3, 4)),
                rr(size=(3, 4)),
                distortions[1:],
                self.box,
                True,
                rr(size=6),
                distortions,
                self.metadata,
            ),
        ]
        for detMap in detectorMaps:
            with self.subTest(detectorMap=type(detMap).__name__):
                copy = self.checkPickle(detMap)
                self.assertEqual(len(copy), self.numFibers)
        # Spline evaluation still works after unpickling
        spline = base.xSplines[0]
        copy = self.checkPickle(spline)
        np.testing.assert_array_equal(copy(np.arange(100.0)), spline(np.arange(100.0)))

    def testFocalPlaneFunctions(self):
        """Test pickling of the various PfsFocalPlaneFunction classes"""
        rr = self.rng.uniform
        wavelength = np.linspace(600, 900, self.length)
        constant = PfsConstantFocalPlaneFunction(
            wavelength, rr(size=self.length), rr(size=self.length) > 0.9, rr(size=self.length)
        )
        knots = np.linspace(600, 900, 20)
        spline = PfsOversampledSpline(knots, rr(size=knots.size), 3, wavelength, rr(size=self.length), 0.0)
        functions = [
            constant,
            spline,
            PfsBlockedOversampledSpline({float(ff): spline for ff in self.fiberId}),
            PfsPolynomialPerFiber(
                {int(ff): rr(size=3) for ff in self.fiberId},
                {int(ff): float(rr()) for ff in self.fiberId},
                600.0,
                900.0,
            ),
            PfsFluxCalib(rr(size=10), rr(size=3), rr(size=3), constant),
            PfsFocalPlanePolynomial(rr(size=6), 200.0, 0.01),
            PfsConstantPerFiber(self.fiberId, rr(size=self.numFibers), rr(size=self.numFibers)),
            PfsFiberPolynomials(
                self.fiberId,
                [rr(size=3) for _ in self.fiberId],
                rr(size=self.numFibers),
                rr(size=self.numFibers),
                200.0,
                rr(size=self.numFibers),
            ),
        ]
        for func in functions:
            with self.subTest(function=type(func).__name__):
                self.checkPickle(func)

    def testFiberProfiles(self):
        """Test pickling of PfsFiberProfiles"""
        radius = 5
        oversample = 3
        numRows = 4
        profileSize = int(2 * (radius + 1) * oversample) + 1
        profiles = PfsFiberProfiles(
            self.calibIdentity,
            self.fiberId,
            np.full(self.numFibers, radius, dtype=int),
            np.full(self.numFibers, oversample, dtype=int),
            [np.linspace(0, 4000, numRows) for _ in self.fiberId],
            [
                np.ma.masked_array(
                    self.rng.uniform(size=(numRows, profileSize)),
                    mask=self.rng.uniform(size=(numRows, profileSize)) > 0.9,
                )
                for _ in self.fiberId
            ],
            [self.rng.uniform(size=4176) for _ in self.fiberId],
            self.metadata,
        )
        copy = self.checkPickle(profiles)
        self.assertEqual(copy, profiles)
        for got, expect in zip(copy.profiles, profiles.profiles):
            np.testing.assert_array_equal(np.ma.getmaskarray(got), np.ma.getmaskarray(expect))

    def testFiberTrace(self):
        """Test pickling of PfsFiberTrace"""
        traces = PfsFiberTrace(
            self.calibIdentity.obsDate,
            self.calibIdentity.spectrograph,
            self.calibIdentity.arm,
            self.calibIdentity.visit0,
            self.metadata,
        )
        traces.fiberId = list(self.fiberId)
        traces.traces = [self.rng.uniform(size=(20, 7)) for _ in self.fiberId]
        self.checkPickle(traces)

    def testFiberKernel(self):
        """Test pickling of PfsFiberKernel"""
        halfWidth = 2
        xNumBlocks = 3
        yNumBlocks = 4
        kernel = PfsFiberKernel(
            4096,
            4176,
            halfWidth,
            xNumBlocks,
            yNumBlocks,
            self.rng.uniform(size=2 * halfWidth * xNumBlocks * yNumBlocks),
            self.metadata,
        )
        copy = self.checkPickle(kernel)
        self.assertEqual(copy, kernel)

    def makeFiberArraySet(self, cls, notesCls):
        """Make a PfsFiberArraySet subclass with random values"""
        shape = (self.numFibers, self.length)
        flags = MaskHelper(BAD=0, SAT=1)
        return cls(
            self.identity,
            self.fiberId,
            np.tile(np.linspace(600, 900, self.length), (self.numFibers, 1)),
            self.rng.normal(size=shape),
            self.rng.choice([0, 1, 2], size=shape).astype(np.int32),
            self.rng.normal(size=shape),
            self.rng.uniform(size=shape),
            self.rng.uniform(size=(self.numFibers, 3, self.length)),
            flags,
            self.metadata,
            notesCls.empty(self.numFibers),
        )

    def testFiberArraySets(self):
        """Test pickling of PfsArm and PfsMerged"""
        for cls, notesCls in ((PfsArm, PfsArmNotes), (PfsMerged, PfsMergedNotes)):
            with self.subTest(cls=cls.__name__):
                spectra = self.makeFiberArraySet(cls, notesCls)
                copy = self.checkPickle(spectra)
                self.assertEqual(len(copy), self.numFibers)
                self.checkPickle(spectra.notes)

    def makeTarget(self, objId: int = 1) -> Target:
        """Make a Target"""
        return Target(1, 2, "3,4", objId, 123.45, -12.34, TargetType.SCIENCE, {"g": 1.0, "r": 2.0})

    def makeObservations(self, num: int = 2) -> Observations:
        """Make an Observations with random values"""
        return Observations(
            np.arange(num, dtype=int) + 12345,
            ["r"] * num,
            np.ones(num, dtype=int),
            np.full(num, 0x1234, dtype=int),
            np.full(num, 3, dtype=int),
            self.rng.uniform(size=(num, 2)),
            self.rng.uniform(size=(num, 2)),
        )

    def makeFiberArray(self, cls, notesCls, objId: int = 1):
        """Make a PfsFiberArray subclass with random values"""
        flags = MaskHelper(BAD=0, SAT=1)
        return cls(
            self.makeTarget(objId),
            self.makeObservations(),
            WavelengthArray(600, 900, self.length),
            self.rng.normal(size=self.length),
            self.rng.choice([0, 1, 2], size=self.length).astype(np.int32),
            self.rng.normal(size=self.length),
            self.rng.uniform(size=(3, self.length)),
            self.rng.uniform(size=(2, 2)),
            flags,
            self.metadata,
            notes=notesCls(),
        )

    def testFiberArrays(self):
        """Test pickling of single spectra"""
        simple = PfsSimpleSpectrum(
            self.makeTarget(),
            WavelengthArray(600, 900, self.length),
            self.rng.normal(size=self.length),
            np.zeros(self.length, dtype=np.int32),
            MaskHelper(BAD=0),
            self.metadata,
        )
        reference = PfsReference(
            self.makeTarget(),
            np.linspace(600, 900, self.length),
            self.rng.normal(size=self.length),
            np.zeros(self.length, dtype=np.int32),
            MaskHelper(BAD=0),
            self.metadata,
        )
        for spectrum in (
            simple,
            reference,
            self.makeFiberArray(PfsSingle, PfsSingleNotes),
            self.makeFiberArray(PfsObject, PfsObjectNotes),
        ):
            with self.subTest(cls=type(spectrum).__name__):
                copy = self.checkPickle(spectrum)
                self.assertEqual(copy.target, spectrum.target)

    def testPfsCalibrated(self):
        """Test pickling of PfsCalibrated"""
        spectra = PfsCalibrated(
            [self.makeFiberArray(PfsSingle, PfsSingleNotes, objId) for objId in range(1, 4)],
            self.metadata,
        )
        copy = self.checkPickle(spectra)
        self.assertEqual(copy[2].target.objId, 2)  # Lookup works

    def testTables(self):
        """Test pickling of PfsTable subclasses"""
        for cls in (LineMeasurements, LsfLineMeasurements, PfsArmNotes):
            with self.subTest(cls=cls.__name__):
                table = cls.empty(3)
                copy = self.checkPickle(table)
                self.assertEqual(len(copy), 3)
        self.checkPickle(EmptyTable(5))

    def makeZCandidates(self, objId: int) -> PfsZCandidates:
        """Make a PfsZCandidates

        This mimics the construction in ``PfsCoZCandidates.readFits``.
        """
        targetId = objId
        errors = {"initError": 0, "initErrorMessage": "", "classificationError": 0}
        warnings = {"initWarning": 0, "classificationWarning": 0}
        for name in ("galaxy", "QSO", "star"):
            errors[f"{name}ZError"] = 0
            errors[f"{name}ZErrorMessage"] = ""
            errors[f"{name}LError"] = 0
            errors[f"{name}LErrorMessage"] = ""
            warnings[f"{name}ZWarning"] = 0
            warnings[f"{name}LWarning"] = 0
        classification = {"class": "GALAXY", "probaGalaxy": 0.9, "probaStar": 0.05, "probaQSO": 0.05}
        candidates = {}
        models = {}
        pdfs = {}
        lines = {}
        for name in ("GALAXY", "QSO", "STAR"):
            table = astropy.table.Table(
                dict(
                    targetId=np.full(2, targetId, dtype=np.int16),
                    redshift=self.rng.uniform(size=2),
                    modelId=np.arange(2),
                )
            )
            candidates[name] = table[table["targetId"] == targetId]
            models[name] = astropy.io.fits.BinTableHDU.from_columns(
                [astropy.io.fits.Column("model", "10E", array=self.rng.uniform(size=(2, 10)))]
            ).data
            pdfs[name] = self.rng.uniform(size=20)
            if name != "STAR":
                lines[name] = astropy.table.Table(
                    dict(targetId=np.full(3, targetId, dtype=np.int16), flux=self.rng.uniform(size=3))
                )
        return PfsZCandidates(
            self.makeTarget(objId), errors, warnings, classification, candidates, models, pdfs, lines
        )

    def testZCandidates(self):
        """Test pickling of PfsZCandidates and PfsCoZCandidates"""
        zCandidates = self.makeZCandidates(1)
        copy = self.checkPickle(zCandidates)
        self.assertEqual(copy.classification.name, "GALAXY")
        coZCandidates = PfsCoZCandidates(
            [self.makeZCandidates(objId) for objId in range(1, 4)],
            {name: np.linspace(0, 6, 100) for name in ("GALAXY", "QSO", "STAR")},
        )
        copy = self.checkPickle(coZCandidates)
        self.assertEqual(copy[2].target.objId, 2)  # Lookup works


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    setup_module(sys.modules["__main__"])
    unittest.main(failfast=True)
