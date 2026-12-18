"""Corrections applied to the normalisation of a PfsArm or PfsMerged

The ``norm`` of a ``PfsArm`` is the fiberNorms multiplied by a set of
per-fiber correction factors ("terms").  Each term is recorded in a column of
the NOTES table, and the calibration it came from in a header keyword.  Which
terms there are, and how they are recorded, is set by a model version, in the
header keyword ``PFS.NORMCORR.VERSION`` (no keyword means version 0).
``NORM_CORRECTION_TERMS`` is the single list of the terms in each version.

A ``PfsMerged`` records the terms of each arm separately (NOTES columns with
the arm appended, e.g. ``corrThetaPhi_r``;  header keywords such as
``PFS.NORMCORR.THETAPHI.R``), as the terms depend on the arm, and the weight
of each arm in each pixel (``armCoord``).

`NormCorrections` is a view of a ``PfsArm`` (or, read-only, of one arm of a
``PfsMerged``) that reads, applies and removes these terms;
`MergedNormCorrections` removes them from a ``PfsMerged``.
"""
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

__all__ = (
    "NormTermSpec",
    "NORM_CORRECTION_TERMS",
    "NORM_CORRECTION_TOTAL",
    "LATEST_NORM_CORRECTION_VERSION",
    "ARMS",
    "NormTerm",
    "NormCorrections",
    "MergedNormCorrections",
    "ARM_SLOTS",
    "readArmCoord",
    "writeArmCoord",
)

HEADER_PREFIX = "PFS.NORMCORR"
"""Prefix of the header keywords"""

ARMS = ("b", "r", "n", "m")
"""Arms that a PfsMerged may contain"""


@dataclass(frozen=True)
class NormTermSpec:
    """Specification of a term in the corrections to the norm

    Parameters
    ----------
    name : `str`
        Name of the term;  the header keyword recording its source is
        ``PFS.NORMCORR.<NAME>``.
    column : `str`
        Name of the NOTES column recording the term.
    isDeviation : `bool`
        Does the column record the factor minus unity (rather than the
        factor)?
    doc : `str`
        Description of the term.
    """
    name: str
    column: str
    isDeviation: bool
    doc: str


NORM_CORRECTION_TERMS: Dict[int, Tuple[NormTermSpec, ...]] = {
    0: (
        NormTermSpec("pfi", "pfiCorrection", True,
                     "PfiCorrectionTask's total correction (including any skyNorms_calib)"),
        NormTermSpec("blackSpot", "blackSpotCorrection", False,
                     "Black spot penumbra (BlackSpotCorrectionTask)"),
    ),
    1: (
        NormTermSpec("thetaPhi", "corrThetaPhi", False,
                     "Cobra position: (1 + alpha s(theta, phi))/(1 + delta) away from home, "
                     "1 at cobraHome"),
        NormTermSpec("fine", "corrFine", False,
                     "Per-fiber fine structure in (theta, phi): 1 + f(theta, phi)"),
        NormTermSpec("blackSpot", "blackSpotCorrection", False,
                     "Black spot penumbra (BlackSpotCorrectionTask)"),
    ),
}
"""The terms in each version of the model"""

NORM_CORRECTION_TOTAL: Dict[int, Optional[str]] = {0: None, 1: "pfiCorrection"}
"""NOTES column recording the product of all the terms, minus unity, for each version

In version 0 there is no such column:  ``pfiCorrection`` is itself a term,
and the black spot correction is applied separately.
"""

LATEST_NORM_CORRECTION_VERSION = max(NORM_CORRECTION_TERMS)

NORM_CORRECTION_COLUMNS = tuple(sorted(
    set(spec.column for specs in NORM_CORRECTION_TERMS.values() for spec in specs)
    | set(col for col in NORM_CORRECTION_TOTAL.values() if col is not None)
))
"""All the NOTES columns used by any version"""


@dataclass
class NormTerm:
    """A term in the corrections to the norm

    Parameters
    ----------
    name : `str`
        Name of the term.
    factor : `numpy.ndarray` of `float`, shape ``(numFibers,)``
        Factor by which each fiber's norm was multiplied (unity if the term
        wasn't applied).
    applied : `numpy.ndarray` of `bool`, shape ``(numFibers,)``
        Was the term applied to each fiber?
    source : `str` or `None`
        The calibration that the term came from.
    doc : `str`
        Description of the term.
    """
    name: str
    factor: np.ndarray
    applied: np.ndarray
    source: Optional[str]
    doc: str


class NormCorrections:
    """The corrections applied to the norm of a PfsArm, or one arm of a PfsMerged

    This is a view:  methods that change the corrections change the spectra's
    ``norm``, NOTES and metadata.

    Parameters
    ----------
    spectra : `pfs.datamodel.PfsArm` or `pfs.datamodel.PfsMerged`
        Spectra whose corrections to view.
    arm : `str`, optional
        Arm of a ``PfsMerged`` to view;  ``None`` for a ``PfsArm``.
    """
    def __init__(self, spectra, arm: Optional[str] = None):
        if arm is not None and arm not in ARMS:
            raise ValueError(f"Unrecognised arm: {arm}")
        self.spectra = spectra
        self.arm = arm
        self._columnSuffix = "" if arm is None else "_" + arm
        self._keySuffix = "" if arm is None else "." + arm.upper()

    def _key(self, name: str) -> str:
        """Header keyword for a term's source, or (``name="version"``) the version"""
        return f"{HEADER_PREFIX}.{name.upper()}{self._keySuffix}"

    def _column(self, column: str) -> np.ndarray:
        """NOTES column for this arm (a view)"""
        return getattr(self.spectra.notes, column + self._columnSuffix)

    @property
    def version(self) -> int:
        """Version of the model;  0 if not recorded"""
        version = int(self.spectra.metadata.get(self._key("version"), 0))
        if version not in NORM_CORRECTION_TERMS:
            raise RuntimeError(f"Unrecognised norm correction version: {version}")
        return version

    @version.setter
    def version(self, version: int):
        """Set the version of the model

        Only allowed if no term that the new version lacks has been applied.
        """
        if version not in NORM_CORRECTION_TERMS:
            raise ValueError(f"Unrecognised norm correction version: {version}")
        newColumns = set(spec.column for spec in NORM_CORRECTION_TERMS[version])
        for spec in self.specs:
            if spec.column not in newColumns and np.any(np.isfinite(self._column(spec.column))):
                raise RuntimeError(f"Can't change version {self.version} to {version}: term {spec.name} "
                                   "has been applied (remove it first)")
        self.spectra.metadata[self._key("version")] = version
        self._updateTotal()

    @property
    def specs(self) -> Tuple[NormTermSpec, ...]:
        """Specifications of the terms in this version"""
        return NORM_CORRECTION_TERMS[self.version]

    @property
    def names(self) -> List[str]:
        """Names of the terms in this version"""
        return [spec.name for spec in self.specs]

    def getSpec(self, name: str) -> NormTermSpec:
        """Return the specification of a term"""
        for spec in self.specs:
            if spec.name == name:
                return spec
        raise KeyError(f"No term {name} in norm correction version {self.version}: {self.names}")

    def _factor(self, spec: NormTermSpec) -> Tuple[np.ndarray, np.ndarray]:
        """Return a term's factor (unity where not applied), and where it was applied"""
        values = self._column(spec.column).astype(float)
        factor = 1.0 + values if spec.isDeviation else values
        with np.errstate(invalid="ignore"):
            applied = np.isfinite(factor) & (factor != 0)  # a factor of zero can't be undone
        return np.where(applied, factor, 1.0), applied

    def getTerm(self, name: str) -> NormTerm:
        """Return a term"""
        spec = self.getSpec(name)
        factor, applied = self._factor(spec)
        return NormTerm(name, factor, applied, self.spectra.metadata.get(self._key(name)), spec.doc)

    @property
    def terms(self) -> List[NormTerm]:
        """The terms in this version"""
        return [self.getTerm(name) for name in self.names]

    def total(self, names: Optional[Iterable[str]] = None) -> np.ndarray:
        """Return the product of terms

        Parameters
        ----------
        names : iterable of `str`, optional
            Names of the terms to multiply;  all if ``None``.

        Returns
        -------
        total : `numpy.ndarray` of `float`, shape ``(numFibers,)``
            Product of the terms' factors.
        """
        total = np.ones(len(self.spectra), dtype=float)
        for name in (self.names if names is None else names):
            total *= self._factor(self.getSpec(name))[0]
        return total

    def _updateTotal(self):
        """Update the NOTES column recording the product of the terms (if any)"""
        column = NORM_CORRECTION_TOTAL[self.version]
        if column is None:
            return
        anyApplied = np.zeros(len(self.spectra), dtype=bool)
        for spec in self.specs:
            anyApplied |= self._factor(spec)[1]
        self._column(column)[:] = np.where(anyApplied, self.total() - 1.0, np.nan)

    def validate(self, rtol: float = 1.0e-5):
        """Check that the recorded total equals the product of the terms

        Raises
        ------
        ValueError
            If they differ.
        """
        column = NORM_CORRECTION_TOTAL[self.version]
        if column is None:
            return
        recorded = self._column(column).astype(float)
        select = np.isfinite(recorded)
        expected = self.total() - 1.0
        bad = np.where(select, ~np.isclose(1.0 + recorded, 1.0 + expected, rtol=rtol, atol=0),
                       expected != 0.0)  # NaN means that nothing was applied
        if np.any(bad):
            raise ValueError(f"Recorded {column} doesn't match the product of the terms for "
                             f"{bad.sum()} fibers")

    def _checkWritable(self):
        """Check that we can change the norm (not one arm of a PfsMerged)"""
        if self.arm is not None:
            raise RuntimeError("Can't change one arm of a PfsMerged;  use pfsMerged.normCorrections")

    def apply(self, name: str, factor: np.ndarray, source: Optional[str] = None):
        """Apply a term to the norm, and record it

        Parameters
        ----------
        name : `str`
            Name of the term.
        factor : `numpy.ndarray` of `float`, shape ``(numFibers,)``
            Factor by which to multiply each fiber's norm;  NaN (or zero, which
            couldn't be undone) for no correction.
        source : `str`, optional
            The calibration that the term came from (e.g., a dataset ID).

        Raises
        ------
        RuntimeError
            If the term has already been applied to any fiber.
        """
        self._checkWritable()
        spec = self.getSpec(name)
        if np.any(self._factor(spec)[1]):
            raise RuntimeError(f"Term {name} has already been applied")
        factor = np.asarray(factor, dtype=float)
        with np.errstate(invalid="ignore"):
            good = np.isfinite(factor) & (factor != 0)
        self.spectra.norm *= np.where(good, factor, 1.0)[:, None]
        self._column(spec.column)[:] = np.where(good, factor - 1.0 if spec.isDeviation else factor, np.nan)
        if source is not None:
            self.spectra.metadata[self._key(name)] = source
        self._updateTotal()

    def _clear(self, names: Optional[Iterable[str]] = None) -> np.ndarray:
        """Mark terms as not applied, without changing the norm

        Returns
        -------
        cleared : `numpy.ndarray` of `bool`, shape ``(numFibers,)``
            Had any of the terms been applied to each fiber?
        """
        cleared = np.zeros(len(self.spectra), dtype=bool)
        for name in (self.names if names is None else names):
            spec = self.getSpec(name)
            applied = self._factor(spec)[1]
            self._column(spec.column)[applied] = np.nan
            cleared |= applied
        self._updateTotal()
        return cleared

    def remove(self, names: Optional[Iterable[str]] = None) -> np.ndarray:
        """Remove terms from the norm, and mark them as not applied

        Removing a term that hasn't been applied is harmless.

        Parameters
        ----------
        names : iterable of `str`, optional
            Names of the terms to remove;  all if ``None``.

        Returns
        -------
        removed : `numpy.ndarray` of `bool`, shape ``(numFibers,)``
            Was any term removed from each fiber?
        """
        self._checkWritable()
        names = self.names if names is None else list(names)
        self.spectra.norm /= self.total(names)[:, None]
        return self._clear(names)

    def describe(self) -> str:
        """Return a description of the terms and how many fibers each was applied to"""
        where = "" if self.arm is None else f" (arm {self.arm})"
        lines = [f"Norm corrections, version {self.version}{where}:"]
        for term in self.terms:
            applied = term.applied
            rng = ""
            if np.any(applied):
                rng = f", {term.factor[applied].min():.4f}..{term.factor[applied].max():.4f}"
            lines.append(f"  {term.name}: {term.doc};  applied to {applied.sum()}/{len(applied)} fibers"
                         f"{rng};  source {term.source}")
        return "\n".join(lines)


ARM_SLOTS = {"b": 0, "r": 1, "m": 1, "n": 2}
"""The position of each arm in wavelength, for a PfsMerged's ``armCoord``

At most two arms, in adjacent slots, contribute to any wavelength.
"""

ARMCOORD_EXTNAME = "ARMCOORD"
ARMCOORD_SCALE = 10000
ARMCOORD_BLANK = np.iinfo(np.uint16).max


def writeArmCoord(fits, armCoord: np.ndarray):
    """Write a PfsMerged's ``armCoord`` to a FITS file

    It is stored losslessly compressed as integers (the slot times
    ``ARMCOORD_SCALE``;  ``ARMCOORD_BLANK`` for NaN), as it is constant almost
    everywhere.  A weight quantised to 1e-4 is ample:  it multiplies the
    difference between the arms' corrections.

    Parameters
    ----------
    fits : `astropy.io.fits.HDUList`
        FITS file being written.
    armCoord : `numpy.ndarray` of `float`
        Arm coordinate of each pixel.
    """
    import astropy.io.fits
    data = np.full(armCoord.shape, ARMCOORD_BLANK, dtype=np.uint16)
    good = np.isfinite(armCoord)
    data[good] = np.rint(armCoord[good]*ARMCOORD_SCALE).astype(np.uint16)
    hdu = astropy.io.fits.CompImageHDU(data, name=ARMCOORD_EXTNAME)
    hdu.header["ARMSCALE"] = (ARMCOORD_SCALE, "armCoord = value/ARMSCALE")
    hdu.header["ARMBLANK"] = (ARMCOORD_BLANK, "Value for no data")
    slots = " ".join(f"{arm}:{slot}" for arm, slot in ARM_SLOTS.items())
    hdu.header["ARMSLOTS"] = (slots, "Slot of each arm")
    fits.append(hdu)


def readArmCoord(fits) -> Optional[np.ndarray]:
    """Read a PfsMerged's ``armCoord`` from a FITS file

    Parameters
    ----------
    fits : `astropy.io.fits.HDUList`
        FITS file being read.

    Returns
    -------
    armCoord : `numpy.ndarray` of `float`, or `None`
        Arm coordinate of each pixel;  `None` if the file doesn't have one.
    """
    if ARMCOORD_EXTNAME not in fits:
        return None
    hdu = fits[ARMCOORD_EXTNAME]
    data = hdu.data
    armCoord = data.astype(float)/hdu.header.get("ARMSCALE", ARMCOORD_SCALE)
    armCoord[data == hdu.header.get("ARMBLANK", ARMCOORD_BLANK)] = np.nan
    return armCoord


class MergedNormCorrections:
    """The corrections applied to the norm of a PfsMerged, combining its arms

    Each arm's corrections are per-fiber factors (see `NormCorrections`);
    where arms overlap, the merged spectrum is their weighted mean, with the
    weights recorded in ``pfsMerged.armCoord``.  Removing terms divides the
    norm by the weighted mean of the arms' factors.  That is exact where a
    single arm contributes, and correct to first order in the overlaps:  it
    neglects the weighted covariance of the arms' factors with the scatter of
    their fluxes about the mean (and the change in the weights themselves).

    Parameters
    ----------
    merged : `pfs.datamodel.PfsMerged`
        Merged spectra.
    """
    def __init__(self, merged):
        self.merged = merged
        self.arms = {arm: NormCorrections(merged, arm) for arm in ARMS}

    @property
    def version(self) -> int:
        """Version of the model (the same in all arms that record one)"""
        versions = set(
            corrections.version for corrections in self.arms.values()
            if corrections._key("version") in self.merged.metadata
        )
        if len(versions) > 1:
            raise RuntimeError(f"Inconsistent norm correction versions in the arms: {versions}")
        return versions.pop() if versions else 0

    @property
    def names(self) -> List[str]:
        """Names of the terms"""
        return [spec.name for spec in NORM_CORRECTION_TERMS[self.version]]

    def _armsInUse(self) -> List[NormCorrections]:
        """The arms with the merged version;  any others must have no corrections

        An arm that isn't present has no version keyword (so version 0) and
        no corrections.
        """
        version = self.version
        arms = []
        for arm, corrections in self.arms.items():
            if corrections.version == version:
                arms.append(corrections)
            elif any(np.any(term.applied) for term in corrections.terms):
                raise RuntimeError(f"Arm {arm} has norm correction version {corrections.version}, "
                                   f"not {version}")
        return arms

    def total(self, names: Optional[Iterable[str]] = None) -> np.ndarray:
        """Return the product of terms for each pixel

        Parameters
        ----------
        names : iterable of `str`, optional
            Names of the terms to multiply;  all if ``None``.

        Returns
        -------
        total : `numpy.ndarray` of `float`, shape ``(numFibers, length)``
            The arms' products of the terms, weighted as in the combination
            (unity where there's no data).
        """
        if self.merged.armCoord is None:
            raise RuntimeError("This PfsMerged doesn't record which arms each pixel came from (armCoord)")
        names = self.names if names is None else list(names)
        numSlots = max(ARM_SLOTS.values()) + 1
        slotFactor = np.ones((numSlots, len(self.merged)), dtype=float)
        for corrections in self._armsInUse():
            slotFactor[ARM_SLOTS[corrections.arm]] *= corrections.total(names)  # a fiber has only r or m

        armCoord = self.merged.armCoord
        good = np.isfinite(armCoord)
        coord = np.where(good, armCoord, 0.0)
        lower = np.clip(np.floor(coord).astype(int), 0, numSlots - 2)
        weight = coord - lower  # weight of the redder slot
        fiberIndex = np.broadcast_to(np.arange(len(self.merged))[:, None], coord.shape)
        total = (1 - weight)*slotFactor[lower, fiberIndex] + weight*slotFactor[lower + 1, fiberIndex]
        return np.where(good, total, 1.0)

    def remove(self, names: Optional[Iterable[str]] = None) -> np.ndarray:
        """Remove terms from the norm, and mark them as not applied

        Parameters
        ----------
        names : iterable of `str`, optional
            Names of the terms to remove;  all if ``None``.

        Returns
        -------
        removed : `numpy.ndarray` of `bool`, shape ``(numFibers,)``
            Was any term removed from each fiber, in any arm?
        """
        names = self.names if names is None else list(names)
        self.merged.norm /= self.total(names)
        removed = np.zeros(len(self.merged), dtype=bool)
        for corrections in self._armsInUse():
            removed |= corrections._clear(names)
        return removed

    def validate(self):
        """Check each arm's recorded total"""
        for corrections in self.arms.values():
            corrections.validate()

    def describe(self) -> str:
        """Return a description of each arm's terms"""
        return "\n".join(corrections.describe() for corrections in self.arms.values()
                         if any(np.any(term.applied) for term in corrections.terms))
