"""Each fiber's throughput in the cobraHome state, relative to the smooth (theta, phi) model at home

The fiber normalizations are measured with the cobras in the cobraHome state (both arms driven against their
hard stops), where a fiber's throughput is off the smooth surface of `PfsThetaPhiModel` by a factor 1 + delta.
delta changes from run to run (it belongs to the hard-stop state, which shifts when cobras are serviced or
dust moves), so it is a calibration of its own, one per run, selected by the butler's validity range;  the
smooth model it is measured against doesn't change.
"""
from typing import Any, Dict, Optional

import numpy as np
import astropy.io.fits

from .utils import astropyHeaderFromDict, astropyHeaderToDict

__all__ = ("PfsThetaPhiHome",)


class PfsThetaPhiHome:
    """Each fiber's offset delta in the cobraHome state, for one run

    A spectrum taken with the cobra anywhere but cobraHome is corrected by (1 + alpha s)/(1 + delta) (see
    `PfsThetaPhiModel.getCorrection`).

    Parameters
    ----------
    fiberId : `numpy.ndarray` of `int`, shape ``(numFibers,)``
        Fiber identifiers.
    delta : `numpy.ndarray` of `float`, shape ``(numFibers,)``
        Throughput of a cobraHome exposure relative to the smooth surface at home, minus 1 (NaN if not
        measured).
    numExposures : `numpy.ndarray` of `int`, shape ``(numFibers,)``
        Number of cobraHome exposures delta was measured from (0 if not measured).
    run : `str`
        Label of the run the offsets were measured in.
    smoothId : `str`
        ``MODEL_ID`` of the `PfsThetaPhiModel` the offsets are relative to.
    metadata : `dict` (`str`: POD), optional
        Keyword-value pairs for the header (provenance, the nights used, calibration date).
    """

    def __init__(
        self,
        fiberId: np.ndarray,
        delta: np.ndarray,
        numExposures: np.ndarray,
        run: str,
        smoothId: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.fiberId = np.asarray(fiberId, dtype=int)
        self.delta = np.asarray(delta, dtype=float)
        self.numExposures = np.asarray(numExposures, dtype=int)
        self.run = str(run)
        self.smoothId = str(smoothId)
        self.metadata = dict(metadata) if metadata else {}
        self._index = {int(fid): ii for ii, fid in enumerate(self.fiberId)}
        self.validate()

    def validate(self):
        """Check that the arrays have consistent shapes"""
        num = len(self.fiberId)
        assert self.delta.shape == (num,)
        assert self.numExposures.shape == (num,)

    def __len__(self) -> int:
        """Return the number of fibers"""
        return len(self.fiberId)

    def __contains__(self, fiberId: int) -> bool:
        """Is the fiber present?"""
        return int(fiberId) in self._index

    def getHomeOffset(self, fiberId: np.ndarray) -> np.ndarray:
        """Return delta:  a cobraHome exposure's throughput relative to the surface at home, minus 1

        Parameters
        ----------
        fiberId : array_like of `int`
            Fiber identifiers.

        Returns
        -------
        delta : `numpy.ndarray` of `float`
            NaN if not measured, or for unknown fibers.
        """
        fiberId = np.asarray(fiberId)
        index = np.array([self._index.get(int(ff), -1) for ff in fiberId.ravel()], dtype=int)
        index = index.reshape(fiberId.shape)
        return np.where(index >= 0, self.delta[np.clip(index, 0, None)], np.nan)

    def checkSmoothModel(self, model) -> None:
        """Check that these offsets were measured against a given smooth model

        Parameters
        ----------
        model : `pfs.datamodel.PfsThetaPhiModel`
            The smooth model.

        Raises
        ------
        RuntimeError
            If the offsets record a different model.
        """
        if self.smoothId != model.modelId:
            raise RuntimeError(
                f"thetaPhiHome ({self.run}) was measured against thetaPhiModel {self.smoothId}, "
                f"not {model.modelId}"
            )

    @classmethod
    def _readImpl(cls, fits: astropy.io.fits.HDUList) -> Dict[str, Any]:
        """Implementation for reading from FITS file

        Parameters
        ----------
        fits : `astropy.io.fits.HDUList`
            Opened FITS file.

        Returns
        -------
        kwargs : ``dict``
            Keyword arguments for constructing PfsThetaPhiHome.
        """
        version = fits[0].header["DAMD_VER"]
        if version != 1:
            raise RuntimeError(f"Cannot read PfsThetaPhiHome with DAMD_VER={version}")
        metadata = astropyHeaderToDict(fits[0].header)
        run = fits[0].header["RUN"]
        smoothId = fits[0].header["SMOOTH_ID"]
        for key in ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "DAMD_VER", "RUN", "SMOOTH_ID"):
            metadata.pop(key, None)
        fibers = fits["FIBERS"].data
        return dict(
            fiberId=fibers["FIBERID"].astype(int),
            delta=fibers["DELTA"].astype(float),
            numExposures=fibers["NUM_EXPOSURES"].astype(int),
            run=str(run).strip(),
            smoothId=str(smoothId).strip(),
            metadata=metadata,
        )

    @classmethod
    def readFits(cls, filename: str) -> "PfsThetaPhiHome":
        """Read from FITS file

        This API is intended for use by the LSST data butler, which handles
        translating the desired identity into a filename.

        Parameters
        ----------
        filename : `str`
            Filename of FITS file.

        Returns
        -------
        self : ``cls``
            Constructed instance, from FITS file.
        """
        with astropy.io.fits.open(filename) as fd:
            data = cls._readImpl(fd)
        return cls(**data)

    def _writeImpl(self, fits: astropy.io.fits.HDUList):
        """Implementation for writing to FITS file

        Parameters
        ----------
        fits : `astropy.io.fits.HDUList`
            List of FITS HDUs.
        """
        # NOTE: When making any changes to this method that modify the output
        # format, increment the DAMD_VER header value and record the change in
        # the versions.txt file.
        from astropy.io.fits import BinTableHDU, Column, Header, PrimaryHDU

        header = astropyHeaderFromDict(self.metadata)
        header["DAMD_VER"] = (1, "PfsThetaPhiHome datamodel version")
        header["RUN"] = (self.run, "Run the offsets were measured in")
        header["SMOOTH_ID"] = (self.smoothId, "MODEL_ID of the thetaPhiModel the offsets are relative to")
        fits.append(PrimaryHDU(header=header))

        inherit = Header()
        inherit["INHERIT"] = True
        fits.append(BinTableHDU.from_columns([
            Column(name="FIBERID", format="J", array=self.fiberId),
            Column(name="DELTA", format="D", array=self.delta),
            Column(name="NUM_EXPOSURES", format="J", array=self.numExposures),
        ], name="FIBERS", header=inherit))

    def writeFits(self, filename: str):
        """Write to FITS file

        This API is intended for use by the LSST data butler, which handles
        translating the desired identity into a filename.

        Parameters
        ----------
        filename : `str`
            Filename of FITS file.
        """
        fits = astropy.io.fits.HDUList()
        self._writeImpl(fits)
        with open(filename, "wb") as fd:
            fits.writeto(fd)
