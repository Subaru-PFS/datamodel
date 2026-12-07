from collections.abc import Mapping
from typing import (
    Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Type, Union, cast, overload
)

import astropy.io.fits
import numpy as np
import yaml
from astropy.io.fits import BinTableHDU, Column, CompImageHDU, HDUList, Header, ImageHDU, PrimaryHDU

from .masks import MaskHelper
from .observations import Observations
from .pfsConfig import TargetType
from .pfsTable import PfsTable
from .target import Target
from .fluxTable import FluxTable
from .pfsFiberArray import PfsFiberArray
from .io import BinTableReader
from .utils import astropyHeaderFromDict, astropyHeaderToDict, markVacuumWavelengths
from .pfsLsf import PfsLsf, lsfToDatamodel

__all__ = ["PfsTargetSpectra",]


class PfsTargetSpectra(Mapping[Target, PfsFiberArray]):
    """A collection of `PfsFiberArray` indexed by target

    Parameters
    ----------
    spectra : list of `PfsFiberArray`
        Spectra to be indexed by target.
    metadata : `dict` mapping `str` to any, optional
        Metadata to be stored in FITS header.
    """

    PfsFiberArrayClass: Type[PfsFiberArray]  # Subclasses must override
    NotesClass: Type[PfsTable]  # Subclasses must override

    def __init__(
        self, spectra: Sequence[PfsFiberArray], metadata: Optional[Mapping[str, Any]] = None, lsf=None
    ):
        super().__init__()
        if metadata is None:
            metadata = dict()
        self.lsf = lsf  # Line-spread function of the spectra (keyed by target), or None
        self.spectra: Dict[Target, PfsFiberArray] = {spectrum.target: spectrum for spectrum in spectra}
        if len(self.spectra) != len(spectra):
            raise RuntimeError("Spectra targets not unique")
        self.metadata = metadata

        # Lookup by catId,objId
        self._byCatIdObjId: Dict[Tuple[int, int], PfsFiberArray]
        self._byCatIdObjId = {(ss.target.catId, ss.target.objId): ss for ss in spectra}
        if len(self._byCatIdObjId) != len(spectra):
            raise RuntimeError("Spectra catId,objId not unique")

        # Lookup by objId (only when all objIds are unique)
        self._byObjId: Optional[Dict[int, PfsFiberArray]]
        self._byObjId = {tt.objId: ss for tt, ss in self.spectra.items()}
        if len(self._byObjId) != len(self.spectra):
            # Disable lookup by objId
            self._byObjId = None

    @overload
    def __getitem__(self, objId: int) -> PfsFiberArray:
        ...

    @overload
    def __getitem__(self, catId: int, objId: int) -> PfsFiberArray:
        ...

    @overload
    def __getitem__(self, catIdObjId: Tuple[int, int]) -> PfsFiberArray:
        ...

    @overload
    def __getitem__(self, target: Target) -> PfsFiberArray:
        ...

    def __getitem__(
        self, first: Union[int, Target, Tuple[int, int]], second: Optional[int] = None
    ) -> PfsFiberArray:
        """Retrieve spectrum for target

        The following overloads are supported:
        - Retrieve by ``objId`` (only available when all ``objId`` are unique):
            ``spectra[objId]``
        - Retrieve by ``catId`` and ``objId``: ``spectra[catId, objId]`` or
            ``spectra[(catId, objId)]``
        - Retrieve by `Target`: ``spectra[target]``
        """
        if second is not None:
            return self._byCatIdObjId[(cast(int, first), second)]
        if isinstance(first, tuple):
            return self._byCatIdObjId[first]

        if isinstance(first, (int, np.integer)):
            if self._byObjId is None:
                raise KeyError("objId lookup not available when all objIds are not unique")
            return self._byObjId[cast(int, first)]
        return self.spectra[first]

    def __iter__(self) -> Iterator[Target]:
        """Return iterator over targets"""
        return iter(self.spectra)

    def __len__(self) -> int:
        """Return number of spectra"""
        return len(self.spectra)

    def __contains__(self, target) -> bool:
        """Return whether target has spectrum

        The following overloads are supported:
        - Check by ``objId`` (only available when all ``objId`` are unique):
            ``objId in spectra``
        - Check by ``catId`` and ``objId``: ``(catId, objId) in spectra``
        - Check by `Target`: ``target in spectra``
        """
        if isinstance(target, tuple):
            return target in self._byCatIdObjId
        if isinstance(target, (int, np.integer)):
            if self._byObjId is None:
                raise KeyError("objId lookup not available when objIds are not unique")
            return cast(int, target) in self._byObjId
        return target in self.spectra

    @classmethod
    def readFits(
        cls,
        filename: str,
        objId: Optional[Union[int, Iterable[int]]] = None,
        *,
        catId: Optional[int] = None,
        readLsf: Optional[bool] = None,
    ) -> "PfsTargetSpectra":
        """Read from FITS file

        A subset of the spectra may be read by specifying ``objId`` (and
        optionally ``catId``). Only the selected spectra are read from the
        file, which is much faster than reading everything.

        Parameters
        ----------
        filename : `str`
            Filename of FITS file.
        objId : `int` or iterable of `int`, optional
            Object identifier(s) of the spectra to read. If not specified,
            all spectra are read.
        catId : `int`, optional
            Catalog identifier of the spectra to read. If not specified, all
            catalogs are read.
        readLsf : `bool`, optional
            Read the line-spread function? The default is to read it only when
            reading all spectra. The line-spread function cannot be read when
            reading a subset of the spectra.

        Returns
        -------
        self : ``cls``
            Constructed instance, from FITS file.

        Raises
        ------
        KeyError
            If any of the requested ``objId`` is not present.
        ValueError
            If ``readLsf`` is requested when reading a subset.
        """
        isSubset = objId is not None or catId is not None
        if readLsf is None:
            readLsf = not isSubset
        elif readLsf and isSubset:
            raise ValueError("Cannot read the LSF when reading a subset of the spectra")

        spectra = []
        with astropy.io.fits.open(filename) as fits:
            header = astropyHeaderToDict(fits[0].header)

            targetTable = BinTableReader(fits["TARGET"])
            rows = np.arange(targetTable.numRows)
            if catId is not None:
                rows = rows[targetTable.column("catId")[rows] == catId]
            if objId is not None:
                objIdList = [objId] if isinstance(objId, (int, np.integer)) else list(objId)
                selectObjId = targetTable.column("objId")[rows]
                missing = set(objIdList) - set(selectObjId.tolist())
                if missing:
                    raise KeyError(f"objId {sorted(missing)} not found in {filename}")
                rows = rows[np.isin(selectObjId, objIdList)]

            targetFluxTable = BinTableReader(fits["TARGETFLUX"])
            targetFluxRows = targetFluxTable.groupRows("targetId")
            observationsTable = BinTableReader(fits["OBSERVATIONS"])
            observationsRows = observationsTable.groupRows("targetId")
            haveObsTime = "obsTime" in observationsTable.names
            haveExpTime = "expTime" in observationsTable.names
            metadataTable = BinTableReader(fits["METADATA"])
            fluxTableTable = BinTableReader(fits["FLUXTABLE"])
            notesTable = cls.NotesClass.readHdu(fits)

            wavelengthData = _readSpectralData(fits["WAVELENGTH"], rows, np.float64)
            fluxData = _readSpectralData(fits["FLUX"], rows, np.float32)
            maskData = _readSpectralData(fits["MASK"], rows, np.int32)
            skyData = _readSpectralData(fits["SKY"], rows, np.float32)
            covarData = _readSpectralData(fits["COVAR"], rows, np.float32)
            covar2Data = _readSpectralData(fits["COVAR2"], rows) if "COVAR2" in fits else None
            lsf = PfsLsf.fromFits(fits) if readLsf else None  # None if there isn't one

            for index, ii in enumerate(rows):
                targetId = targetTable.column("targetId")[ii]
                select = targetFluxRows.get(targetId, _EMPTY_ROWS)
                fiberFlux = dict(
                    zip(
                        (targetFluxTable.string("filterName", jj) for jj in select),
                        targetFluxTable.column("fiberFlux")[select],
                    )
                )
                target = Target(
                    targetTable.column("catId")[ii],
                    targetTable.column("tract")[ii],
                    targetTable.string("patch", ii),
                    targetTable.column("objId")[ii],
                    targetTable.column("ra")[ii],
                    targetTable.column("dec")[ii],
                    TargetType(targetTable.column("targetType")[ii]),
                    fiberFlux=fiberFlux,
                )

                select = observationsRows.get(targetId, _EMPTY_ROWS)
                observations = Observations(
                    observationsTable.column("visit")[select],
                    [observationsTable.string("arm", jj) for jj in select],
                    observationsTable.column("spectrograph")[select],
                    observationsTable.column("pfsDesignId")[select],
                    observationsTable.column("fiberId")[select],
                    observationsTable.column("pfiNominal")[select],
                    observationsTable.column("pfiCenter")[select],
                    [observationsTable.string("obsTime", jj) for jj in select] if haveObsTime else None,
                    observationsTable.column("expTime")[select] if haveExpTime else None,
                )

                assert metadataTable.column("targetId")[ii] == targetId
                metadata = yaml.load(metadataTable.string("metadata", ii), Loader=_YamlLoader)
                flags = MaskHelper.fromFitsHeader(metadata, strip=True)

                assert fluxTableTable.column("targetId")[ii] == targetId
                fluxTable = FluxTable(
                    fluxTableTable.array("wavelength", ii),
                    fluxTableTable.array("flux", ii),
                    fluxTableTable.array("error", ii),
                    fluxTableTable.array("mask", ii),
                    flags,
                )

                notes = cls.PfsFiberArrayClass.NotesClass(
                    **{col.name: getattr(notesTable, col.name)[ii] for col in notesTable.schema}
                )

                # Wavelength: we might write a single array if everything has the same length and value
                wavelength: np.ndarray
                if isinstance(wavelengthData, np.ndarray) and len(wavelengthData.shape) == 1:
                    wavelength = wavelengthData
                else:
                    wavelength = wavelengthData[index]

                spectrum = cls.PfsFiberArrayClass(
                    target,
                    observations,
                    wavelength,
                    fluxData[index],
                    maskData[index],
                    skyData[index],
                    covarData[index],
                    covar2Data[index] if covar2Data is not None else [],
                    flags,
                    metadata,
                    fluxTable,
                    notes,
                )
                spectra.append(spectrum)

        return cls(spectra, header, lsf)

    def writeFits(self, filename: str):
        """Write to FITS file

        This API is intended for use by the LSST data butler, which handles
        translating the desired identity into a filename.

        Parameters
        ----------
        filename : `str`
            Filename of FITS file.
        """
        # NOTE: When making any changes to this method that modify the output
        # format, increment the DAMD_VER header value and record the change in
        # the versions.txt file.
        fits = HDUList()
        header = astropyHeaderFromDict(self.metadata)
        header['DAMD_VER'] = (2, "PfsTargetSpectra datamodel version")
        fits.append(PrimaryHDU(header=header))

        targetId = np.arange(len(self), dtype=np.int16)
        fits.append(
            BinTableHDU.from_columns(
                [
                    Column("targetId", "I", array=targetId),
                    Column("catId", "J", array=[target.catId for target in self]),
                    Column("tract", "J", array=[target.tract for target in self]),
                    Column("patch", "PA()", array=[target.patch for target in self]),
                    Column("objId", "K", array=[target.objId for target in self]),
                    Column("ra", "D", array=[target.ra for target in self]),
                    Column("dec", "D", array=[target.dec for target in self]),
                    Column("targetType", "I", array=[int(target.targetType) for target in self]),
                ],
                name="TARGET",
            )
        )

        numFluxes = sum(len(target.fiberFlux) for target in self)
        targetFluxIndex = np.empty(numFluxes, dtype=np.int16)
        filterName: List[str] = []
        fiberFlux = np.empty(numFluxes, dtype=np.float32)
        start = 0
        for tt, target in zip(targetId, self):
            num = len(target.fiberFlux)
            stop = start + num
            targetFluxIndex[start:stop] = tt
            filterName += list(target.fiberFlux.keys())
            fiberFlux[start:stop] = np.array(list(target.fiberFlux.values()))
            start = stop

        fits.append(
            BinTableHDU.from_columns(
                [
                    Column("targetId", "I", array=targetFluxIndex),
                    Column("filterName", "PA()", array=filterName),
                    Column("fiberFlux", "E", array=fiberFlux),
                ],
                name="TARGETFLUX",
            )
        )

        numObservations = sum(len(ss.observations) for ss in self.values())
        observationsIndex = np.empty(numObservations, dtype=np.int16)
        visit = np.empty(numObservations, dtype=np.int32)
        arm: List[str] = []
        spectrograph = np.empty(numObservations, dtype=np.int16)
        pfsDesignId = np.empty(numObservations, dtype=np.int64)
        fiberId = np.empty(numObservations, dtype=np.int32)
        pfiNominal = np.empty((numObservations, 2), dtype=float)
        pfiCenter = np.empty((numObservations, 2), dtype=float)
        obsTime: List[str] = []
        expTime = np.empty(numObservations, dtype=float)
        start = 0
        for tt, spectrum in zip(targetId, self.values()):
            observations = spectrum.observations
            num = len(observations)
            stop = start + num
            observationsIndex[start:stop] = tt
            visit[start:stop] = observations.visit
            arm += list(observations.arm)
            spectrograph[start:stop] = observations.spectrograph
            pfsDesignId[start:stop] = observations.pfsDesignId
            fiberId[start:stop] = observations.fiberId
            pfiNominal[start:stop] = observations.pfiNominal
            pfiCenter[start:stop] = observations.pfiCenter
            obsTime += list(observations.obsTime)
            expTime[start:stop] = observations.expTime
            start = stop

        fits.append(
            BinTableHDU.from_columns(
                [
                    Column("targetId", "I", array=observationsIndex),
                    Column("visit", "J", array=visit),
                    Column("arm", "PA()", array=arm),
                    Column("spectrograph", "I", array=spectrograph),
                    Column("pfsDesignId", "K", array=pfsDesignId),
                    Column("fiberId", "J", array=fiberId),
                    Column("pfiNominal", "2D", array=pfiNominal),
                    Column("pfiCenter", "2D", array=pfiCenter),
                    Column("obsTime", "PA()", array=obsTime),
                    Column("expTime", "E", array=expTime),
                ],
                name="OBSERVATIONS",
            )
        )

        lengths = [len(spectrum) for spectrum in self.values()]
        sameLengths = len(set(lengths)) == 1

        def writeComponent(component: str, hduName: str, dtype: type[object]):
            """Write a component of the spectra

            If all spectra have the same length, then we write as an image.
            Otherwise, we write as a table.

            Parameters
            ----------
            component : `str`
                Name of the component.
            hduName : `str`
                Name of the HDU.
            dtype : `type`
                Data type.
            """
            data = [getattr(spectrum, component).astype(dtype) for spectrum in self.values()]
            if len(data) == 0:
                fits.append(ImageHDU(data=np.array(data, dtype=dtype), name=hduName))
                return
            allDims = set([len(dd.shape) for dd in data])
            if len(allDims) != 1:
                raise RuntimeError(f"Data for {component} have different dimensions: {allDims}")
            dims = allDims.pop()
            if dims >= 3:
                raise RuntimeError(f"Data for {component} have too many dimensions: {dims}")
            if sameLengths and dims == 1:
                HduClass = CompImageHDU if dtype in (np.int16, np.int32, np.int64) else ImageHDU
                fits.append(HduClass(data=np.array(data), name=hduName))
                return
            code = {np.float32: "E", np.float64: "D", np.int16: "I", np.int32: "J", np.int64: "K"}[dtype]
            if dims == 1:
                table = BinTableHDU.from_columns([Column("value", f"P{code}()", array=data)], name=hduName)
            else:
                allNumRows = set([dd.shape[0] for dd in data])
                if len(allNumRows) != 1:
                    raise RuntimeError(f"Data for {component} have different numbers of rows: {allNumRows}")
                numRows = allNumRows.pop()
                columns = [
                    Column(f"row_{ii}", f"P{code}()", array=[dd[ii] for dd in data]) for ii in range(numRows)
                ]
                table = BinTableHDU.from_columns(columns, name=hduName)
            fits.append(table)

        # Wavelength: we can write a single array if everything has the length and value
        wavelength = [spectrum.wavelength for spectrum in self.values()]
        if sameLengths and all(np.all(wl == wavelength[0]) for wl in wavelength):
            fits.append(ImageHDU(data=wavelength[0], name="WAVELENGTH"))
        else:
            writeComponent("wavelength", "WAVELENGTH", np.float64)
        markVacuumWavelengths(fits[-1])

        writeComponent("flux", "FLUX", np.float32)
        writeComponent("mask", "MASK", np.int32)
        writeComponent("sky", "SKY", np.float32)
        writeComponent("covar", "COVAR", np.float32)

        haveCovar2 = [spectrum.covar2 is not None for spectrum in self.values()]
        if len(set(haveCovar2)) == 2:
            raise RuntimeError("covar2 must be uniformly populated")
        if any(haveCovar2):
            fits.append(ImageHDU(data=[spectrum.covar2 for spectrum in self.values()], name="COVAR2"))

        # Metadata table
        metadata: List[str] = []
        for spectrum in self.values():
            md = spectrum.metadata.copy()
            md.update(spectrum.flags.toFitsHeader())
            md = {kk.removeprefix("HIERARCH "): vv for kk, vv in md.items()}  # This isn't actual FITS
            metadata.append(yaml.dump(md))
        fits.append(
            BinTableHDU.from_columns(
                [
                    Column("targetId", "I", array=targetId),
                    Column("metadata", "PA()", array=metadata),
                ],
                name="METADATA",
            )
        )

        fits.append(
            BinTableHDU.from_columns(
                [
                    Column("targetId", "I", array=targetId),
                    Column(
                        "wavelength",
                        "QD()",
                        array=[
                            spectrum.fluxTable.wavelength if spectrum.fluxTable else []
                            for spectrum in self.values()
                        ],
                    ),
                    Column(
                        "flux",
                        "QE()",
                        array=[
                            spectrum.fluxTable.flux if spectrum.fluxTable else []
                            for spectrum in self.values()
                        ],
                    ),
                    Column(
                        "error",
                        "QE()",
                        array=[
                            spectrum.fluxTable.error if spectrum.fluxTable else []
                            for spectrum in self.values()
                        ],
                    ),
                    Column(
                        "mask",
                        "QJ()",
                        array=[
                            spectrum.fluxTable.mask if spectrum.fluxTable else []
                            for spectrum in self.values()
                        ],
                    ),
                ],
                name="FLUXTABLE",
            )
        )

        notes = self.NotesClass.empty(len(self))
        for ii, spectrum in enumerate(self.values()):
            notes.setRow(ii, **spectrum.notes.getDict())
        notes.writeHdu(fits)

        # The LSF identifies the spectra by their index in the TARGET HDU
        lsf = lsfToDatamodel(self.lsf, keys=list(self))
        if lsf is not None:
            lsf.toFits(fits)

        with open(filename, "wb") as fd:
            fits.writeto(fd)


# Use the C YAML loader (much faster) if available
_YamlLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

_EMPTY_ROWS = np.zeros(0, dtype=int)


def _readSpectralData(
    hdu: Union[ImageHDU, CompImageHDU, BinTableHDU], rows: np.ndarray, dtype: Optional[type] = None
) -> Union[np.ndarray, List[np.ndarray]]:
    """Read spectral data (e.g., flux, mask) for selected spectra

    Parameters
    ----------
    hdu : `astropy.io.fits.ImageHDU` or `astropy.io.fits.BinTableHDU`
        HDU containing the data (may also be a compressed image).
    rows : `numpy.ndarray` of `int`
        Indices of the spectra to read.
    dtype : `type`, optional
        Data type. If not specified, the type in the file is used (in native
        byte order).

    Returns
    -------
    data : `numpy.ndarray` or list of `numpy.ndarray`
        Data for the selected spectra (in the order of ``rows``), or the data
        for all spectra if it is a one-dimensional image (i.e., common to all
        spectra).
    """
    if isinstance(hdu, (ImageHDU, CompImageHDU)):
        if dtype is None and hdu.data is not None:
            dtype = hdu.data.dtype.newbyteorder("=")
        if hdu.data is None:
            return np.zeros(0, dtype=dtype)
        if len(hdu.data.shape) == 1:
            return hdu.data.astype(dtype)  # Common to all spectra
        numSpectra = hdu.data.shape[0]
        if len(rows) == numSpectra and np.all(rows == np.arange(numSpectra)):
            return hdu.data.astype(dtype)
        section = hdu.section if isinstance(hdu, CompImageHDU) else hdu.data
        return np.array([section[int(ii)] for ii in rows], dtype=dtype)

    table = BinTableReader(hdu)
    if "row_0" in table.names:
        numRows = len(table.names)
        return [
            np.array([table.array(f"row_{jj}", ii) for jj in range(numRows)], dtype=dtype) for ii in rows
        ]
    if len(table.names) == 1:
        return [table.array("value", ii).astype(dtype) for ii in rows]
    raise RuntimeError(f"Cannot read data from HDU {hdu.name}")
