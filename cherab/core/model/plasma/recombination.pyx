# cython: language_level=3

# Copyright 2016-2023 Euratom
# Copyright 2016-2023 United Kingdom Atomic Energy Authority
# Copyright 2016-2023 Centro de Investigaciones Energéticas, Medioambientales y Tecnológicas
#
# Licensed under the EUPL, Version 1.1 or – as soon they will be approved by the
# European Commission - subsequent versions of the EUPL (the "Licence");
# You may not use this work except in compliance with the Licence.
# You may obtain a copy of the Licence at:
#
# https://joinup.ec.europa.eu/software/page/eupl5
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the Licence is distributed on an "AS IS" basis, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
#
# See the Licence for the specific language governing permissions and limitations
# under the Licence.

from cpython.mem cimport PyMem_Malloc, PyMem_Free
from libc.string cimport memset, memcpy
from libc.stdint cimport uint64_t
from raysect.optical cimport Spectrum, Point3D, Vector3D
from cherab.core cimport Plasma, AtomicData
from cherab.core.model.lineshape cimport doppler_shift, thermal_broadening, GaussianLine
from cherab.core.utility.constants cimport RECIP_4_PI


cdef enum:
    REC_PEC_CACHE_MASK = 4095
    REC_PEC_CACHE_ENTRIES = 8192


cdef inline uint64_t _hash_ne_te_rec(double ne, double te) noexcept nogil:
    cdef uint64_t u1 = 0, u2 = 0, h
    memcpy(&u1, &ne, sizeof(uint64_t))
    memcpy(&u2, &te, sizeof(uint64_t))
    h = (u1 * <uint64_t>0x9e3779b97f4a7c15ULL) ^ (u2 * <uint64_t>0xbf58476d1ce4e5b9ULL)
    h ^= h >> 30
    h *= <uint64_t>0xbf58476d1ce4e5b9ULL
    h ^= h >> 27
    return h


cdef class RecombinationLine(PlasmaModel):
    r"""
    Emitter that calculates spectral line emission from a plasma object
    as a result of dielectronic recombination of the target species.

    .. math::
        \epsilon_{\mathrm{recomb}}(\lambda) = \frac{1}{4 \pi} n_{Z_\mathrm{i} + 1} n_\mathrm{e}
        \mathrm{PEC}_{\mathrm{recomb}}(n_\mathrm{e}, T_\mathrm{e}) f(\lambda),

    where :math:`n_{Z_\mathrm{i} + 1}` is the recombining species density,
    :math:`\mathrm{PEC}_{\mathrm{recomb}}` is the dielectronic recombination photon emission coefficient
    for the specified spectral line of the :math:`Z_\mathrm{i}` ion,
    :math:`f(\lambda)` is the normalised spectral line shape,

    :param Line line: Spectroscopic emission line object.
    :param Plasma plasma: The plasma to which this emission model is attached. Default is None.
    :param AtomicData atomic_data: The atomic data provider for this model. Default is None.
    :param object lineshape: Line shape model class. Default is None (GaussianLine).
    :param object lineshape_args: A list of line shape model arguments. Default is None.
    :param object lineshape_kwargs: A dictionary of line shape model keyword arguments. Default is None.

    :ivar Plasma plasma: See parameter 'plasma'.
    :ivar AtomicData atomic_data: See parameter 'atomic_data'.
    :ivar Line line: The emission line object.
    :ivar LineShapeModel lineshape: The line shape model.
    """

    def __cinit__(self):
        self._pec_table = NULL
        self._last_entry = NULL

    def __dealloc__(self):
        if self._pec_table != NULL:
            PyMem_Free(self._pec_table)
            self._pec_table = NULL
        self._last_entry = NULL

    def __init__(self, Line line, Plasma plasma=None, AtomicData atomic_data=None, object lineshape=None,
                 object lineshape_args=None, object lineshape_kwargs=None):

        super().__init__(plasma, atomic_data)

        self._line = line

        self._lineshape_class = lineshape or GaussianLine
        if not issubclass(self._lineshape_class, LineShapeModel):
            raise TypeError("The attribute lineshape must be a subclass of LineShapeModel.")

        if lineshape_args:
            self._lineshape_args = lineshape_args
        else:
            self._lineshape_args = []
        if lineshape_kwargs:
            self._lineshape_kwargs = lineshape_kwargs
        else:
            self._lineshape_kwargs = {}

        # ensure that cache is initialised
        self._change()

    def __repr__(self):
        return '<RecombinationLine: element={}, charge={}, transition={}>'.format(self._line.element.name, self._line.charge, self._line.transition)

    @property
    def line(self) -> Line:
        return self._line
    
    @property
    def lineshape(self) -> LineShapeModel:
        return self._lineshape
    
    cpdef Spectrum emission(self, Point3D point, Vector3D direction, Spectrum spectrum):

        cdef double px = point.x
        cdef double py = point.y
        cdef double pz = point.z
        cdef double ne, ni, te, pec, radiance
        cdef _RecombPECCacheEntry *entry
        cdef _RecombPECCacheEntry *e0
        cdef _RecombPECCacheEntry *e1
        cdef uint64_t base

        # cache data on first run
        if self._target_species is None:
            self._populate_cache()

        ne = self._electron_distribution.density(px, py, pz)
        if ne <= 0.0:
            return spectrum

        te = self._electron_distribution.effective_temperature(px, py, pz)
        if te <= 0.0:
            return spectrum

        ni = self._target_dist.density(px, py, pz)
        if ni <= 0.0:
            return spectrum

        entry = self._last_entry
        if entry != NULL and entry.valid != 0 and entry.ne == ne and entry.te == te:
            pec = entry.pec
        else:
            base = (_hash_ne_te_rec(ne, te) & REC_PEC_CACHE_MASK) << 1
            e0 = &self._pec_table[base]
            e1 = &self._pec_table[base + 1]
            if e0.valid != 0 and e0.ne == ne and e0.te == te:
                pec = e0.pec
                self._last_entry = e0
            elif e1.valid != 0 and e1.ne == ne and e1.te == te:
                pec = e1.pec
                self._last_entry = e1
            else:
                pec = self._rates.evaluate(ne, te)
                if e0.valid == 0:
                    entry = e0
                elif e1.valid == 0:
                    entry = e1
                else:
                    e1[0] = e0[0]
                    entry = e0
                entry.ne = ne
                entry.te = te
                entry.pec = pec
                entry.valid = 1
                self._last_entry = entry

        # add emission line to spectrum
        radiance = RECIP_4_PI * pec * ne * ni
        return self._lineshape.add_line(radiance, point, direction, spectrum)

    def emission_stokes(self, Point3D point, Vector3D direction, object stokes, Vector3D ref_axis):
        """Accumulate polarized Stokes emission for this recombination line."""
        cdef double px = point.x
        cdef double py = point.y
        cdef double pz = point.z
        cdef double ne, ni, te, pec, radiance

        if self._target_species is None:
            self._populate_cache()

        ne = self._electron_distribution.density(px, py, pz)
        if ne <= 0.0:
            return stokes

        te = self._electron_distribution.effective_temperature(px, py, pz)
        if te <= 0.0:
            return stokes

        ni = self._target_dist.density(px, py, pz)
        if ni <= 0.0:
            return stokes

        pec = self._rates.evaluate(ne, te)
        radiance = RECIP_4_PI * pec * ne * ni
        if hasattr(self._lineshape, "add_stokes_line"):
            return self._lineshape.add_stokes_line(radiance, point, direction, stokes, ref_axis)
        spec = stokes.to_spectrum()
        spec.clear()
        spec = self._lineshape.add_line(radiance, point, -direction, spec)
        stokes.samples[0, :] += spec.samples
        return stokes

    cdef int _populate_cache(self) except -1:

        # sanity checks
        if self._plasma is None:
            raise RuntimeError("The emission model is not connected to a plasma object.")
        if self._atomic_data is None:
            raise RuntimeError("The emission model is not connected to an atomic data source.")

        if self._line is None:
            raise RuntimeError("The emission line has not been set.")

        self._electron_distribution = self._plasma.get_electron_distribution()

        # locate target species
        # note: the target species receives an electron during recombination so must have
        # a charge +1 relative to the charge state required for the emission line
        receiver_charge = self._line.charge + 1
        try:
            self._target_species = self._plasma.composition.get(self._line.element, receiver_charge)
        except ValueError:
            raise RuntimeError("The plasma object does not contain the ion species for the specified line "
                               "(element={}, charge={}).".format(self._line.element.symbol, receiver_charge))
        self._target_dist = self._target_species.distribution

        # obtain rate function
        self._rates = self._atomic_data.recombination_pec(self._line.element, self._line.charge, self._line.transition)
        if self._pec_table == NULL:
            self._pec_table = <_RecombPECCacheEntry *> PyMem_Malloc(sizeof(_RecombPECCacheEntry) * REC_PEC_CACHE_ENTRIES)
            if self._pec_table == NULL:
                raise MemoryError()
        memset(self._pec_table, 0, sizeof(_RecombPECCacheEntry) * REC_PEC_CACHE_ENTRIES)
        self._last_entry = NULL

        # identify wavelength
        self._wavelength = self._atomic_data.wavelength(self._line.element, self._line.charge, self._line.transition)

        # instance line shape renderer
        self._lineshape = self._lineshape_class(self._line, self._wavelength, self._target_species, self._plasma,
                                                self._atomic_data, *self._lineshape_args, **self._lineshape_kwargs)

    def _change(self):

        # clear cache to force regeneration on first use
        self._target_species = None
        self._electron_distribution = None
        self._target_dist = None
        self._wavelength = 0.0
        self._rates = None
        self._lineshape = None
        self._last_entry = NULL
        if self._pec_table != NULL:
            memset(self._pec_table, 0, sizeof(_RecombPECCacheEntry) * REC_PEC_CACHE_ENTRIES)
