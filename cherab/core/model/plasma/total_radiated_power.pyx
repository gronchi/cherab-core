# Copyright 2016-2018 Euratom
# Copyright 2016-2018 United Kingdom Atomic Energy Authority
# Copyright 2016-2018 Centro de Investigaciones Energéticas, Medioambientales y Tecnológicas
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
from cherab.core.distribution cimport Maxwellian
from cherab.core.math.mappers cimport AxisymmetricMapper
from cherab.core.utility.constants cimport RECIP_4_PI
from cherab.core.atomic.elements import hydrogen, deuterium, tritium
cimport cython


cdef enum:
    TRP_CACHE_SETS = 4096
    TRP_CACHE_MASK = 4095
    TRP_CACHE_ENTRIES = 8192
    TRP_FLAG_PLT = 1
    TRP_FLAG_PRB = 2
    TRP_FLAG_PRC = 4


cdef inline uint64_t _hash_ne_te(double ne, double te) noexcept nogil:
    cdef uint64_t u1 = 0, u2 = 0, h
    memcpy(&u1, &ne, sizeof(uint64_t))
    memcpy(&u2, &te, sizeof(uint64_t))
    h = (u1 * <uint64_t>0x9e3779b97f4a7c15ULL) ^ (u2 * <uint64_t>0xbf58476d1ce4e5b9ULL)
    h ^= h >> 30
    h *= <uint64_t>0xbf58476d1ce4e5b9ULL
    h ^= h >> 27
    return h


cdef class TotalRadiatedPower(PlasmaModel):
    r"""
    Emitter that calculates total power radiated by a given ion, which includes:

    - line power due to electron impact excitation,
    - continuum and line power due to recombination and Bremsstrahlung,
    - line power due to charge exchange with thermal neutral hydrogen and its isotopes.

    The emission calculated by this model is spectrally unresolved,
    which means that the total radiated power will be spread of the entire
    observable spectral range.

    .. math::
        \epsilon_{\mathrm{total}} = \frac{1}{4 \pi \Delta\lambda} \left(
        n_{Z_\mathrm{i}} n_\mathrm{e} C_{\mathrm{excit}}(n_\mathrm{e}, T_\mathrm{e}) + 
        n_{Z_\mathrm{i} + 1} n_\mathrm{e} C_{\mathrm{recomb}}(n_\mathrm{e}, T_\mathrm{e}) +
        n_{Z_\mathrm{i} + 1} n_\mathrm{hyd} C_{\mathrm{cx}}(n_\mathrm{e}, T_\mathrm{e}) \right)

    where :math:`n_{Z_\mathrm{i}}` is the target species density;
    :math:`n_{Z_\mathrm{i} + 1}` is the recombining species density;
    :math:`n_{\mathrm{hyd}}` is the total density of all hydrogen isotopes;
    :math:`C_{\mathrm{excit}}, C_{\mathrm{recomb}}, C_{\mathrm{cx}}` are the radiated power
    coefficients in :math:`W m^3` due to electron impact excitation, recombination
    + Bremsstrahlung and charge exchange with thermal neutral hydrogen, respectively;
    :math:`\Delta\lambda` is the observable spectral range.

    :param Element element: The atomic element/isotope.
    :param int charge: The charge state of the element/isotope.
    :param Plasma plasma: The plasma to which this emission model is attached. Default is None.
    :param AtomicData atomic_data: The atomic data provider for this model. Default is None.

    :ivar Element element: See parameter 'element'.
    :ivar int charge: See parameter 'charge'.
    """

    def __cinit__(self):
        self._rate_table = NULL
        self._last_entry = NULL

    def __dealloc__(self):
        if self._rate_table != NULL:
            PyMem_Free(self._rate_table)
            self._rate_table = NULL
        self._last_entry = NULL

    def __init__(self, Element element, int charge, Plasma plasma=None, AtomicData atomic_data=None):

        if not 0 <= charge < element.atomic_number:
            raise ValueError('TotalRadiatedPower cannot be calculated for charge state (element={}, ionisation={}).'
                             ''.format(element.symbol, charge))

        super().__init__(plasma, atomic_data)

        self._element = element
        self._charge = charge

        # ensure that cache is initialised
        self._change()
    
    @property
    def element(self) -> Element:
        return self._element
    
    @property
    def charge(self) -> int:
        return self._charge

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.cdivision(True)
    cdef double _power_density_with_densities(self, double x, double y, double z, double ne, double te, double ni, double ni_upper, double *nhyd_ptr, bint *nhyd_evaluated_ptr) except? -1e999:

        cdef:
            double nhyd, rate_val, power_density = 0.0
            Species hyd_species
            _TRPRateCacheEntry *entry
            _TRPRateCacheEntry *e0
            _TRPRateCacheEntry *e1
            uint64_t base

        if ni <= 0.0 and ni_upper <= 0.0:
            return 0.0

        entry = self._last_entry
        if entry == NULL or entry.flags == 0 or entry.ne != ne or entry.te != te:
            base = (_hash_ne_te(ne, te) & TRP_CACHE_MASK) << 1
            e0 = &self._rate_table[base]
            e1 = &self._rate_table[base + 1]
            if e0.flags != 0 and e0.ne == ne and e0.te == te:
                entry = e0
            elif e1.flags != 0 and e1.ne == ne and e1.te == te:
                entry = e1
            else:
                self._last_entry = NULL
                if e0.flags == 0:
                    entry = e0
                elif e1.flags == 0:
                    entry = e1
                else:
                    e1[0] = e0[0]
                    entry = e0
                entry.ne = ne
                entry.te = te
                entry.flags = 0

        if self._plt_rate is not None and ni > 0.0:
            if (entry.flags & TRP_FLAG_PLT) == 0:
                rate_val = self._plt_rate.evaluate(ne, te)
                entry.plt_val = rate_val
                entry.flags |= TRP_FLAG_PLT
            power_density += entry.plt_val * ne * ni

        if ni_upper > 0.0:
            if self._prb_rate is not None:
                if (entry.flags & TRP_FLAG_PRB) == 0:
                    rate_val = self._prb_rate.evaluate(ne, te)
                    entry.prb_val = rate_val
                    entry.flags |= TRP_FLAG_PRB
                power_density += entry.prb_val * ne * ni_upper

            if self._prc_rate is not None:
                if not nhyd_evaluated_ptr[0]:
                    nhyd = 0.0
                    for hyd_species in self._hydrogen_species:
                        nhyd += hyd_species.distribution.density(x, y, z)
                    nhyd_ptr[0] = nhyd
                    nhyd_evaluated_ptr[0] = True
                else:
                    nhyd = nhyd_ptr[0]

                if nhyd > 0.0:
                    if (entry.flags & TRP_FLAG_PRC) == 0:
                        rate_val = self._prc_rate.evaluate(ne, te)
                        entry.prc_val = rate_val
                        entry.flags |= TRP_FLAG_PRC
                    power_density += entry.prc_val * nhyd * ni_upper

        if entry.flags != 0:
            self._last_entry = entry

        return power_density

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.cdivision(True)
    cdef double _power_density_with_densities_rz(self, double r, double z, double ne, double te, double ni, double ni_upper, double *nhyd_ptr, bint *nhyd_evaluated_ptr) except? -1e999:

        cdef:
            double nhyd, rate_val, power_density = 0.0
            Function2D hyd_f2d
            _TRPRateCacheEntry *entry
            _TRPRateCacheEntry *e0
            _TRPRateCacheEntry *e1
            uint64_t base

        if ni <= 0.0 and ni_upper <= 0.0:
            return 0.0

        entry = self._last_entry
        if entry == NULL or entry.flags == 0 or entry.ne != ne or entry.te != te:
            base = (_hash_ne_te(ne, te) & TRP_CACHE_MASK) << 1
            e0 = &self._rate_table[base]
            e1 = &self._rate_table[base + 1]
            if e0.flags != 0 and e0.ne == ne and e0.te == te:
                entry = e0
            elif e1.flags != 0 and e1.ne == ne and e1.te == te:
                entry = e1
            else:
                self._last_entry = NULL
                if e0.flags == 0:
                    entry = e0
                elif e1.flags == 0:
                    entry = e1
                else:
                    e1[0] = e0[0]
                    entry = e0
                entry.ne = ne
                entry.te = te
                entry.flags = 0

        if self._plt_rate is not None and ni > 0.0:
            if (entry.flags & TRP_FLAG_PLT) == 0:
                rate_val = self._plt_rate.evaluate(ne, te)
                entry.plt_val = rate_val
                entry.flags |= TRP_FLAG_PLT
            power_density += entry.plt_val * ne * ni

        if ni_upper > 0.0:
            if self._prb_rate is not None:
                if (entry.flags & TRP_FLAG_PRB) == 0:
                    rate_val = self._prb_rate.evaluate(ne, te)
                    entry.prb_val = rate_val
                    entry.flags |= TRP_FLAG_PRB
                power_density += entry.prb_val * ne * ni_upper

            if self._prc_rate is not None:
                if not nhyd_evaluated_ptr[0]:
                    nhyd = 0.0
                    for hyd_f2d in self._hydrogen_f2ds:
                        nhyd += hyd_f2d.evaluate(r, z)
                    nhyd_ptr[0] = nhyd
                    nhyd_evaluated_ptr[0] = True
                else:
                    nhyd = nhyd_ptr[0]

                if nhyd > 0.0:
                    if (entry.flags & TRP_FLAG_PRC) == 0:
                        rate_val = self._prc_rate.evaluate(ne, te)
                        entry.prc_val = rate_val
                        entry.flags |= TRP_FLAG_PRC
                    power_density += entry.prc_val * nhyd * ni_upper

        if entry.flags != 0:
            self._last_entry = entry

        return power_density

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.cdivision(True)
    cdef double _power_density_at(self, double x, double y, double z, double ne, double te, double *nhyd_ptr, bint *nhyd_evaluated_ptr) except? -1e999:

        cdef double ni, ni_upper

        if self._line_rad_density_func is not None:
            ni = self._line_rad_density_func.evaluate(x, y, z)
        else:
            ni = self._line_rad_dist.density(x, y, z)

        if self._recom_density_func is not None:
            ni_upper = self._recom_density_func.evaluate(x, y, z)
        else:
            ni_upper = self._recom_dist.density(x, y, z)

        return self._power_density_with_densities(x, y, z, ne, te, ni, ni_upper, nhyd_ptr, nhyd_evaluated_ptr)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.cdivision(True)
    cpdef Spectrum emission(self, Point3D point, Vector3D direction, Spectrum spectrum):

        cdef:
            int i
            double px = point.x
            double py = point.y
            double pz = point.z
            double ne, nhyd = 0.0, te
            bint nhyd_evaluated = False
            double power_density, radiance

        # cache data on first run
        if not self._cache_loaded:
            self._populate_cache()

        ne = self._electron_distribution.density(px, py, pz)
        if ne <= 0.0:
            return spectrum

        te = self._electron_distribution.effective_temperature(px, py, pz)
        if te <= 0.0:
            return spectrum

        power_density = self._power_density_at(px, py, pz, ne, te, &nhyd, &nhyd_evaluated)
        if power_density <= 0.0:
            return spectrum

        radiance = RECIP_4_PI * power_density / (spectrum.max_wavelength - spectrum.min_wavelength)

        for i in range(spectrum.bins):
            spectrum.samples_mv[i] += radiance

        return spectrum

    cdef int _populate_cache(self) except -1:

        cdef:
            Species hyd_species
            Element hyd_isotope

        # sanity checks
        if self._plasma is None:
            raise RuntimeError("The emission model is not connected to a plasma object.")
        if self._atomic_data is None:
            raise RuntimeError("The emission model is not connected to an atomic data source.")

        self._electron_distribution = self._plasma.get_electron_distribution()

        # cache line radiation species and rate
        self._plt_rate = self._atomic_data.line_radiated_power_rate(self._element, self._charge)
        try:
            self._line_rad_species = self._plasma.get_composition().get(self._element, self._charge)
        except ValueError:
            raise RuntimeError("The plasma object does not contain the required ion species for calculating"
                               "total line radiaton, (element={}, ionisation={})."
                               "".format(self._element.symbol, self._charge))
        self._line_rad_dist = self._line_rad_species.distribution
        if type(self._line_rad_dist) is Maxwellian:
            self._line_rad_density_func = (<Maxwellian> self._line_rad_dist)._density
            if type(self._line_rad_density_func) is AxisymmetricMapper:
                self._line_rad_f2d = (<AxisymmetricMapper> self._line_rad_density_func).function2d
            else:
                self._line_rad_f2d = None
        else:
            self._line_rad_density_func = None
            self._line_rad_f2d = None

        # cache recombination species and radiation rate
        self._prb_rate = self._atomic_data.continuum_radiated_power_rate(self._element, self._charge+1)
        try:
            self._recom_species = self._plasma.get_composition().get(self._element, self._charge+1)
        except ValueError:
            raise RuntimeError("The plasma object does not contain the required ion species for calculating"
                               "recombination/continuum emission, (element={}, ionisation={})."
                               "".format(self._element.symbol, self._charge+1))
        self._recom_dist = self._recom_species.distribution
        if type(self._recom_dist) is Maxwellian:
            self._recom_density_func = (<Maxwellian> self._recom_dist)._density
            if type(self._recom_density_func) is AxisymmetricMapper:
                self._recom_f2d = (<AxisymmetricMapper> self._recom_density_func).function2d
            else:
                self._recom_f2d = None
        else:
            self._recom_density_func = None
            self._recom_f2d = None

        # cache hydrogen species and CX radiation rate
        self._prc_rate = self._atomic_data.cx_radiated_power_rate(self._element, self._charge+1)

        self._hydrogen_species = []
        self._hydrogen_f2ds = []
        for hyd_isotope in (hydrogen, deuterium, tritium):
            try:
                hyd_species = self._plasma.get_composition().get(hyd_isotope, 0)
            except ValueError:
                pass
            else:
                self._hydrogen_species.append(hyd_species)
                if self._hydrogen_f2ds is not None:
                    if type(hyd_species.distribution) is Maxwellian and type((<Maxwellian> hyd_species.distribution)._density) is AxisymmetricMapper:
                        self._hydrogen_f2ds.append((<AxisymmetricMapper> (<Maxwellian> hyd_species.distribution)._density).function2d)
                    else:
                        self._hydrogen_f2ds = None

        if self._rate_table == NULL:
            self._rate_table = <_TRPRateCacheEntry *> PyMem_Malloc(sizeof(_TRPRateCacheEntry) * TRP_CACHE_ENTRIES)
            if self._rate_table == NULL:
                raise MemoryError()
        memset(self._rate_table, 0, sizeof(_TRPRateCacheEntry) * TRP_CACHE_ENTRIES)
        self._last_entry = NULL

        self._cache_loaded = True

    def _change(self):

        # clear cache to force regeneration on first use
        self._cache_loaded = False
        self._electron_distribution = None
        self._line_rad_species = None
        self._recom_species = None
        self._line_rad_dist = None
        self._recom_dist = None
        self._line_rad_density_func = None
        self._recom_density_func = None
        self._line_rad_f2d = None
        self._recom_f2d = None
        self._hydrogen_species = None
        self._hydrogen_f2ds = None
        self._plt_rate = None
        self._prb_rate = None
        self._prc_rate = None
        self._last_entry = NULL
        if self._rate_table != NULL:
            memset(self._rate_table, 0, sizeof(_TRPRateCacheEntry) * TRP_CACHE_ENTRIES)
