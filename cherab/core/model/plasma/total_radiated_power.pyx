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


from raysect.optical cimport Spectrum, Point3D, Vector3D
from cherab.core cimport Plasma, AtomicData
from cherab.core.utility.constants cimport RECIP_4_PI
from cherab.core.atomic.elements import hydrogen, deuterium, tritium
cimport cython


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
    cdef double _power_density_at(self, double x, double y, double z, double ne, double te, double nhyd) except? -1e999:

        cdef:
            double ni, ni_upper, power_density = 0.0

        ni = self._line_rad_dist.density(x, y, z)
        ni_upper = self._recom_dist.density(x, y, z)
        if ni <= 0.0 and ni_upper <= 0.0:
            return 0.0

        if ne != self._cached_ne or te != self._cached_te:
            self._cached_ne = ne
            self._cached_te = te
            if self._has_plt:
                self._cached_plt_val = self._plt_rate.evaluate(ne, te)
            if self._has_prb:
                self._cached_prb_val = self._prb_rate.evaluate(ne, te)
            if self._has_prc:
                self._cached_prc_val = self._prc_rate.evaluate(ne, te)

        if self._has_plt and ni > 0.0:
            power_density += self._cached_plt_val * ne * ni

        if ni_upper > 0.0:
            if self._has_prb:
                power_density += self._cached_prb_val * ne * ni_upper
            if self._has_prc and nhyd > 0.0:
                power_density += self._cached_prc_val * nhyd * ni_upper

        return power_density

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
            double ne, nhyd, te
            double power_density, radiance
            Species hyd_species

        # cache data on first run
        if not self._cache_loaded:
            self._populate_cache()

        ne = self._electron_distribution.density(px, py, pz)
        if ne <= 0.0:
            return spectrum

        te = self._electron_distribution.effective_temperature(px, py, pz)
        if te <= 0.0:
            return spectrum

        nhyd = 0.0
        if self._has_prc:
            for hyd_species in self._hydrogen_species:
                nhyd += hyd_species.distribution.density(px, py, pz)

        power_density = self._power_density_at(px, py, pz, ne, te, nhyd)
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

        # cache recombination species and radiation rate
        self._prb_rate = self._atomic_data.continuum_radiated_power_rate(self._element, self._charge+1)
        try:
            self._recom_species = self._plasma.get_composition().get(self._element, self._charge+1)
        except ValueError:
            raise RuntimeError("The plasma object does not contain the required ion species for calculating"
                               "recombination/continuum emission, (element={}, ionisation={})."
                               "".format(self._element.symbol, self._charge+1))
        self._recom_dist = self._recom_species.distribution

        # cache hydrogen species and CX radiation rate
        self._prc_rate = self._atomic_data.cx_radiated_power_rate(self._element, self._charge+1)

        self._hydrogen_species = []
        for hyd_isotope in (hydrogen, deuterium, tritium):
            try:
                hyd_species = self._plasma.get_composition().get(hyd_isotope, 0)
            except ValueError:
                pass
            else:
                self._hydrogen_species.append(hyd_species)

        self._has_plt = self._plt_rate is not None
        self._has_prb = self._prb_rate is not None
        self._has_prc = (self._prc_rate is not None) and (len(self._hydrogen_species) > 0)
        self._cached_ne = -1.0
        self._cached_te = -1.0
        self._cached_plt_val = 0.0
        self._cached_prb_val = 0.0
        self._cached_prc_val = 0.0

        self._cache_loaded = True

    def _change(self):

        # clear cache to force regeneration on first use
        self._cache_loaded = False
        self._electron_distribution = None
        self._line_rad_species = None
        self._recom_species = None
        self._line_rad_dist = None
        self._recom_dist = None
        self._hydrogen_species = None
        self._plt_rate = None
        self._prb_rate = None
        self._prc_rate = None
        self._has_plt = False
        self._has_prb = False
        self._has_prc = False
        self._cached_ne = -1.0
        self._cached_te = -1.0
