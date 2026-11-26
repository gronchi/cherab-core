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

from raysect.optical cimport Spectrum, Point3D, Vector3D
from cherab.core cimport Plasma, AtomicData
from cherab.core.model.lineshape cimport doppler_shift, thermal_broadening, GaussianLine
from cherab.core.utility.constants cimport RECIP_4_PI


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

        if ne == self._cached_ne and te == self._cached_te:
            pec = self._cached_pec
        else:
            pec = self._rates.evaluate(ne, te)
            self._cached_ne = ne
            self._cached_te = te
            self._cached_pec = pec

        # add emission line to spectrum
        radiance = RECIP_4_PI * pec * ne * ni
        return self._lineshape.add_line(radiance, point, direction, spectrum)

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
        self._cached_ne = -1.0
        self._cached_te = -1.0
        self._cached_pec = 0.0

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
        self._cached_ne = -1.0
        self._cached_te = -1.0
        self._cached_pec = 0.0
