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


from cherab.core.atomic.elements cimport Element
from cherab.core.atomic.rates cimport LineRadiationPower, ContinuumPower, CXRadiationPower
from cherab.core.distribution cimport DistributionFunction
from cherab.core.plasma cimport PlasmaModel
from cherab.core.species cimport Species


cdef class TotalRadiatedPower(PlasmaModel):

    cdef:
        bint _cache_loaded
        Element _element
        int _charge
        Species _line_rad_species, _recom_species
        DistributionFunction _electron_distribution, _line_rad_dist, _recom_dist
        list _hydrogen_species
        LineRadiationPower _plt_rate
        ContinuumPower _prb_rate
        CXRadiationPower _prc_rate
        double _cached_ne, _cached_te
        double _cached_plt_val, _cached_prb_val, _cached_prc_val
        bint _has_plt, _has_prb, _has_prc

    cdef int _populate_cache(self) except -1
    cdef double _power_density_at(self, double x, double y, double z, double ne, double te, double nhyd) except? -1e999
