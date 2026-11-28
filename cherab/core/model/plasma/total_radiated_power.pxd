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
from cherab.core.math cimport Function2D, Function3D
from cherab.core.plasma cimport PlasmaModel
from cherab.core.species cimport Species


cdef struct _TRPRateCacheEntry:
    double ne
    double te
    double plt_val
    double prb_val
    double prc_val
    unsigned char flags


cdef class TotalRadiatedPower(PlasmaModel):

    cdef:
        bint _cache_loaded
        Element _element
        int _charge
        Species _line_rad_species, _recom_species
        DistributionFunction _electron_distribution, _line_rad_dist, _recom_dist
        Function3D _line_rad_density_func, _recom_density_func
        Function2D _line_rad_f2d, _recom_f2d
        list _hydrogen_species
        list _hydrogen_f2ds
        LineRadiationPower _plt_rate
        ContinuumPower _prb_rate
        CXRadiationPower _prc_rate
        _TRPRateCacheEntry *_rate_table
        _TRPRateCacheEntry *_last_entry

    cdef int _populate_cache(self) except -1
    cdef double _power_density_at(self, double x, double y, double z, double ne, double te, double *nhyd_ptr, bint *nhyd_evaluated_ptr) except? -1e999
    cdef double _power_density_with_densities(self, double x, double y, double z, double ne, double te, double ni, double ni_upper, double *nhyd_ptr, bint *nhyd_evaluated_ptr) except? -1e999
    cdef double _power_density_with_densities_rz(self, double r, double z, double ne, double te, double ni, double ni_upper, double *nhyd_ptr, bint *nhyd_evaluated_ptr) except? -1e999
