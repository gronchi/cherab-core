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

cimport numpy as np
from raysect.optical cimport World, Primitive, Ray, Spectrum, SpectralFunction, Point3D, Vector3D, AffineMatrix3D
from raysect.optical.material.emitter cimport InhomogeneousVolumeEmitter
from raysect.core.math.function.float.function2d.interpolate.common cimport MeshKDTree2D

from cherab.core.plasma cimport Plasma
from cherab.core.atomic cimport AtomicData
from cherab.core.distribution cimport DistributionFunction
from cherab.core.math cimport Function2D, Function3D


cdef class PlasmaMaterial(InhomogeneousVolumeEmitter):

    cdef:
        Plasma _plasma
        AtomicData _atomic_data
        AffineMatrix3D _local_to_plasma
        list _models
        bint _all_total_radiated_power
        bint _all_require_ne
        bint _cache_loaded
        bint _models_warmed
        DistributionFunction _electron_distribution
        Function3D _ne_func, _te_func
        Function2D _ne_f2d, _te_f2d
        MeshKDTree2D _shared_kdtree
        bint _kdtree_zero_outside
        bint _kdtree_piecewise_constant
        np.ndarray _cell_map
        np.int32_t[::1] _cell_map_mv
        Point3D _point
        Vector3D _direction
        bint _dir_cache_valid
        double _cached_dir_x, _cached_dir_y, _cached_dir_z

    cdef object __weakref__
    cdef int _populate_cache(self) except -1

