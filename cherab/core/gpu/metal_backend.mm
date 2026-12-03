#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

// Must match plasma_trace.metal byte-for-byte
struct GPUParams {
    simd_float4 cam_origin_sx;
    simd_float4 cam_right_sy;
    simd_float4 cam_up_delta;
    simd_float4 cam_fwd_sens;

    uint32_t nx;
    uint32_t ny;
    uint32_t spp;
    uint32_t sample_offset;

    uint32_t max_depth;
    uint32_t extinction_min_depth;
    float    extinction_prob;
    uint32_t n_channels;

    uint32_t output_mode;
    uint32_t obs_type;
    uint32_t seed;
    uint32_t pad_a;

    uint32_t has_plasma;
    uint32_t grid_dim;
    float    cyl_r_out;
    float    cyl_r_in;

    float    cyl_z_min;
    float    cyl_z_max;
    uint32_t bgrid_dim;
    uint32_t pad0;

    float    mesh_r_min;
    float    mesh_r_max;
    float    mesh_z_min;
    float    mesh_z_max;

    simd_float4 w2p_row0;
    simd_float4 w2p_row1;
    simd_float4 w2p_row2;
};

struct InstanceInfo {
    uint32_t    mesh_id;
    uint32_t    material_id;
    uint32_t    smoothing;
    uint32_t    has_vnormals;
    simd_float4 nmat_row0;
    simd_float4 nmat_row1;
    simd_float4 nmat_row2;
};

struct MeshInfo {
    uint32_t vertex_offset;
    uint32_t tri_offset;
    uint32_t vnorm_offset;
    uint32_t vnorm_tri_offset;
};

struct MaterialInfo {
    uint32_t type;
    float    roughness;
    uint32_t nk_offset;
    uint32_t pad;
};

struct alignas(16) ChordGeom {
    simd_float4 origin_rad;
    simd_float4 right_cos;
    simd_float4 up_type;
    simd_float4 fwd_sens;
};

struct SpectralParams {
    uint32_t cur_samples;
    uint32_t sample_offset;
    uint32_t bins;
    uint32_t n_chords;

    float    min_wavelength;
    float    max_wavelength;
    float    delta_wavelength;
    uint32_t seed;

    uint32_t max_depth;
    uint32_t extinction_min_depth;
    float    extinction_prob;
    uint32_t has_plasma;

    uint32_t n_lines;
    uint32_t has_continuum;
    uint32_t has_bfield;
    uint32_t grid_dim;

    float    cyl_r_out;
    float    cyl_z_min;
    float    cyl_z_max;
    uint32_t bgrid_dim;

    float    mesh_r_min;
    float    mesh_r_max;
    float    mesh_z_min;
    float    mesh_z_max;

    simd_float4 w2p_row0;
    simd_float4 w2p_row1;
    simd_float4 w2p_row2;

    uint32_t    n_beams;
    uint32_t    pad_b0;
    uint32_t    pad_b1;
    uint32_t    pad_b2;

    simd_float4 cam_origin_sx;
    simd_float4 cam_right_sy;
    simd_float4 cam_up_delta;
    simd_float4 cam_fwd_sens;
};

struct LineMeta {
    float    wavelength;
    uint32_t lineshape_type;
    uint32_t zeeman_pol;
    float    alpha;
};

struct OpticalParams {
    simd_float4 cam_origin_sx;
    simd_float4 cam_right_sy;
    simd_float4 cam_up_delta;
    simd_float4 cam_fwd_sens;

    uint32_t n_tasks;
    uint32_t cur_spp;
    uint32_t sample_offset;
    uint32_t max_depth;

    uint32_t extinction_min_depth;
    uint32_t importance_sampling;
    uint32_t n_imp_spheres;
    uint32_t seed;

    float    extinction_prob;
    float    important_path_weight;
    uint32_t slice_id;
    uint32_t pad0;
};

struct OpticalMaterialInfo {
    uint32_t type;
    uint32_t flags;
    float    p0;
    float    p1;
    float    p2;
    float    pad0;
    float    pad1;
    float    pad2;
};

struct alignas(16) OpticalHeroParams {
    simd_float4 cam_origin_sx;
    simd_float4 cam_right_sy;
    simd_float4 cam_up_delta;
    simd_float4 cam_fwd_sens;

    uint32_t n_tasks;
    uint32_t cur_spp;
    uint32_t sample_offset;
    uint32_t max_depth;

    uint32_t extinction_min_depth;
    uint32_t importance_sampling;
    uint32_t n_imp_spheres;
    uint32_t seed;

    float    extinction_prob;
    float    important_path_weight;
    uint32_t n_bins;
    uint32_t pad0;

    simd_uint4 bin_offsets;
};

struct ImportanceSphere {
    simd_float4 center_rad;
    float       norm_weight;
    float       cdf;
    float       pad0;
    float       pad1;
};

struct ReduceSpectraParams {
    uint32_t cur_samples;
    uint32_t bins;
    uint32_t n_filters;
    uint32_t n_chords;
};

struct StokesParams {
    uint32_t cur_samples;
    uint32_t sample_offset;
    uint32_t bins;
    uint32_t nx;

    uint32_t ny;
    uint32_t max_depth;
    uint32_t has_plasma;
    uint32_t n_lines;

    float    min_wavelength;
    float    max_wavelength;
    float    delta_wavelength;
    uint32_t seed;

    uint32_t has_continuum;
    uint32_t has_bfield;
    uint32_t grid_dim;
    uint32_t bgrid_dim;

    float    cyl_r_out;
    float    cyl_z_min;
    float    cyl_z_max;
    float    mesh_r_min;

    float    mesh_r_max;
    float    mesh_z_min;
    float    mesh_z_max;
    float    obs_is_fibre;

    simd_float4 w2p_row0;
    simd_float4 w2p_row1;
    simd_float4 w2p_row2;

    simd_float4 obs_origin_a;
    simd_float4 obs_right_b;
    simd_float4 obs_up_c;
    simd_float4 obs_fwd_sens;

    simd_float4 det_ref_axis;
    simd_float4 det_m0;
    simd_float4 det_m1;
    simd_float4 det_m2;
    simd_float4 det_m3;
};

struct MetalSceneHandle {
    pid_t                        creator_pid = getpid();
    id<MTLDevice>                device = nil;
    id<MTLCommandQueue>          queue = nil;
    id<MTLComputePipelineState>  pso_pinhole_mono = nil;
    id<MTLComputePipelineState>  pso_pinhole_multi = nil;
    id<MTLComputePipelineState>  pso_obs0d_mono = nil;
    id<MTLComputePipelineState>  pso_obs0d_multi = nil;
    id<MTLComputePipelineState>  pso_obs0d_spectral = nil;
    id<MTLComputePipelineState>  pso_pinhole_spectral = nil;
    id<MTLComputePipelineState>  pso_reduce_spectra = nil;
    id<MTLComputePipelineState>  pso_reduce_spectra_filtered = nil;
    id<MTLComputePipelineState>  pso_pinhole_optical_mono = nil;
    id<MTLComputePipelineState>  pso_pinhole_optical_hero4 = nil;
    id<MTLComputePipelineState>  pso_obs0d_stokes = nil;
    id<MTLComputePipelineState>  pso_pinhole_stokes = nil;

    NSMutableArray<id<MTLAccelerationStructure>> *blasArray = nil;
    id<MTLAccelerationStructure> tlas = nil;

    id<MTLBuffer> buf_instances  = nil;
    id<MTLBuffer> buf_inst_tfs   = nil;
    id<MTLBuffer> buf_meshes     = nil;
    id<MTLBuffer> buf_verts_3d   = nil;
    id<MTLBuffer> buf_tris_3d    = nil;
    id<MTLBuffer> buf_vnorms_3d  = nil;
    id<MTLBuffer> buf_vnorm_tris = nil;
    id<MTLBuffer> buf_materials  = nil;
    id<MTLBuffer> buf_nk_table   = nil;

    std::vector<MaterialInfo> host_materials;

    id<MTLBuffer> buf_verts_2d    = nil;
    id<MTLBuffer> buf_tris_2d     = nil;
    id<MTLBuffer> buf_nbrs_2d     = nil;
    id<MTLBuffer> buf_tri_emiss   = nil;
    id<MTLBuffer> buf_grid_off    = nil;
    id<MTLBuffer> buf_grid_tris   = nil;
    id<MTLBuffer> buf_bedge_p01   = nil;
    id<MTLBuffer> buf_bedge_nc    = nil;
    id<MTLBuffer> buf_bedge_tri   = nil;
    id<MTLBuffer> buf_bgrid_off   = nil;
    id<MTLBuffer> buf_bgrid_edges = nil;

    // Persistent reusable scratch buffers (eliminates per-slice/per-chord allocations)
    id<MTLBuffer> scratch_coords       = nil;
    id<MTLBuffer> scratch_mean         = nil;
    id<MTLBuffer> scratch_var          = nil;
    id<MTLBuffer> scratch_rays         = nil;
    id<MTLBuffer> scratch_spectra      = nil; // GPU-private [chord_tile, max_batch, bins]
    id<MTLBuffer> scratch_filter_mat   = nil;
    id<MTLBuffer> scratch_filter_spans = nil;
    id<MTLBuffer> scratch_chords       = nil;

    // Phase 2 full-resolution spectral buffers
    id<MTLBuffer> buf_line_meta    = nil;
    id<MTLBuffer> buf_line_rad_sig = nil;
    id<MTLBuffer> buf_line_vel     = nil;
    id<MTLBuffer> buf_tri_bfield   = nil;
    id<MTLBuffer> buf_tri_cont     = nil;
    id<MTLBuffer> buf_tri_flags    = nil;
    id<MTLBuffer> buf_beam_blob    = nil;
    uint32_t      spec_n_lines     = 0;
    uint32_t      spec_has_cont    = 0;
    uint32_t      spec_has_bfield  = 0;
    uint32_t      spec_n_beams     = 0;

    // Phase 3 general optical / dispersive RGB buffers
    id<MTLBuffer> buf_opt_materials   = nil;
    id<MTLBuffer> buf_opt_mat_meta    = nil;
    id<MTLBuffer> buf_opt_spec_params = nil;
    id<MTLBuffer> buf_opt_xyz_weights = nil;
    id<MTLBuffer> buf_imp_spheres     = nil;
    uint32_t      n_imp_spheres       = 0;
    uint32_t      opt_spec_n_bins     = 0;

    uint32_t has_plasma  = 0;
    uint32_t grid_dim    = 1;
    uint32_t bgrid_dim   = 1;
    float    cyl_r_out   = 0.0f;
    float    cyl_r_in    = 0.0f;
    float    cyl_z_min   = 0.0f;
    float    cyl_z_max   = 0.0f;
    float    mesh_r_min  = 0.0f;
    float    mesh_r_max  = 0.0f;
    float    mesh_z_min  = 0.0f;
    float    mesh_z_max  = 0.0f;
    simd_float4 w2p_row0 = {1, 0, 0, 0};
    simd_float4 w2p_row1 = {0, 1, 0, 0};
    simd_float4 w2p_row2 = {0, 0, 1, 0};
};

static const char *kMetalSceneCapsuleName = "cherab.core.gpu.MetalScene";

static void metal_scene_destructor(PyObject *capsule) {
    auto *h = static_cast<MetalSceneHandle *>(
        PyCapsule_GetPointer(capsule, kMetalSceneCapsuleName)
    );
    // Never release Metal/Objective-C handles inherited across fork() in a child process.
    if (!h || h->creator_pid != getpid()) {
        return;
    }
    @autoreleasepool {
        delete h;
    }
}

static MetalSceneHandle *get_metal_scene_handle(PyObject *capsule) {
    auto *h = static_cast<MetalSceneHandle *>(
        PyCapsule_GetPointer(capsule, kMetalSceneCapsuleName)
    );
    if (!h) return nullptr;
    if (h->creator_pid != getpid()) {
        PyErr_SetString(
            PyExc_RuntimeError,
            "MetalScene handle was created in a parent process and cannot be used after fork()."
        );
        return nullptr;
    }
    return h;
}

static id<MTLBuffer> make_shared_buffer(id<MTLDevice> device, const void *data, size_t nbytes) {
    if (nbytes == 0 || data == nullptr) {
        uint32_t dummy[4] = {0, 0, 0, 0};
        return [device newBufferWithBytes:dummy length:16 options:MTLResourceStorageModeShared];
    }
    return [device newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> ensure_shared_buffer(id<MTLDevice> device, __strong id<MTLBuffer> &buf, size_t nbytes) {
    if (nbytes < 16) nbytes = 16;
    if (!buf || buf.length < nbytes) {
        buf = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    }
    return buf;
}

static id<MTLBuffer> ensure_private_buffer(id<MTLDevice> device, __strong id<MTLBuffer> &buf, size_t nbytes) {
    if (nbytes < 16) nbytes = 16;
    if (!buf || buf.length < nbytes) {
        buf = [device newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];
    }
    return buf;
}

static PyArrayObject *as_contig(PyObject *obj, int typenum) {
    return (PyArrayObject *)PyArray_FROM_OTF(obj, typenum, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
}

static id<MTLComputePipelineState> compile_pso(
    id<MTLDevice> device, id<MTLLibrary> lib, const char *fn_name, std::string &err_out
) {
    NSString *nsName = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:nsName];
    if (!fn) {
        err_out = std::string("Metal kernel '") + fn_name + "' not found.";
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        err_out = std::string("Metal PSO creation failed for '") + fn_name + "': ";
        if (err) err_out += [[err localizedDescription] UTF8String];
        return nil;
    }
    return pso;
}

static void bind_common_scene_buffers(
    id<MTLComputeCommandEncoder> enc,
    MetalSceneHandle *h,
    const GPUParams &params,
    id<MTLBuffer> buf_chan_scale
) {
    for (id<MTLAccelerationStructure> blas in h->blasArray) {
        [enc useResource:blas usage:MTLResourceUsageRead];
    }
    [enc setAccelerationStructure:h->tlas atBufferIndex:0];
    [enc setBytes:&params length:sizeof(GPUParams) atIndex:1];
    [enc setBuffer:h->buf_instances   offset:0 atIndex:2];
    [enc setBuffer:h->buf_meshes      offset:0 atIndex:3];
    [enc setBuffer:h->buf_verts_3d    offset:0 atIndex:4];
    [enc setBuffer:h->buf_tris_3d     offset:0 atIndex:5];
    [enc setBuffer:h->buf_vnorms_3d   offset:0 atIndex:6];
    [enc setBuffer:h->buf_vnorm_tris  offset:0 atIndex:7];
    [enc setBuffer:h->buf_materials   offset:0 atIndex:8];
    [enc setBuffer:h->buf_nk_table    offset:0 atIndex:9];
    [enc setBuffer:buf_chan_scale     offset:0 atIndex:10];
    [enc setBuffer:h->buf_verts_2d    offset:0 atIndex:11];
    [enc setBuffer:h->buf_tris_2d     offset:0 atIndex:12];
    [enc setBuffer:h->buf_nbrs_2d     offset:0 atIndex:13];
    [enc setBuffer:h->buf_tri_emiss   offset:0 atIndex:14];
    [enc setBuffer:h->buf_grid_off    offset:0 atIndex:15];
    [enc setBuffer:h->buf_grid_tris   offset:0 atIndex:16];
    [enc setBuffer:h->buf_bedge_p01   offset:0 atIndex:17];
    [enc setBuffer:h->buf_bedge_nc    offset:0 atIndex:18];
    [enc setBuffer:h->buf_bedge_tri   offset:0 atIndex:19];
    [enc setBuffer:h->buf_bgrid_off   offset:0 atIndex:20];
    [enc setBuffer:h->buf_bgrid_edges offset:0 atIndex:21];
}

static PyObject *py_is_available(PyObject *self, PyObject *args) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device && device.supportsRaytracing) {
            Py_RETURN_TRUE;
        }
        Py_RETURN_FALSE;
    }
}

static PyObject *py_device_info(PyObject *self, PyObject *args) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            Py_RETURN_NONE;
        }
        PyObject *d = PyDict_New();
        PyObject *name = PyUnicode_FromString([device.name UTF8String]);
        PyObject *rt = PyBool_FromLong(device.supportsRaytracing ? 1 : 0);
        PyObject *max_t = PyLong_FromUnsignedLong((unsigned long)device.maxThreadsPerThreadgroup.width);
        PyObject *unified = PyBool_FromLong(device.hasUnifiedMemory ? 1 : 0);
        PyDict_SetItemString(d, "name", name);
        PyDict_SetItemString(d, "supports_raytracing", rt);
        PyDict_SetItemString(d, "max_threads_per_group", max_t);
        PyDict_SetItemString(d, "unified_memory", unified);
        Py_DECREF(name); Py_DECREF(rt); Py_DECREF(max_t); Py_DECREF(unified);
        return d;
    }
}

static PyObject *py_build_scene(PyObject *self, PyObject *args) {
    const char *shader_src = nullptr;
    PyObject *mesh_list_obj = nullptr;
    PyObject *inst_transforms_obj = nullptr;
    PyObject *inst_nmats_obj = nullptr;
    PyObject *inst_meta_obj = nullptr;
    PyObject *mat_types_obj = nullptr;
    PyObject *mat_rough_obj = nullptr;
    PyObject *mat_nk_offsets_obj = nullptr;
    PyObject *nk_table_obj = nullptr;
    PyObject *plasma_dict = nullptr;

    if (!PyArg_ParseTuple(
            args, "sOOOOOOOOO",
            &shader_src,
            &mesh_list_obj,
            &inst_transforms_obj,
            &inst_nmats_obj,
            &inst_meta_obj,
            &mat_types_obj,
            &mat_rough_obj,
            &mat_nk_offsets_obj,
            &nk_table_obj,
            &plasma_dict)) {
        return nullptr;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.supportsRaytracing) {
            PyErr_SetString(PyExc_RuntimeError, "Metal ray tracing is not supported on this device.");
            return nullptr;
        }

        NSError *err = nil;
        NSString *nsSrc = [NSString stringWithUTF8String:shader_src];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [device newLibraryWithSource:nsSrc options:opts error:&err];
        if (!lib) {
            std::string msg = "Metal shader compilation failed: ";
            if (err) msg += [[err localizedDescription] UTF8String];
            PyErr_SetString(PyExc_RuntimeError, msg.c_str());
            return nullptr;
        }

        std::string pso_err;
        id<MTLComputePipelineState> pso_p_mono  = compile_pso(device, lib, "render_pinhole_power_mono", pso_err);
        id<MTLComputePipelineState> pso_p_multi = pso_p_mono  ? compile_pso(device, lib, "render_pinhole_power_multi", pso_err) : nil;
        id<MTLComputePipelineState> pso_0_mono  = pso_p_multi ? compile_pso(device, lib, "render_observer0d_mono", pso_err) : nil;
        id<MTLComputePipelineState> pso_0_multi = pso_0_mono  ? compile_pso(device, lib, "render_observer0d_multi", pso_err) : nil;
        if (!pso_0_multi) {
            PyErr_SetString(PyExc_RuntimeError, pso_err.c_str());
            return nullptr;
        }

        auto *h = new MetalSceneHandle();
        h->device = device;
        h->queue = [device newCommandQueue];
        h->pso_pinhole_mono  = pso_p_mono;
        h->pso_pinhole_multi = pso_p_multi;
        h->pso_obs0d_mono    = pso_0_mono;
        h->pso_obs0d_multi   = pso_0_multi;
        h->blasArray = [NSMutableArray array];

        // 1. Concatenate unique meshes and build one BLAS per unique mesh
        Py_ssize_t n_meshes = PyList_Size(mesh_list_obj);
        std::vector<MeshInfo> mesh_infos;
        mesh_infos.reserve((size_t)n_meshes);

        std::vector<float>    all_verts_3d;
        std::vector<uint32_t> all_tris_3d;
        std::vector<float>    all_vnorms_3d;
        std::vector<uint32_t> all_vnorm_tris;

        id<MTLCommandBuffer> buildCmd = [h->queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> accelEnc = [buildCmd accelerationStructureCommandEncoder];
        NSMutableArray<id<MTLBuffer>> *keepAlive = [NSMutableArray array];

        for (Py_ssize_t m = 0; m < n_meshes; ++m) {
            PyObject *tup = PyList_GetItem(mesh_list_obj, m);
            PyArrayObject *v_arr = as_contig(PyTuple_GetItem(tup, 0), NPY_FLOAT32);
            PyArrayObject *t_arr = as_contig(PyTuple_GetItem(tup, 1), NPY_UINT32);
            PyObject *vn_obj = PyTuple_GetItem(tup, 2);
            PyObject *vt_obj = PyTuple_GetItem(tup, 3);
            if (!v_arr || !t_arr) {
                Py_XDECREF(v_arr); Py_XDECREF(t_arr);
                delete h;
                return nullptr;
            }

            uint32_t nv = (uint32_t)PyArray_DIM(v_arr, 0);
            uint32_t nt = (uint32_t)PyArray_DIM(t_arr, 0);

            MeshInfo mi;
            mi.vertex_offset    = (uint32_t)(all_verts_3d.size() / 3);
            mi.tri_offset       = (uint32_t)(all_tris_3d.size() / 3);
            mi.vnorm_offset     = (uint32_t)(all_vnorms_3d.size() / 3);
            mi.vnorm_tri_offset = (uint32_t)(all_vnorm_tris.size() / 3);

            const float *vptr = (const float *)PyArray_DATA(v_arr);
            const uint32_t *tptr = (const uint32_t *)PyArray_DATA(t_arr);
            all_verts_3d.insert(all_verts_3d.end(), vptr, vptr + (size_t)nv * 3);
            all_tris_3d.insert(all_tris_3d.end(), tptr, tptr + (size_t)nt * 3);

            if (vn_obj != Py_None && vt_obj != Py_None) {
                PyArrayObject *vn_arr = as_contig(vn_obj, NPY_FLOAT32);
                PyArrayObject *vt_arr = as_contig(vt_obj, NPY_UINT32);
                uint32_t nvn = (uint32_t)PyArray_DIM(vn_arr, 0);
                uint32_t nvt = (uint32_t)PyArray_DIM(vt_arr, 0);
                const float *vnptr = (const float *)PyArray_DATA(vn_arr);
                const uint32_t *vtptr = (const uint32_t *)PyArray_DATA(vt_arr);
                all_vnorms_3d.insert(all_vnorms_3d.end(), vnptr, vnptr + (size_t)nvn * 3);
                all_vnorm_tris.insert(all_vnorm_tris.end(), vtptr, vtptr + (size_t)nvt * 3);
                Py_DECREF(vn_arr);
                Py_DECREF(vt_arr);
            }
            mesh_infos.push_back(mi);

            id<MTLBuffer> vbuf = make_shared_buffer(device, vptr, (size_t)nv * 3 * sizeof(float));
            id<MTLBuffer> ibuf = make_shared_buffer(device, tptr, (size_t)nt * 3 * sizeof(uint32_t));
            [keepAlive addObject:vbuf];
            [keepAlive addObject:ibuf];

            MTLAccelerationStructureTriangleGeometryDescriptor *geomDesc =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            geomDesc.vertexBuffer = vbuf;
            geomDesc.vertexStride = 3 * sizeof(float);
            geomDesc.indexBuffer  = ibuf;
            geomDesc.indexType    = MTLIndexTypeUInt32;
            geomDesc.triangleCount = nt;
            geomDesc.opaque = YES;

            MTLPrimitiveAccelerationStructureDescriptor *primDesc =
                [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            primDesc.geometryDescriptors = @[geomDesc];

            MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:primDesc];
            id<MTLAccelerationStructure> blas = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
            id<MTLBuffer> scratch = [device newBufferWithLength:sizes.buildScratchBufferSize options:MTLResourceStorageModePrivate];
            [keepAlive addObject:scratch];

            [accelEnc buildAccelerationStructure:blas descriptor:primDesc scratchBuffer:scratch scratchBufferOffset:0];
            [h->blasArray addObject:blas];

            Py_DECREF(v_arr);
            Py_DECREF(t_arr);
        }

        // End BLAS encoder so Metal inserts an implicit barrier before TLAS build
        [accelEnc endEncoding];

        // 2. Build Instance descriptors & TLAS
        PyArrayObject *tf_arr   = as_contig(inst_transforms_obj, NPY_FLOAT32);
        PyArrayObject *nmat_arr = as_contig(inst_nmats_obj, NPY_FLOAT32);
        PyArrayObject *meta_arr = as_contig(inst_meta_obj, NPY_UINT32);
        if (!tf_arr || !nmat_arr || !meta_arr) {
            Py_XDECREF(tf_arr); Py_XDECREF(nmat_arr); Py_XDECREF(meta_arr);
            delete h;
            return nullptr;
        }
        uint32_t n_inst = (uint32_t)PyArray_DIM(meta_arr, 0);
        const float    *tf_ptr   = (const float *)PyArray_DATA(tf_arr);
        const float    *nmat_ptr = (const float *)PyArray_DATA(nmat_arr);
        const uint32_t *meta_ptr = (const uint32_t *)PyArray_DATA(meta_arr);

        std::vector<MTLAccelerationStructureInstanceDescriptor> mtl_insts(n_inst);
        std::vector<InstanceInfo> inst_infos(n_inst);

        for (uint32_t i = 0; i < n_inst; ++i) {
            const float *m = tf_ptr + (size_t)i * 12;
            MTLPackedFloat4x3 mat4x3;
            mat4x3.columns[0] = MTLPackedFloat3Make(m[0], m[4], m[8]);
            mat4x3.columns[1] = MTLPackedFloat3Make(m[1], m[5], m[9]);
            mat4x3.columns[2] = MTLPackedFloat3Make(m[2], m[6], m[10]);
            mat4x3.columns[3] = MTLPackedFloat3Make(m[3], m[7], m[11]);

            uint32_t mesh_id = meta_ptr[i * 4 + 0];
            uint32_t mat_id  = meta_ptr[i * 4 + 1];
            uint32_t smooth  = meta_ptr[i * 4 + 2];
            uint32_t has_vn  = meta_ptr[i * 4 + 3];

            MTLAccelerationStructureInstanceDescriptor desc;
            memset(&desc, 0, sizeof(desc));
            desc.transformationMatrix = mat4x3;
            desc.options = MTLAccelerationStructureInstanceOptionOpaque;
            desc.mask = 0xFF;
            desc.intersectionFunctionTableOffset = 0;
            desc.accelerationStructureIndex = mesh_id;
            mtl_insts[i] = desc;

            const float *nm = nmat_ptr + (size_t)i * 9;
            InstanceInfo info;
            info.mesh_id      = mesh_id;
            info.material_id  = mat_id;
            info.smoothing    = smooth;
            info.has_vnormals = has_vn;
            info.nmat_row0    = simd_make_float4(nm[0], nm[1], nm[2], 0.0f);
            info.nmat_row1    = simd_make_float4(nm[3], nm[4], nm[5], 0.0f);
            info.nmat_row2    = simd_make_float4(nm[6], nm[7], nm[8], 0.0f);
            inst_infos[i] = info;
        }
        h->buf_inst_tfs = make_shared_buffer(device, tf_ptr, (size_t)n_inst * 12u * sizeof(float));
        Py_DECREF(tf_arr); Py_DECREF(nmat_arr); Py_DECREF(meta_arr);

        id<MTLBuffer> instDescBuf = make_shared_buffer(device, mtl_insts.data(), mtl_insts.size() * sizeof(MTLAccelerationStructureInstanceDescriptor));
        [keepAlive addObject:instDescBuf];

        MTLInstanceAccelerationStructureDescriptor *tlasDesc =
            [MTLInstanceAccelerationStructureDescriptor descriptor];
        tlasDesc.instancedAccelerationStructures = h->blasArray;
        tlasDesc.instanceCount = n_inst;
        tlasDesc.instanceDescriptorBuffer = instDescBuf;

        MTLAccelerationStructureSizes tlasSizes = [device accelerationStructureSizesWithDescriptor:tlasDesc];
        h->tlas = [device newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
        id<MTLBuffer> tlasScratch = [device newBufferWithLength:tlasSizes.buildScratchBufferSize options:MTLResourceStorageModePrivate];
        [keepAlive addObject:tlasScratch];

        id<MTLAccelerationStructureCommandEncoder> tlasEnc = [buildCmd accelerationStructureCommandEncoder];
        [tlasEnc buildAccelerationStructure:h->tlas descriptor:tlasDesc scratchBuffer:tlasScratch scratchBufferOffset:0];
        [tlasEnc endEncoding];
        [buildCmd commit];
        [buildCmd waitUntilCompleted];
        if (buildCmd.status != MTLCommandBufferStatusCompleted) {
            std::string msg = "Metal acceleration structure build failed";
            if (buildCmd.error) {
                msg += ": ";
                msg += [[buildCmd.error localizedDescription] UTF8String];
            }
            delete h;
            PyErr_SetString(PyExc_RuntimeError, msg.c_str());
            return nullptr;
        }

        h->buf_instances  = make_shared_buffer(device, inst_infos.data(), inst_infos.size() * sizeof(InstanceInfo));
        h->buf_meshes     = make_shared_buffer(device, mesh_infos.data(), mesh_infos.size() * sizeof(MeshInfo));
        h->buf_verts_3d   = make_shared_buffer(device, all_verts_3d.data(), all_verts_3d.size() * sizeof(float));
        h->buf_tris_3d    = make_shared_buffer(device, all_tris_3d.data(), all_tris_3d.size() * sizeof(uint32_t));
        h->buf_vnorms_3d  = make_shared_buffer(device, all_vnorms_3d.data(), all_vnorms_3d.size() * sizeof(float));
        h->buf_vnorm_tris = make_shared_buffer(device, all_vnorm_tris.data(), all_vnorm_tris.size() * sizeof(uint32_t));

        // 3. Upload Materials & NK table
        PyArrayObject *mt_arr  = as_contig(mat_types_obj, NPY_UINT32);
        PyArrayObject *mr_arr  = as_contig(mat_rough_obj, NPY_FLOAT32);
        PyArrayObject *mno_arr = as_contig(mat_nk_offsets_obj, NPY_UINT32);
        PyArrayObject *nk_arr  = as_contig(nk_table_obj, NPY_FLOAT32);
        if (!mt_arr || !mr_arr || !mno_arr || !nk_arr) {
            Py_XDECREF(mt_arr); Py_XDECREF(mr_arr); Py_XDECREF(mno_arr); Py_XDECREF(nk_arr);
            delete h;
            return nullptr;
        }
        uint32_t n_mats = (uint32_t)PyArray_DIM(mt_arr, 0);
        h->host_materials.resize(n_mats);
        const uint32_t *mt_p  = (const uint32_t *)PyArray_DATA(mt_arr);
        const float    *mr_p  = (const float *)PyArray_DATA(mr_arr);
        const uint32_t *mno_p = (const uint32_t *)PyArray_DATA(mno_arr);
        for (uint32_t i = 0; i < n_mats; ++i) {
            h->host_materials[i] = {mt_p[i], mr_p[i], mno_p[i], 0u};
        }
        h->buf_materials = make_shared_buffer(device, h->host_materials.data(), h->host_materials.size() * sizeof(MaterialInfo));
        h->buf_nk_table  = make_shared_buffer(device, PyArray_DATA(nk_arr), (size_t)PyArray_NBYTES(nk_arr));
        Py_DECREF(mt_arr); Py_DECREF(mr_arr); Py_DECREF(mno_arr); Py_DECREF(nk_arr);

        // 4. Upload Axisymmetric 2D Plasma Mesh (optional)
        if (plasma_dict != Py_None && PyDict_Check(plasma_dict)) {
            h->has_plasma = 1;
            PyArrayObject *v2  = as_contig(PyDict_GetItemString(plasma_dict, "verts_2d"), NPY_FLOAT32);
            PyArrayObject *t2  = as_contig(PyDict_GetItemString(plasma_dict, "tris_2d"), NPY_INT32);
            PyArrayObject *n2  = as_contig(PyDict_GetItemString(plasma_dict, "nbrs_2d"), NPY_INT32);
            PyArrayObject *em  = as_contig(PyDict_GetItemString(plasma_dict, "tri_emissivity"), NPY_FLOAT32);
            PyArrayObject *go  = as_contig(PyDict_GetItemString(plasma_dict, "grid_offsets"), NPY_UINT32);
            PyArrayObject *gt  = as_contig(PyDict_GetItemString(plasma_dict, "grid_tris"), NPY_INT32);
            PyArrayObject *bp  = as_contig(PyDict_GetItemString(plasma_dict, "bedge_p01"), NPY_FLOAT32);
            PyArrayObject *bn  = as_contig(PyDict_GetItemString(plasma_dict, "bedge_nc"), NPY_FLOAT32);
            PyArrayObject *bt  = as_contig(PyDict_GetItemString(plasma_dict, "bedge_tri"), NPY_INT32);
            PyArrayObject *bgo = as_contig(PyDict_GetItemString(plasma_dict, "bgrid_offsets"), NPY_UINT32);
            PyArrayObject *bge = as_contig(PyDict_GetItemString(plasma_dict, "bgrid_edges"), NPY_INT32);
            PyArrayObject *w2p = as_contig(PyDict_GetItemString(plasma_dict, "world_to_plasma"), NPY_FLOAT32);

            h->buf_verts_2d    = make_shared_buffer(device, PyArray_DATA(v2), (size_t)PyArray_NBYTES(v2));
            h->buf_tris_2d     = make_shared_buffer(device, PyArray_DATA(t2), (size_t)PyArray_NBYTES(t2));
            h->buf_nbrs_2d     = make_shared_buffer(device, PyArray_DATA(n2), (size_t)PyArray_NBYTES(n2));
            h->buf_tri_emiss   = make_shared_buffer(device, PyArray_DATA(em), (size_t)PyArray_NBYTES(em));
            h->buf_grid_off    = make_shared_buffer(device, PyArray_DATA(go), (size_t)PyArray_NBYTES(go));
            h->buf_grid_tris   = make_shared_buffer(device, PyArray_DATA(gt), (size_t)PyArray_NBYTES(gt));
            h->buf_bedge_p01   = make_shared_buffer(device, PyArray_DATA(bp), (size_t)PyArray_NBYTES(bp));
            h->buf_bedge_nc    = make_shared_buffer(device, PyArray_DATA(bn), (size_t)PyArray_NBYTES(bn));
            h->buf_bedge_tri   = make_shared_buffer(device, PyArray_DATA(bt), (size_t)PyArray_NBYTES(bt));
            h->buf_bgrid_off   = make_shared_buffer(device, PyArray_DATA(bgo), (size_t)PyArray_NBYTES(bgo));
            h->buf_bgrid_edges = make_shared_buffer(device, PyArray_DATA(bge), (size_t)PyArray_NBYTES(bge));

            const float *wp = (const float *)PyArray_DATA(w2p);
            h->w2p_row0 = simd_make_float4(wp[0], wp[1], wp[2], wp[3]);
            h->w2p_row1 = simd_make_float4(wp[4], wp[5], wp[6], wp[7]);
            h->w2p_row2 = simd_make_float4(wp[8], wp[9], wp[10], wp[11]);

            h->grid_dim   = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(plasma_dict, "grid_dim"));
            h->bgrid_dim  = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(plasma_dict, "bgrid_dim"));
            h->cyl_r_out  = (float)PyFloat_AsDouble(PyDict_GetItemString(plasma_dict, "cyl_r_out"));
            h->cyl_r_in   = (float)PyFloat_AsDouble(PyDict_GetItemString(plasma_dict, "cyl_r_in"));
            h->cyl_z_min  = (float)PyFloat_AsDouble(PyDict_GetItemString(plasma_dict, "cyl_z_min"));
            h->cyl_z_max  = (float)PyFloat_AsDouble(PyDict_GetItemString(plasma_dict, "cyl_z_max"));
            h->mesh_r_min = (float)PyFloat_AsDouble(PyDict_GetItemString(plasma_dict, "mesh_r_min"));
            h->mesh_r_max = (float)PyFloat_AsDouble(PyDict_GetItemString(plasma_dict, "mesh_r_max"));
            h->mesh_z_min = (float)PyFloat_AsDouble(PyDict_GetItemString(plasma_dict, "mesh_z_min"));
            h->mesh_z_max = (float)PyFloat_AsDouble(PyDict_GetItemString(plasma_dict, "mesh_z_max"));

            Py_DECREF(v2); Py_DECREF(t2); Py_DECREF(n2); Py_DECREF(em);
            Py_DECREF(go); Py_DECREF(gt); Py_DECREF(bp); Py_DECREF(bn);
            Py_DECREF(bt); Py_DECREF(bgo); Py_DECREF(bge); Py_DECREF(w2p);
        } else {
            h->has_plasma = 0;
            h->buf_verts_2d    = make_shared_buffer(device, nullptr, 0);
            h->buf_tris_2d     = make_shared_buffer(device, nullptr, 0);
            h->buf_nbrs_2d     = make_shared_buffer(device, nullptr, 0);
            h->buf_tri_emiss   = make_shared_buffer(device, nullptr, 0);
            h->buf_grid_off    = make_shared_buffer(device, nullptr, 0);
            h->buf_grid_tris   = make_shared_buffer(device, nullptr, 0);
            h->buf_bedge_p01   = make_shared_buffer(device, nullptr, 0);
            h->buf_bedge_nc    = make_shared_buffer(device, nullptr, 0);
            h->buf_bedge_tri   = make_shared_buffer(device, nullptr, 0);
            h->buf_bgrid_off   = make_shared_buffer(device, nullptr, 0);
            h->buf_bgrid_edges = make_shared_buffer(device, nullptr, 0);
        }

        return PyCapsule_New(h, kMetalSceneCapsuleName, metal_scene_destructor);
    }
}

static PyObject *py_update_channels(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *nk_offsets_obj = nullptr;
    PyObject *nk_table_obj = nullptr;
    PyObject *emiss_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &capsule, &nk_offsets_obj, &nk_table_obj, &emiss_obj)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h) return nullptr;

    @autoreleasepool {
        if (nk_offsets_obj != Py_None) {
            PyArrayObject *mno = as_contig(nk_offsets_obj, NPY_UINT32);
            if (!mno) return nullptr;
            uint32_t n_mats = (uint32_t)PyArray_DIM(mno, 0);
            const uint32_t *mno_p = (const uint32_t *)PyArray_DATA(mno);
            if (n_mats == h->host_materials.size()) {
                for (uint32_t i = 0; i < n_mats; ++i) {
                    h->host_materials[i].nk_offset = mno_p[i];
                }
                memcpy([h->buf_materials contents], h->host_materials.data(), n_mats * sizeof(MaterialInfo));
            }
            Py_DECREF(mno);
        }

        if (nk_table_obj != Py_None) {
            PyArrayObject *nk = as_contig(nk_table_obj, NPY_FLOAT32);
            if (!nk) return nullptr;
            size_t nbytes = (size_t)PyArray_NBYTES(nk);
            if (h->buf_nk_table && h->buf_nk_table.length >= nbytes && nbytes > 0) {
                memcpy([h->buf_nk_table contents], PyArray_DATA(nk), nbytes);
            } else {
                h->buf_nk_table = make_shared_buffer(h->device, PyArray_DATA(nk), nbytes);
            }
            Py_DECREF(nk);
        }

        if (emiss_obj != Py_None) {
            PyArrayObject *em = as_contig(emiss_obj, NPY_FLOAT32);
            if (!em) return nullptr;
            size_t nbytes = (size_t)PyArray_NBYTES(em);
            if (h->buf_tri_emiss && h->buf_tri_emiss.length >= nbytes && nbytes > 0) {
                memcpy([h->buf_tri_emiss contents], PyArray_DATA(em), nbytes);
            } else {
                h->buf_tri_emiss = make_shared_buffer(h->device, PyArray_DATA(em), nbytes);
            }
            Py_DECREF(em);
        }
    }
    Py_RETURN_NONE;
}

static void fill_scene_params(GPUParams &params, const MetalSceneHandle *h) {
    params.has_plasma  = h->has_plasma;
    params.grid_dim    = h->grid_dim;
    params.cyl_r_out   = h->cyl_r_out;
    params.cyl_r_in    = h->cyl_r_in;
    params.cyl_z_min   = h->cyl_z_min;
    params.cyl_z_max   = h->cyl_z_max;
    params.bgrid_dim   = h->bgrid_dim;
    params.pad0        = 0;
    params.mesh_r_min  = h->mesh_r_min;
    params.mesh_r_max  = h->mesh_r_max;
    params.mesh_z_min  = h->mesh_z_min;
    params.mesh_z_max  = h->mesh_z_max;
    params.w2p_row0    = h->w2p_row0;
    params.w2p_row1    = h->w2p_row1;
    params.w2p_row2    = h->w2p_row2;
}

static PyObject *py_render_pinhole_power(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *cam_dict = nullptr;
    PyObject *scale_obj = nullptr;
    uint32_t batch_spp = 32;

    if (!PyArg_ParseTuple(args, "OOO|I", &capsule, &cam_dict, &scale_obj, &batch_spp)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h) return nullptr;

    PyArrayObject *cs_arr = as_contig(scale_obj, NPY_FLOAT32);
    if (!cs_arr) return nullptr;

    @autoreleasepool {
        GPUParams params;
        memset(&params, 0, sizeof(params));

        PyArrayObject *c_orig = as_contig(PyDict_GetItemString(cam_dict, "origin"), NPY_FLOAT32);
        PyArrayObject *c_r    = as_contig(PyDict_GetItemString(cam_dict, "right"), NPY_FLOAT32);
        PyArrayObject *c_u    = as_contig(PyDict_GetItemString(cam_dict, "up"), NPY_FLOAT32);
        PyArrayObject *c_f    = as_contig(PyDict_GetItemString(cam_dict, "forward"), NPY_FLOAT32);

        const float *po = (const float *)PyArray_DATA(c_orig);
        const float *pr = (const float *)PyArray_DATA(c_r);
        const float *pu = (const float *)PyArray_DATA(c_u);
        const float *pf = (const float *)PyArray_DATA(c_f);

        float image_start_x = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_x"));
        float image_start_y = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_y"));
        float image_delta   = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_delta"));
        float sensitivity   = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "sensitivity"));

        params.cam_origin_sx = simd_make_float4(po[0], po[1], po[2], image_start_x);
        params.cam_right_sy  = simd_make_float4(pr[0], pr[1], pr[2], image_start_y);
        params.cam_up_delta  = simd_make_float4(pu[0], pu[1], pu[2], image_delta);
        params.cam_fwd_sens  = simd_make_float4(pf[0], pf[1], pf[2], sensitivity);

        Py_DECREF(c_orig); Py_DECREF(c_r); Py_DECREF(c_u); Py_DECREF(c_f);

        uint32_t nx        = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "nx"));
        uint32_t ny        = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "ny"));
        uint32_t total_spp = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "spp"));
        uint32_t n_ch      = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "n_channels"));
        uint32_t out_mode  = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "output_mode"));

        params.nx                   = nx;
        params.ny                   = ny;
        params.max_depth            = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "max_depth"));
        params.extinction_min_depth = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "extinction_min_depth"));
        params.extinction_prob      = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "extinction_prob"));
        params.n_channels           = n_ch;
        params.output_mode          = out_mode;
        params.obs_type             = 0u;
        params.seed                 = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "seed"));
        fill_scene_params(params, h);

        uint32_t n_out = (out_mode == 0u) ? 1u : n_ch;
        size_t n_pix = (size_t)nx * (size_t)ny;
        size_t n_vals = n_pix * (size_t)n_out;

        id<MTLBuffer> buf_scale = make_shared_buffer(h->device, PyArray_DATA(cs_arr), (size_t)PyArray_NBYTES(cs_arr));
        id<MTLBuffer> buf_sum   = [h->device newBufferWithLength:n_vals * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sum2  = [h->device newBufferWithLength:n_vals * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_rays  = [h->device newBufferWithLength:n_pix * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        Py_DECREF(cs_arr);

        PyArrayObject *out_mean = nullptr;
        PyArrayObject *out_var  = nullptr;
        if (n_out == 1u) {
            npy_intp dims2[2] = {(npy_intp)nx, (npy_intp)ny};
            out_mean = (PyArrayObject *)PyArray_ZEROS(2, dims2, NPY_FLOAT64, 0);
            out_var  = (PyArrayObject *)PyArray_ZEROS(2, dims2, NPY_FLOAT64, 0);
        } else {
            npy_intp dims3[3] = {(npy_intp)nx, (npy_intp)ny, (npy_intp)n_out};
            out_mean = (PyArrayObject *)PyArray_ZEROS(3, dims3, NPY_FLOAT64, 0);
            out_var  = (PyArrayObject *)PyArray_ZEROS(3, dims3, NPY_FLOAT64, 0);
        }
        double *mean_ptr = (double *)PyArray_DATA(out_mean);
        double *var_ptr  = (double *)PyArray_DATA(out_var);

        id<MTLComputePipelineState> active_pso = (n_ch == 1u) ? h->pso_pinhole_mono : h->pso_pinhole_multi;
        NSUInteger max_tg = active_pso.maxTotalThreadsPerThreadgroup;
        NSUInteger tg_w = 8, tg_h = 8;
        while (tg_w * tg_h > max_tg && tg_h > 1) tg_h /= 2;
        while (tg_w * tg_h > max_tg && tg_w > 1) tg_w /= 2;
        MTLSize tgSize = MTLSizeMake(tg_w, tg_h, 1);
        MTLSize gridSize = MTLSizeMake(nx, ny, 1);

        uint64_t total_rays = 0;
        uint32_t done_spp = 0;
        if (batch_spp == 0) batch_spp = 32;

        while (done_spp < total_spp) {
            uint32_t cur_spp = total_spp - done_spp;
            if (cur_spp > batch_spp) cur_spp = batch_spp;

            params.spp = cur_spp;
            params.sample_offset = done_spp;

            id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:active_pso];
            bind_common_scene_buffers(enc, h, params, buf_scale);
            [enc setBuffer:buf_sum  offset:0 atIndex:22];
            [enc setBuffer:buf_sum2 offset:0 atIndex:23];
            [enc setBuffer:buf_rays offset:0 atIndex:24];
            [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
            [enc endEncoding];

            Py_BEGIN_ALLOW_THREADS
            [cmd commit];
            [cmd waitUntilCompleted];
            Py_END_ALLOW_THREADS

            if (cmd.status != MTLCommandBufferStatusCompleted) {
                std::string msg = "Metal ray-tracing command buffer execution failed";
                if (cmd.error) {
                    msg += ": ";
                    msg += [[cmd.error localizedDescription] UTF8String];
                }
                Py_DECREF(out_mean); Py_DECREF(out_var);
                PyErr_SetString(PyExc_RuntimeError, msg.c_str());
                return nullptr;
            }

            const float *b_mean = (const float *)[buf_sum contents];
            const float *b_var  = (const float *)[buf_sum2 contents];
            const uint32_t *b_rays = (const uint32_t *)[buf_rays contents];

            for (size_t p = 0; p < n_pix; ++p) total_rays += (uint64_t)b_rays[p];

            if (done_spp == 0) {
                for (size_t i = 0; i < n_vals; ++i) {
                    mean_ptr[i] = (double)b_mean[i];
                    var_ptr[i]  = (double)b_var[i];
                }
            } else {
                double na = (double)done_spp;
                double nb = (double)cur_spp;
                double n_tot = na + nb;
                double inv_n = 1.0 / n_tot;
                double na_nb_over_n = (na * nb) * inv_n;
                double inv_nm1 = 1.0 / (n_tot - 1.0);
                double na_m1 = (done_spp > 1) ? (na - 1.0) : 0.0;
                double nb_m1 = (cur_spp > 1) ? (nb - 1.0) : 0.0;

                for (size_t i = 0; i < n_vals; ++i) {
                    double ma = mean_ptr[i];
                    double mb = (double)b_mean[i];
                    double delta = mb - ma;
                    mean_ptr[i] = ma + delta * (nb * inv_n);
                    double m2 = var_ptr[i] * na_m1 + (double)b_var[i] * nb_m1 + delta * delta * na_nb_over_n;
                    var_ptr[i] = m2 * inv_nm1;
                }
            }

            done_spp += cur_spp;
        }

        PyObject *rays_py = PyLong_FromUnsignedLongLong((unsigned long long)total_rays);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }
}

static PyObject *py_render_observer0d(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *obs_dict = nullptr;
    PyObject *scale_obj = nullptr;
    uint32_t batch_samples = 32768;

    if (!PyArg_ParseTuple(args, "OOO|I", &capsule, &obs_dict, &scale_obj, &batch_samples)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h) return nullptr;

    PyArrayObject *cs_arr = as_contig(scale_obj, NPY_FLOAT32);
    if (!cs_arr) return nullptr;

    @autoreleasepool {
        GPUParams params;
        memset(&params, 0, sizeof(params));

        PyArrayObject *c_orig = as_contig(PyDict_GetItemString(obs_dict, "origin"), NPY_FLOAT32);
        PyArrayObject *c_r    = as_contig(PyDict_GetItemString(obs_dict, "right"), NPY_FLOAT32);
        PyArrayObject *c_u    = as_contig(PyDict_GetItemString(obs_dict, "up"), NPY_FLOAT32);
        PyArrayObject *c_f    = as_contig(PyDict_GetItemString(obs_dict, "forward"), NPY_FLOAT32);

        const float *po = (const float *)PyArray_DATA(c_orig);
        const float *pr = (const float *)PyArray_DATA(c_r);
        const float *pu = (const float *)PyArray_DATA(c_u);
        const float *pf = (const float *)PyArray_DATA(c_f);

        float fibre_radius  = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "fibre_radius"));
        float fibre_cos_max = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "fibre_cos_max"));
        float sensitivity   = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "sensitivity"));

        params.cam_origin_sx = simd_make_float4(po[0], po[1], po[2], fibre_radius);
        params.cam_right_sy  = simd_make_float4(pr[0], pr[1], pr[2], fibre_cos_max);
        params.cam_up_delta  = simd_make_float4(pu[0], pu[1], pu[2], 0.0f);
        params.cam_fwd_sens  = simd_make_float4(pf[0], pf[1], pf[2], sensitivity);

        Py_DECREF(c_orig); Py_DECREF(c_r); Py_DECREF(c_u); Py_DECREF(c_f);

        uint32_t total_samples = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "total_samples"));
        uint32_t n_ch          = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "n_channels"));
        uint32_t out_mode      = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "output_mode"));
        uint32_t obs_type      = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "obs_type"));

        params.ny                   = 1u;
        params.spp                  = 1u;
        params.max_depth            = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "max_depth"));
        params.extinction_min_depth = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "extinction_min_depth"));
        params.extinction_prob      = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "extinction_prob"));
        params.n_channels           = n_ch;
        params.output_mode          = out_mode;
        params.obs_type             = obs_type;
        params.seed                 = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "seed"));
        fill_scene_params(params, h);

        uint32_t n_out = (out_mode == 0u) ? 1u : n_ch;
        if (batch_samples == 0) batch_samples = 32768;
        uint32_t max_batch = (total_samples < batch_samples) ? total_samples : batch_samples;

        id<MTLBuffer> buf_scale   = make_shared_buffer(h->device, PyArray_DATA(cs_arr), (size_t)PyArray_NBYTES(cs_arr));
        id<MTLBuffer> buf_samples = [h->device newBufferWithLength:(size_t)max_batch * (size_t)n_out * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_rays    = [h->device newBufferWithLength:(size_t)max_batch * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        Py_DECREF(cs_arr);

        id<MTLComputePipelineState> active_pso = (n_ch == 1u) ? h->pso_obs0d_mono : h->pso_obs0d_multi;
        NSUInteger tg_w = 64;
        if (tg_w > active_pso.maxTotalThreadsPerThreadgroup) {
            tg_w = active_pso.maxTotalThreadsPerThreadgroup;
        }
        MTLSize tgSize = MTLSizeMake(tg_w, 1, 1);

        std::vector<double> mean(n_out, 0.0);
        std::vector<double> m2(n_out, 0.0);
        uint64_t total_rays = 0;
        uint32_t done = 0;

        while (done < total_samples) {
            uint32_t cur = total_samples - done;
            if (cur > max_batch) cur = max_batch;

            params.nx = cur;
            params.sample_offset = done;

            id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:active_pso];
            bind_common_scene_buffers(enc, h, params, buf_scale);
            [enc setBuffer:buf_samples offset:0 atIndex:22];
            [enc setBuffer:buf_rays    offset:0 atIndex:23];
            [enc dispatchThreads:MTLSizeMake(cur, 1, 1) threadsPerThreadgroup:tgSize];
            [enc endEncoding];

            Py_BEGIN_ALLOW_THREADS
            [cmd commit];
            [cmd waitUntilCompleted];
            Py_END_ALLOW_THREADS

            if (cmd.status != MTLCommandBufferStatusCompleted) {
                std::string msg = "Metal 0D observer command buffer execution failed";
                if (cmd.error) {
                    msg += ": ";
                    msg += [[cmd.error localizedDescription] UTF8String];
                }
                PyErr_SetString(PyExc_RuntimeError, msg.c_str());
                return nullptr;
            }

            const float *s_ptr = (const float *)[buf_samples contents];
            const uint32_t *r_ptr = (const uint32_t *)[buf_rays contents];

            // Exact float64 Welford accumulation across all samples
            for (uint32_t i = 0; i < cur; ++i) {
                total_rays += (uint64_t)r_ptr[i];
                double n_f = (double)(done + i + 1u);
                const float *row = s_ptr + (size_t)i * (size_t)n_out;
                for (uint32_t c = 0; c < n_out; ++c) {
                    double x = (double)row[c];
                    double delta = x - mean[c];
                    mean[c] += delta / n_f;
                    m2[c] += delta * (x - mean[c]);
                }
            }
            done += cur;
        }

        npy_intp dim1[1] = {(npy_intp)n_out};
        PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(1, dim1, NPY_FLOAT64, 0);
        PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(1, dim1, NPY_FLOAT64, 0);
        double *mp = (double *)PyArray_DATA(out_mean);
        double *vp = (double *)PyArray_DATA(out_var);
        double inv_nm1 = (total_samples > 1u) ? (1.0 / (double)(total_samples - 1u)) : 0.0;
        for (uint32_t c = 0; c < n_out; ++c) {
            mp[c] = mean[c];
            vp[c] = m2[c] * inv_nm1;
        }

        PyObject *rays_py = PyLong_FromUnsignedLongLong((unsigned long long)total_rays);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }
}

static PyObject *py_upload_spectral_data(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    const char *spectral_shader_src = nullptr;
    PyObject *nk_offsets_obj = nullptr;
    PyObject *nk_table_obj = nullptr;
    PyObject *spec_dict = nullptr;
    PyObject *beam_dict = Py_None;

    if (!PyArg_ParseTuple(
            args, "OsOOO|O",
            &capsule, &spectral_shader_src, &nk_offsets_obj, &nk_table_obj, &spec_dict, &beam_dict)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h) return nullptr;

    @autoreleasepool {
        // Lazily compile spectral_trace.metal PSO on first spectral call
        if (!h->pso_obs0d_spectral) {
            NSError *err = nil;
            NSString *nsSrc = [NSString stringWithUTF8String:spectral_shader_src];
            MTLCompileOptions *opts = [MTLCompileOptions new];
            id<MTLLibrary> lib = [h->device newLibraryWithSource:nsSrc options:opts error:&err];
            if (!lib) {
                std::string msg = "Metal spectral shader compilation failed: ";
                if (err) msg += [[err localizedDescription] UTF8String];
                PyErr_SetString(PyExc_RuntimeError, msg.c_str());
                return nullptr;
            }
            std::string pso_err;
            h->pso_obs0d_spectral = compile_pso(h->device, lib, "render_observer0d_spectral", pso_err);
            if (!h->pso_obs0d_spectral) {
                PyErr_SetString(PyExc_RuntimeError, pso_err.c_str());
                return nullptr;
            }
            h->pso_pinhole_spectral = compile_pso(h->device, lib, "render_pinhole_spectral", pso_err);
            if (!h->pso_pinhole_spectral) {
                PyErr_SetString(PyExc_RuntimeError, pso_err.c_str());
                return nullptr;
            }
            h->pso_reduce_spectra = compile_pso(h->device, lib, "reduce_spectra_stats", pso_err);
            if (!h->pso_reduce_spectra) {
                PyErr_SetString(PyExc_RuntimeError, pso_err.c_str());
                return nullptr;
            }
            h->pso_reduce_spectra_filtered = compile_pso(h->device, lib, "reduce_spectra_filtered", pso_err);
            if (!h->pso_reduce_spectra_filtered) {
                PyErr_SetString(PyExc_RuntimeError, pso_err.c_str());
                return nullptr;
            }
        }

        // Update material NK offsets & full-resolution NK table
        if (nk_offsets_obj != Py_None) {
            PyArrayObject *mno = as_contig(nk_offsets_obj, NPY_UINT32);
            if (!mno) return nullptr;
            uint32_t n_mats = (uint32_t)PyArray_DIM(mno, 0);
            const uint32_t *mno_p = (const uint32_t *)PyArray_DATA(mno);
            if (n_mats == h->host_materials.size()) {
                for (uint32_t i = 0; i < n_mats; ++i) {
                    h->host_materials[i].nk_offset = mno_p[i];
                }
                memcpy([h->buf_materials contents], h->host_materials.data(), n_mats * sizeof(MaterialInfo));
            }
            Py_DECREF(mno);
        }
        if (nk_table_obj != Py_None) {
            PyArrayObject *nk = as_contig(nk_table_obj, NPY_FLOAT32);
            if (!nk) return nullptr;
            size_t nbytes = (size_t)PyArray_NBYTES(nk);
            if (h->buf_nk_table && h->buf_nk_table.length >= nbytes && nbytes > 0) {
                memcpy([h->buf_nk_table contents], PyArray_DATA(nk), nbytes);
            } else {
                h->buf_nk_table = make_shared_buffer(h->device, PyArray_DATA(nk), nbytes);
            }
            Py_DECREF(nk);
        }

        if (spec_dict != Py_None && PyDict_Check(spec_dict)) {
            uint32_t n_lines = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(spec_dict, "n_lines"));
            h->spec_n_lines    = n_lines;
            h->spec_has_cont   = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(spec_dict, "has_continuum"));
            h->spec_has_bfield = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(spec_dict, "has_bfield"));

            PyArrayObject *lwl   = as_contig(PyDict_GetItemString(spec_dict, "line_wavelengths"), NPY_FLOAT32);
            PyArrayObject *lt    = as_contig(PyDict_GetItemString(spec_dict, "line_types"), NPY_UINT32);
            PyArrayObject *lp    = as_contig(PyDict_GetItemString(spec_dict, "line_pols"), NPY_UINT32);
            PyArrayObject *la    = as_contig(PyDict_GetItemString(spec_dict, "line_alphas"), NPY_FLOAT32);
            PyArrayObject *lrs   = as_contig(PyDict_GetItemString(spec_dict, "line_rad_sigma"), NPY_FLOAT32);
            PyArrayObject *lv    = as_contig(PyDict_GetItemString(spec_dict, "line_vel"), NPY_FLOAT32);
            PyArrayObject *bf    = as_contig(PyDict_GetItemString(spec_dict, "tri_bfield"), NPY_FLOAT32);
            PyArrayObject *cont  = as_contig(PyDict_GetItemString(spec_dict, "tri_cont"), NPY_FLOAT32);
            PyArrayObject *tfl   = as_contig(PyDict_GetItemString(spec_dict, "tri_flags"), NPY_UINT8);

            size_t n_meta = (n_lines > 0) ? (size_t)n_lines : 1;
            std::vector<LineMeta> metas(n_meta);
            const float    *wl_p = (const float *)PyArray_DATA(lwl);
            const uint32_t *lt_p = (const uint32_t *)PyArray_DATA(lt);
            const uint32_t *lp_p = (const uint32_t *)PyArray_DATA(lp);
            const float    *la_p = (const float *)PyArray_DATA(la);
            for (size_t i = 0; i < n_meta; ++i) {
                metas[i] = {wl_p[i], lt_p[i], lp_p[i], la_p[i]};
            }

            h->buf_line_meta    = make_shared_buffer(h->device, metas.data(), metas.size() * sizeof(LineMeta));
            h->buf_line_rad_sig = make_shared_buffer(h->device, PyArray_DATA(lrs), (size_t)PyArray_NBYTES(lrs));
            h->buf_line_vel     = make_shared_buffer(h->device, PyArray_DATA(lv), (size_t)PyArray_NBYTES(lv));
            h->buf_tri_bfield   = make_shared_buffer(h->device, PyArray_DATA(bf), (size_t)PyArray_NBYTES(bf));
            h->buf_tri_cont     = make_shared_buffer(h->device, PyArray_DATA(cont), (size_t)PyArray_NBYTES(cont));
            h->buf_tri_flags    = make_shared_buffer(h->device, PyArray_DATA(tfl), (size_t)PyArray_NBYTES(tfl));

            Py_DECREF(lwl); Py_DECREF(lt); Py_DECREF(lp); Py_DECREF(la);
            Py_DECREF(lrs); Py_DECREF(lv); Py_DECREF(bf); Py_DECREF(cont); Py_DECREF(tfl);
        } else {
            h->spec_n_lines    = 0;
            h->spec_has_cont   = 0;
            h->spec_has_bfield = 0;
            h->buf_line_meta    = make_shared_buffer(h->device, nullptr, 0);
            h->buf_line_rad_sig = make_shared_buffer(h->device, nullptr, 0);
            h->buf_line_vel     = make_shared_buffer(h->device, nullptr, 0);
            h->buf_tri_bfield   = make_shared_buffer(h->device, nullptr, 0);
            h->buf_tri_cont     = make_shared_buffer(h->device, nullptr, 0);
            h->buf_tri_flags    = make_shared_buffer(h->device, nullptr, 0);
        }

        if (beam_dict != Py_None && PyDict_Check(beam_dict)) {
            uint32_t n_beams = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(beam_dict, "n_beams"));
            h->spec_n_beams = n_beams;
            PyArrayObject *bblob = as_contig(PyDict_GetItemString(beam_dict, "beam_blob"), NPY_FLOAT32);
            if (!bblob) return nullptr;
            h->buf_beam_blob = make_shared_buffer(h->device, PyArray_DATA(bblob), (size_t)PyArray_NBYTES(bblob));
            Py_DECREF(bblob);
        } else {
            h->spec_n_beams = 0;
            h->buf_beam_blob = make_shared_buffer(h->device, nullptr, 0);
        }
    }
    Py_RETURN_NONE;
}

static bool execute_spectral_chords(
    MetalSceneHandle *h,
    const std::vector<ChordGeom> &chords,
    PyObject *obs_dict,
    PyArrayObject *fmat_arr,
    uint32_t batch_samples,
    std::vector<double> &out_mean_all,
    std::vector<double> &out_var_all,
    std::vector<uint64_t> &out_rays_per_chord,
    uint32_t &n_out_ref,
    std::string &err_out
) {
    uint32_t n_chords = (uint32_t)chords.size();
    if (n_chords == 0u) {
        n_out_ref = 0u;
        return true;
    }

    bool use_filters = (fmat_arr != nullptr);
    uint32_t n_filters = use_filters ? (uint32_t)PyArray_DIM(fmat_arr, 0) : 0u;

    SpectralParams params;
    memset(&params, 0, sizeof(params));

    uint32_t total_samples = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "total_samples"));
    uint32_t bins          = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "bins"));

    params.bins                 = bins;
    params.min_wavelength       = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "min_wavelength"));
    params.max_wavelength       = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "max_wavelength"));
    params.delta_wavelength     = (params.max_wavelength - params.min_wavelength) / (float)bins;
    params.seed                 = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "seed"));
    params.max_depth            = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "max_depth"));
    params.extinction_min_depth = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "extinction_min_depth"));
    params.extinction_prob      = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "extinction_prob"));

    params.has_plasma    = h->has_plasma;
    params.n_lines       = h->spec_n_lines;
    params.has_continuum = h->spec_has_cont;
    params.has_bfield    = h->spec_has_bfield;
    params.grid_dim      = h->grid_dim;
    params.cyl_r_out     = h->cyl_r_out;
    params.cyl_z_min     = h->cyl_z_min;
    params.cyl_z_max     = h->cyl_z_max;
    params.bgrid_dim     = h->bgrid_dim;
    params.mesh_r_min    = h->mesh_r_min;
    params.mesh_r_max    = h->mesh_r_max;
    params.mesh_z_min    = h->mesh_z_min;
    params.mesh_z_max    = h->mesh_z_max;
    params.w2p_row0      = h->w2p_row0;
    params.w2p_row1      = h->w2p_row1;
    params.w2p_row2      = h->w2p_row2;
    params.n_beams       = h->spec_n_beams;

    uint32_t n_out = use_filters ? n_filters : bins;
    n_out_ref = n_out;
    out_mean_all.assign((size_t)n_chords * (size_t)n_out, 0.0);
    out_var_all.assign((size_t)n_chords * (size_t)n_out, 0.0);
    out_rays_per_chord.assign(n_chords, 0ull);

    // Precompute non-zero filter spans and upload float32 filter matrix once
    id<MTLBuffer> buf_fmat   = nil;
    id<MTLBuffer> buf_fspans = nil;
    if (use_filters) {
        const double *fmat_ptr = (const double *)PyArray_DATA(fmat_arr);
        size_t fmat_n = (size_t)n_filters * (size_t)bins;
        buf_fmat   = ensure_shared_buffer(h->device, h->scratch_filter_mat, fmat_n * sizeof(float));
        buf_fspans = ensure_shared_buffer(h->device, h->scratch_filter_spans, (size_t)n_filters * 2u * sizeof(uint32_t));
        float *fm_dst = (float *)[buf_fmat contents];
        uint32_t *fs_dst = (uint32_t *)[buf_fspans contents];
        for (uint32_t c = 0; c < n_filters; ++c) {
            uint32_t j0 = bins, j1 = 0;
            const double *row = fmat_ptr + (size_t)c * (size_t)bins;
            float *dst_row = fm_dst + (size_t)c * (size_t)bins;
            for (uint32_t j = 0; j < bins; ++j) {
                double v = row[j];
                dst_row[j] = (float)v;
                if (v != 0.0) {
                    if (j < j0) j0 = j;
                    if (j + 1 > j1) j1 = j + 1;
                }
            }
            fs_dst[c * 2u + 0u] = j0;
            fs_dst[c * 2u + 1u] = j1;
        }
    }

    // Keep GPU-private scratch_spectra <= 64 MB (16M floats) and threadgroups <= 16,384 per cmd
    constexpr uint32_t kMaxSpecFloats = 16777216u;
    constexpr uint32_t kMaxTGsPerCmd  = 16384u;
    uint32_t max_chords_by_mem = (bins > 0u) ? (kMaxSpecFloats / (bins * 32u)) : n_chords;
    if (max_chords_by_mem < 1u) max_chords_by_mem = 1u;
    uint32_t max_chord_tile = (n_chords < max_chords_by_mem) ? n_chords : max_chords_by_mem;
    if (max_chord_tile > kMaxTGsPerCmd) max_chord_tile = kMaxTGsPerCmd;

    uint32_t mem_sample_cap = (bins > 0u) ? (kMaxSpecFloats / (max_chord_tile * bins)) : 4096u;
    if (mem_sample_cap < 1u) mem_sample_cap = 1u;
    uint32_t tg_sample_cap = kMaxTGsPerCmd / max_chord_tile;
    if (tg_sample_cap < 1u) tg_sample_cap = 1u;
    uint32_t eff_batch = (batch_samples > 0u) ? batch_samples : 4096u;
    if (eff_batch > mem_sample_cap) eff_batch = mem_sample_cap;
    if (eff_batch > tg_sample_cap)  eff_batch = tg_sample_cap;
    uint32_t max_batch = (total_samples < eff_batch) ? total_samples : eff_batch;

    id<MTLBuffer> buf_chords     = ensure_shared_buffer(h->device, h->scratch_chords, (size_t)max_chord_tile * sizeof(ChordGeom));
    id<MTLBuffer> buf_spectra    = ensure_private_buffer(h->device, h->scratch_spectra, (size_t)max_chord_tile * (size_t)max_batch * (size_t)bins * sizeof(float));
    id<MTLBuffer> buf_rays       = ensure_shared_buffer(h->device, h->scratch_rays, (size_t)max_chord_tile * (size_t)max_batch * sizeof(uint32_t));
    id<MTLBuffer> buf_batch_mean = ensure_shared_buffer(h->device, h->scratch_mean, (size_t)max_chord_tile * (size_t)n_out * sizeof(float));
    id<MTLBuffer> buf_batch_m2   = ensure_shared_buffer(h->device, h->scratch_var,  (size_t)max_chord_tile * (size_t)n_out * sizeof(float));

    constexpr uint32_t kSharedSpecMaxBins = 4096u;
    size_t tg_bytes = (bins <= kSharedSpecMaxBins)
        ? (((size_t)bins * sizeof(float) + 15u) & ~((size_t)15u))
        : 16u;
    if (tg_bytes < 16u) tg_bytes = 16u;
    MTLSize tgSize    = MTLSizeMake(32, 1, 1);
    MTLSize redTgSize = MTLSizeMake(32, 8, 1);

    uint32_t base_seed = params.seed;
    double inv_nm1 = (total_samples > 1u) ? (1.0 / (double)(total_samples - 1u)) : 0.0;

    for (uint32_t c_off = 0; c_off < n_chords; c_off += max_chord_tile) {
        uint32_t cur_chords = n_chords - c_off;
        if (cur_chords > max_chord_tile) cur_chords = max_chord_tile;

        memcpy([buf_chords contents], chords.data() + c_off, (size_t)cur_chords * sizeof(ChordGeom));
        params.n_chords = cur_chords;
        params.seed     = base_seed ^ (c_off * 1664525u);

        std::vector<double> tile_mean((size_t)cur_chords * (size_t)n_out, 0.0);
        std::vector<double> tile_m2((size_t)cur_chords * (size_t)n_out, 0.0);

        MTLSize redGridUnfilt = MTLSizeMake((bins + 31u) / 32u, cur_chords, 1);
        MTLSize redGridFilt   = MTLSizeMake(n_filters > 0u ? n_filters : 1u, cur_chords, 1);

        uint32_t done = 0;
        while (done < total_samples) {
            uint32_t cur = total_samples - done;
            if (cur > max_batch) cur = max_batch;

            params.cur_samples   = cur;
            params.sample_offset = done;

            id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:h->pso_obs0d_spectral];

            for (id<MTLAccelerationStructure> blas in h->blasArray) {
                [enc useResource:blas usage:MTLResourceUsageRead];
            }
            [enc setAccelerationStructure:h->tlas atBufferIndex:0];
            [enc setBytes:&params length:sizeof(SpectralParams) atIndex:1];
            [enc setBuffer:h->buf_instances    offset:0 atIndex:2];
            [enc setBuffer:h->buf_meshes       offset:0 atIndex:3];
            [enc setBuffer:h->buf_verts_3d     offset:0 atIndex:4];
            [enc setBuffer:h->buf_tris_3d      offset:0 atIndex:5];
            [enc setBuffer:h->buf_vnorms_3d    offset:0 atIndex:6];
            [enc setBuffer:h->buf_vnorm_tris   offset:0 atIndex:7];
            [enc setBuffer:h->buf_materials    offset:0 atIndex:8];
            [enc setBuffer:h->buf_nk_table     offset:0 atIndex:9];
            [enc setBuffer:h->buf_verts_2d     offset:0 atIndex:10];
            [enc setBuffer:h->buf_tris_2d      offset:0 atIndex:11];
            [enc setBuffer:h->buf_nbrs_2d      offset:0 atIndex:12];
            [enc setBuffer:h->buf_grid_off     offset:0 atIndex:13];
            [enc setBuffer:h->buf_grid_tris    offset:0 atIndex:14];
            [enc setBuffer:h->buf_bedge_p01    offset:0 atIndex:15];
            [enc setBuffer:h->buf_bedge_nc     offset:0 atIndex:16];
            [enc setBuffer:h->buf_bedge_tri    offset:0 atIndex:17];
            [enc setBuffer:h->buf_bgrid_off    offset:0 atIndex:18];
            [enc setBuffer:h->buf_bgrid_edges  offset:0 atIndex:19];
            [enc setBuffer:h->buf_line_meta    offset:0 atIndex:20];
            [enc setBuffer:h->buf_line_rad_sig offset:0 atIndex:21];
            [enc setBuffer:h->buf_line_vel     offset:0 atIndex:22];
            [enc setBuffer:h->buf_tri_bfield   offset:0 atIndex:23];
            [enc setBuffer:h->buf_tri_cont     offset:0 atIndex:24];
            [enc setBuffer:buf_spectra         offset:0 atIndex:25];
            [enc setBuffer:buf_rays            offset:0 atIndex:26];
            [enc setBuffer:h->buf_tri_flags    offset:0 atIndex:27];
            [enc setBuffer:buf_chords          offset:0 atIndex:28];
            [enc setBuffer:h->buf_beam_blob    offset:0 atIndex:29];
            [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];

            [enc dispatchThreadgroups:MTLSizeMake(cur, cur_chords, 1) threadsPerThreadgroup:tgSize];
            [enc endEncoding];

            // Stage 2 (same command buffer, zero CPU round-trip): GPU Welford + Chan reduction
            ReduceSpectraParams rparams = {cur, bins, n_filters, cur_chords};
            id<MTLComputeCommandEncoder> enc_red = [cmd computeCommandEncoder];
            if (!use_filters) {
                [enc_red setComputePipelineState:h->pso_reduce_spectra];
                [enc_red setBytes:&rparams length:sizeof(ReduceSpectraParams) atIndex:0];
                [enc_red setBuffer:buf_spectra    offset:0 atIndex:1];
                [enc_red setBuffer:buf_batch_mean offset:0 atIndex:2];
                [enc_red setBuffer:buf_batch_m2   offset:0 atIndex:3];
                [enc_red dispatchThreadgroups:redGridUnfilt threadsPerThreadgroup:redTgSize];
            } else {
                [enc_red setComputePipelineState:h->pso_reduce_spectra_filtered];
                [enc_red setBytes:&rparams length:sizeof(ReduceSpectraParams) atIndex:0];
                [enc_red setBuffer:buf_spectra    offset:0 atIndex:1];
                [enc_red setBuffer:buf_fmat       offset:0 atIndex:2];
                [enc_red setBuffer:buf_fspans     offset:0 atIndex:3];
                [enc_red setBuffer:buf_batch_mean offset:0 atIndex:4];
                [enc_red setBuffer:buf_batch_m2   offset:0 atIndex:5];
                [enc_red dispatchThreadgroups:redGridFilt threadsPerThreadgroup:redTgSize];
            }
            [enc_red endEncoding];

            Py_BEGIN_ALLOW_THREADS
            [cmd commit];
            [cmd waitUntilCompleted];
            Py_END_ALLOW_THREADS

            if (cmd.status != MTLCommandBufferStatusCompleted) {
                err_out = "Metal spectral command buffer execution failed";
                if (cmd.error) {
                    err_out += ": ";
                    err_out += [[cmd.error localizedDescription] UTF8String];
                }
                return false;
            }

            const float *bm       = (const float *)[buf_batch_mean contents];
            const float *bm_sm2   = (const float *)[buf_batch_m2 contents];
            const uint32_t *r_ptr = (const uint32_t *)[buf_rays contents];

            for (uint32_t k = 0; k < cur_chords; ++k) {
                const uint32_t *rk = r_ptr + (size_t)k * (size_t)cur;
                uint64_t rsum = 0;
                for (uint32_t i = 0; i < cur; ++i) rsum += (uint64_t)rk[i];
                out_rays_per_chord[c_off + k] += rsum;
            }

            size_t n_tile_vals = (size_t)cur_chords * (size_t)n_out;
            if (done == 0u) {
                for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                    double sm2 = (double)bm_sm2[idx];
                    tile_mean[idx] = (double)bm[idx];
                    tile_m2[idx]   = sm2 * sm2;
                }
            } else {
                double na = (double)done;
                double nb = (double)cur;
                double nt = na + nb;
                double nb_over_nt = nb / nt;
                double na_nb_over_nt = (na * nb) / nt;
                for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                    double sm2 = (double)bm_sm2[idx];
                    double d = (double)bm[idx] - tile_mean[idx];
                    tile_mean[idx] += d * nb_over_nt;
                    tile_m2[idx]   += sm2 * sm2 + d * d * na_nb_over_nt;
                }
            }

            done += cur;
        }

        size_t dst_off = (size_t)c_off * (size_t)n_out;
        size_t n_tile_vals = (size_t)cur_chords * (size_t)n_out;
        for (size_t idx = 0; idx < n_tile_vals; ++idx) {
            out_mean_all[dst_off + idx] = tile_mean[idx];
            out_var_all[dst_off + idx]  = tile_m2[idx] * inv_nm1;
        }
    }

    return true;
}

static PyObject *py_render_observer0d_spectral(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *obs_dict = nullptr;
    PyObject *filter_mat_obj = Py_None;
    uint32_t batch_samples = 4096;

    if (!PyArg_ParseTuple(args, "OO|OI", &capsule, &obs_dict, &filter_mat_obj, &batch_samples)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h || !h->pso_obs0d_spectral) {
        PyErr_SetString(PyExc_RuntimeError, "Spectral Metal pipeline not initialized; call upload_spectral_data first.");
        return nullptr;
    }

    PyArrayObject *fmat_arr = nullptr;
    if (filter_mat_obj != Py_None) {
        fmat_arr = as_contig(filter_mat_obj, NPY_FLOAT64);
        if (!fmat_arr) return nullptr;
    }

    @autoreleasepool {
        PyArrayObject *c_orig = as_contig(PyDict_GetItemString(obs_dict, "origin"), NPY_FLOAT32);
        PyArrayObject *c_r    = as_contig(PyDict_GetItemString(obs_dict, "right"), NPY_FLOAT32);
        PyArrayObject *c_u    = as_contig(PyDict_GetItemString(obs_dict, "up"), NPY_FLOAT32);
        PyArrayObject *c_f    = as_contig(PyDict_GetItemString(obs_dict, "forward"), NPY_FLOAT32);

        const float *po = (const float *)PyArray_DATA(c_orig);
        const float *pr = (const float *)PyArray_DATA(c_r);
        const float *pu = (const float *)PyArray_DATA(c_u);
        const float *pf = (const float *)PyArray_DATA(c_f);

        float fibre_radius  = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "fibre_radius"));
        float fibre_cos_max = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "fibre_cos_max"));
        float sensitivity   = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "sensitivity"));
        uint32_t obs_type   = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "obs_type"));

        ChordGeom cg;
        cg.origin_rad = simd_make_float4(po[0], po[1], po[2], fibre_radius);
        cg.right_cos  = simd_make_float4(pr[0], pr[1], pr[2], fibre_cos_max);
        cg.up_type    = simd_make_float4(pu[0], pu[1], pu[2], (obs_type == 1u) ? 1.0f : 0.0f);
        cg.fwd_sens   = simd_make_float4(pf[0], pf[1], pf[2], sensitivity);
        Py_DECREF(c_orig); Py_DECREF(c_r); Py_DECREF(c_u); Py_DECREF(c_f);

        std::vector<ChordGeom> chords = {cg};
        std::vector<double> mean_all, var_all;
        std::vector<uint64_t> rays_all;
        uint32_t n_out = 0;
        std::string err_msg;

        bool ok = execute_spectral_chords(
            h, chords, obs_dict, fmat_arr, batch_samples,
            mean_all, var_all, rays_all, n_out, err_msg
        );
        Py_XDECREF(fmat_arr);
        if (!ok) {
            PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
            return nullptr;
        }

        npy_intp dim1[1] = {(npy_intp)n_out};
        PyArrayObject *out_mean = (PyArrayObject *)PyArray_SimpleNew(1, dim1, NPY_FLOAT64);
        PyArrayObject *out_var  = (PyArrayObject *)PyArray_SimpleNew(1, dim1, NPY_FLOAT64);
        memcpy(PyArray_DATA(out_mean), mean_all.data(), (size_t)n_out * sizeof(double));
        memcpy(PyArray_DATA(out_var),  var_all.data(),  (size_t)n_out * sizeof(double));

        PyObject *rays_py = PyLong_FromUnsignedLongLong((unsigned long long)rays_all[0]);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }
}

static PyObject *py_render_fan_spectral(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *chords_arr_obj = nullptr; // float32[N_chords, 16]: (orig3, rad, right3, cos, up3, type_f, fwd3, sens)
    PyObject *obs_dict = nullptr;
    PyObject *filter_mat_obj = Py_None;
    uint32_t batch_samples = 4096;

    if (!PyArg_ParseTuple(args, "OOO|OI", &capsule, &chords_arr_obj, &obs_dict, &filter_mat_obj, &batch_samples)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h || !h->pso_obs0d_spectral) {
        PyErr_SetString(PyExc_RuntimeError, "Spectral Metal pipeline not initialized; call upload_spectral_data first.");
        return nullptr;
    }

    PyArrayObject *ch_arr = as_contig(chords_arr_obj, NPY_FLOAT32);
    if (!ch_arr) return nullptr;
    if (PyArray_NDIM(ch_arr) != 2 || PyArray_DIM(ch_arr, 1) != 16) {
        Py_DECREF(ch_arr);
        PyErr_SetString(PyExc_ValueError, "chords array must have shape (N_chords, 16) float32.");
        return nullptr;
    }
    uint32_t n_chords = (uint32_t)PyArray_DIM(ch_arr, 0);

    PyArrayObject *fmat_arr = nullptr;
    if (filter_mat_obj != Py_None) {
        fmat_arr = as_contig(filter_mat_obj, NPY_FLOAT64);
        if (!fmat_arr) {
            Py_DECREF(ch_arr);
            return nullptr;
        }
    }

    @autoreleasepool {
        std::vector<ChordGeom> chords(n_chords);
        const float *cp = (const float *)PyArray_DATA(ch_arr);
        for (uint32_t k = 0; k < n_chords; ++k) {
            const float *r = cp + (size_t)k * 16u;
            chords[k].origin_rad = simd_make_float4(r[0],  r[1],  r[2],  r[3]);
            chords[k].right_cos  = simd_make_float4(r[4],  r[5],  r[6],  r[7]);
            chords[k].up_type    = simd_make_float4(r[8],  r[9],  r[10], r[11]);
            chords[k].fwd_sens   = simd_make_float4(r[12], r[13], r[14], r[15]);
        }
        Py_DECREF(ch_arr);

        std::vector<double> mean_all, var_all;
        std::vector<uint64_t> rays_all;
        uint32_t n_out = 0;
        std::string err_msg;

        bool ok = execute_spectral_chords(
            h, chords, obs_dict, fmat_arr, batch_samples,
            mean_all, var_all, rays_all, n_out, err_msg
        );
        Py_XDECREF(fmat_arr);
        if (!ok) {
            PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
            return nullptr;
        }

        npy_intp dim2[2] = {(npy_intp)n_chords, (npy_intp)n_out};
        npy_intp dim1[1] = {(npy_intp)n_chords};
        PyArrayObject *out_mean = (PyArrayObject *)PyArray_SimpleNew(2, dim2, NPY_FLOAT64);
        PyArrayObject *out_var  = (PyArrayObject *)PyArray_SimpleNew(2, dim2, NPY_FLOAT64);
        PyArrayObject *out_rays = (PyArrayObject *)PyArray_SimpleNew(1, dim1, NPY_UINT64);
        if (n_chords > 0u && n_out > 0u) {
            memcpy(PyArray_DATA(out_mean), mean_all.data(), (size_t)n_chords * (size_t)n_out * sizeof(double));
            memcpy(PyArray_DATA(out_var),  var_all.data(),  (size_t)n_chords * (size_t)n_out * sizeof(double));
        }
        if (n_chords > 0u) {
            memcpy(PyArray_DATA(out_rays), rays_all.data(), (size_t)n_chords * sizeof(uint64_t));
        }

        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, (PyObject *)out_rays);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(out_rays);
        return ret;
    }
}

static PyObject *py_render_pinhole_spectral(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *cam_dict = nullptr;
    PyObject *coords_obj = nullptr;
    uint32_t batch_spp = 64;
    PyObject *filter_mat_obj = Py_None;

    if (!PyArg_ParseTuple(args, "OOO|IO", &capsule, &cam_dict, &coords_obj, &batch_spp, &filter_mat_obj)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h || !h->pso_pinhole_spectral || !h->pso_reduce_spectra || !h->pso_reduce_spectra_filtered) {
        PyErr_SetString(PyExc_RuntimeError, "Spectral Metal pipeline not initialized; call upload_spectral_data first.");
        return nullptr;
    }

    PyArrayObject *coords_arr = as_contig(coords_obj, NPY_UINT32);
    if (!coords_arr) return nullptr;
    uint32_t total_tasks = (uint32_t)PyArray_DIM(coords_arr, 0);
    const uint32_t *coords_ptr = (const uint32_t *)PyArray_DATA(coords_arr);

    PyArrayObject *fmat_arr = nullptr;
    if (filter_mat_obj != Py_None) {
        fmat_arr = as_contig(filter_mat_obj, NPY_FLOAT64);
        if (!fmat_arr) {
            Py_DECREF(coords_arr);
            return nullptr;
        }
    }
    bool use_filters = (fmat_arr != nullptr);
    uint32_t n_filters = use_filters ? (uint32_t)PyArray_DIM(fmat_arr, 0) : 0u;

    @autoreleasepool {
        SpectralParams params;
        memset(&params, 0, sizeof(params));

        PyArrayObject *c_orig = as_contig(PyDict_GetItemString(cam_dict, "origin"), NPY_FLOAT32);
        PyArrayObject *c_r    = as_contig(PyDict_GetItemString(cam_dict, "right"), NPY_FLOAT32);
        PyArrayObject *c_u    = as_contig(PyDict_GetItemString(cam_dict, "up"), NPY_FLOAT32);
        PyArrayObject *c_f    = as_contig(PyDict_GetItemString(cam_dict, "forward"), NPY_FLOAT32);

        const float *po = (const float *)PyArray_DATA(c_orig);
        const float *pr = (const float *)PyArray_DATA(c_r);
        const float *pu = (const float *)PyArray_DATA(c_u);
        const float *pf = (const float *)PyArray_DATA(c_f);

        float start_x = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_x"));
        float start_y = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_y"));
        float delta   = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_delta"));
        float sens    = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "sensitivity"));

        params.cam_origin_sx = simd_make_float4(po[0], po[1], po[2], start_x);
        params.cam_right_sy  = simd_make_float4(pr[0], pr[1], pr[2], start_y);
        params.cam_up_delta  = simd_make_float4(pu[0], pu[1], pu[2], delta);
        params.cam_fwd_sens  = simd_make_float4(pf[0], pf[1], pf[2], sens);
        Py_DECREF(c_orig); Py_DECREF(c_r); Py_DECREF(c_u); Py_DECREF(c_f);

        uint32_t total_spp = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "spp"));
        uint32_t bins      = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "bins"));
        uint32_t n_out     = use_filters ? n_filters : bins;

        params.bins                 = bins;
        params.min_wavelength       = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "min_wavelength"));
        params.max_wavelength       = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "max_wavelength"));
        params.delta_wavelength     = (params.max_wavelength - params.min_wavelength) / (float)bins;
        params.seed                 = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "seed"));
        params.max_depth            = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "max_depth"));
        params.extinction_min_depth = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "extinction_min_depth"));
        params.extinction_prob      = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "extinction_prob"));

        params.has_plasma    = h->has_plasma;
        params.n_lines       = h->spec_n_lines;
        params.has_continuum = h->spec_has_cont;
        params.has_bfield    = h->spec_has_bfield;
        params.grid_dim      = h->grid_dim;
        params.cyl_r_out     = h->cyl_r_out;
        params.cyl_z_min     = h->cyl_z_min;
        params.cyl_z_max     = h->cyl_z_max;
        params.bgrid_dim     = h->bgrid_dim;
        params.mesh_r_min    = h->mesh_r_min;
        params.mesh_r_max    = h->mesh_r_max;
        params.mesh_z_min    = h->mesh_z_min;
        params.mesh_z_max    = h->mesh_z_max;
        params.w2p_row0      = h->w2p_row0;
        params.w2p_row1      = h->w2p_row1;
        params.w2p_row2      = h->w2p_row2;
        params.n_beams       = h->spec_n_beams;

        id<MTLBuffer> buf_fmat   = nil;
        id<MTLBuffer> buf_fspans = nil;
        if (use_filters) {
            const double *fmat_ptr = (const double *)PyArray_DATA(fmat_arr);
            size_t fmat_n = (size_t)n_filters * (size_t)bins;
            buf_fmat   = ensure_shared_buffer(h->device, h->scratch_filter_mat, fmat_n * sizeof(float));
            buf_fspans = ensure_shared_buffer(h->device, h->scratch_filter_spans, (size_t)n_filters * 2u * sizeof(uint32_t));
            float *fm_dst = (float *)[buf_fmat contents];
            uint32_t *fs_dst = (uint32_t *)[buf_fspans contents];
            for (uint32_t c = 0; c < n_filters; ++c) {
                uint32_t j0 = bins, j1 = 0;
                const double *row = fmat_ptr + (size_t)c * (size_t)bins;
                float *dst_row = fm_dst + (size_t)c * (size_t)bins;
                for (uint32_t j = 0; j < bins; ++j) {
                    double v = row[j];
                    dst_row[j] = (float)v;
                    if (v != 0.0) {
                        if (j < j0) j0 = j;
                        if (j + 1 > j1) j1 = j + 1;
                    }
                }
                fs_dst[c * 2u + 0u] = j0;
                fs_dst[c * 2u + 1u] = j1;
            }
            Py_DECREF(fmat_arr);
            fmat_arr = nullptr;
        }

        // Keep GPU-private scratch_spectra <= 64 MB (16M floats) and threadgroups <= 16,384/cmd
        constexpr uint32_t kMaxSpecFloats = 16777216u;
        constexpr uint32_t kMaxTGsPerCmd  = 16384u;
        uint32_t cur_batch_spp = (batch_spp > 0u) ? batch_spp : 64u;
        if (cur_batch_spp > total_spp) cur_batch_spp = total_spp;
        if (cur_batch_spp < 1u) cur_batch_spp = 1u;

        uint32_t max_px_by_mem = (bins > 0u) ? (kMaxSpecFloats / (cur_batch_spp * bins)) : total_tasks;
        uint32_t max_px_by_tg  = kMaxTGsPerCmd / cur_batch_spp;
        uint32_t max_px_tile   = max_px_by_mem < max_px_by_tg ? max_px_by_mem : max_px_by_tg;
        if (max_px_tile < 1u) {
            max_px_tile = 1u;
            uint32_t spp_cap = (bins > 0u) ? (kMaxSpecFloats / bins) : cur_batch_spp;
            if (spp_cap < 1u) spp_cap = 1u;
            if (cur_batch_spp > spp_cap) cur_batch_spp = spp_cap;
        }
        if (max_px_tile > total_tasks) max_px_tile = total_tasks;
        if (max_px_tile == 0u) max_px_tile = 1u;

        id<MTLBuffer> buf_coords     = ensure_shared_buffer(h->device, h->scratch_coords, (size_t)max_px_tile * 2u * sizeof(uint32_t));
        id<MTLBuffer> buf_spectra    = ensure_private_buffer(h->device, h->scratch_spectra, (size_t)max_px_tile * (size_t)cur_batch_spp * (size_t)bins * sizeof(float));
        id<MTLBuffer> buf_rays       = ensure_shared_buffer(h->device, h->scratch_rays, (size_t)max_px_tile * (size_t)cur_batch_spp * sizeof(uint32_t));
        id<MTLBuffer> buf_batch_mean = ensure_shared_buffer(h->device, h->scratch_mean, (size_t)max_px_tile * (size_t)n_out * sizeof(float));
        id<MTLBuffer> buf_batch_m2   = ensure_shared_buffer(h->device, h->scratch_var,  (size_t)max_px_tile * (size_t)n_out * sizeof(float));

        npy_intp dim2[2] = {(npy_intp)total_tasks, (npy_intp)n_out};
        PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(2, dim2, NPY_FLOAT64, 0);
        PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(2, dim2, NPY_FLOAT64, 0);
        double *mean_ptr = (double *)PyArray_DATA(out_mean);
        double *var_ptr  = (double *)PyArray_DATA(out_var);

        constexpr uint32_t kSharedSpecMaxBins = 4096u;
        size_t tg_bytes = (bins <= kSharedSpecMaxBins)
            ? (((size_t)bins * sizeof(float) + 15u) & ~((size_t)15u))
            : 16u;
        if (tg_bytes < 16u) tg_bytes = 16u;
        MTLSize tgSize    = MTLSizeMake(32, 1, 1);
        MTLSize redTgSize = MTLSizeMake(32, 8, 1);

        double inv_nm1 = (total_spp > 1u) ? (1.0 / (double)(total_spp - 1u)) : 0.0;
        uint64_t total_rays = 0;

        for (uint32_t p_off = 0; p_off < total_tasks; p_off += max_px_tile) {
            uint32_t cur_px = total_tasks - p_off;
            if (cur_px > max_px_tile) cur_px = max_px_tile;
            memcpy([buf_coords contents], coords_ptr + (size_t)p_off * 2u, (size_t)cur_px * 2u * sizeof(uint32_t));

            params.n_chords = cur_px;
            size_t n_tile_vals = (size_t)cur_px * (size_t)n_out;
            std::vector<double> tile_mean(n_tile_vals, 0.0);
            std::vector<double> tile_m2(n_tile_vals, 0.0);

            MTLSize redGridUnfilt = MTLSizeMake((bins + 31u) / 32u, cur_px, 1);
            MTLSize redGridFilt   = MTLSizeMake(n_filters, cur_px, 1);

            uint32_t done_spp = 0;
            while (done_spp < total_spp) {
                uint32_t cur_s = total_spp - done_spp;
                if (cur_s > cur_batch_spp) cur_s = cur_batch_spp;

                params.cur_samples   = cur_s;
                params.sample_offset = done_spp;

                id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:h->pso_pinhole_spectral];
                for (id<MTLAccelerationStructure> blas in h->blasArray) {
                    [enc useResource:blas usage:MTLResourceUsageRead];
                }
                [enc setAccelerationStructure:h->tlas atBufferIndex:0];
                [enc setBytes:&params length:sizeof(SpectralParams) atIndex:1];
                [enc setBuffer:h->buf_instances    offset:0 atIndex:2];
                [enc setBuffer:h->buf_meshes       offset:0 atIndex:3];
                [enc setBuffer:h->buf_verts_3d     offset:0 atIndex:4];
                [enc setBuffer:h->buf_tris_3d      offset:0 atIndex:5];
                [enc setBuffer:h->buf_vnorms_3d    offset:0 atIndex:6];
                [enc setBuffer:h->buf_vnorm_tris   offset:0 atIndex:7];
                [enc setBuffer:h->buf_materials    offset:0 atIndex:8];
                [enc setBuffer:h->buf_nk_table     offset:0 atIndex:9];
                [enc setBuffer:h->buf_verts_2d     offset:0 atIndex:10];
                [enc setBuffer:h->buf_tris_2d      offset:0 atIndex:11];
                [enc setBuffer:h->buf_nbrs_2d      offset:0 atIndex:12];
                [enc setBuffer:h->buf_grid_off     offset:0 atIndex:13];
                [enc setBuffer:h->buf_grid_tris    offset:0 atIndex:14];
                [enc setBuffer:h->buf_bedge_p01    offset:0 atIndex:15];
                [enc setBuffer:h->buf_bedge_nc     offset:0 atIndex:16];
                [enc setBuffer:h->buf_bedge_tri    offset:0 atIndex:17];
                [enc setBuffer:h->buf_bgrid_off    offset:0 atIndex:18];
                [enc setBuffer:h->buf_bgrid_edges  offset:0 atIndex:19];
                [enc setBuffer:h->buf_line_meta    offset:0 atIndex:20];
                [enc setBuffer:h->buf_line_rad_sig offset:0 atIndex:21];
                [enc setBuffer:h->buf_line_vel     offset:0 atIndex:22];
                [enc setBuffer:h->buf_tri_bfield   offset:0 atIndex:23];
                [enc setBuffer:h->buf_tri_cont     offset:0 atIndex:24];
                [enc setBuffer:buf_spectra         offset:0 atIndex:25];
                [enc setBuffer:buf_rays            offset:0 atIndex:26];
                [enc setBuffer:h->buf_tri_flags    offset:0 atIndex:27];
                [enc setBuffer:buf_coords          offset:0 atIndex:28];
                [enc setBuffer:h->buf_beam_blob    offset:0 atIndex:29];
                [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(cur_s, cur_px, 1) threadsPerThreadgroup:tgSize];
                [enc endEncoding];

                // Stage 2 (same command buffer): GPU Welford + Chan reduction per pixel
                ReduceSpectraParams rparams = {cur_s, bins, n_filters, cur_px};
                id<MTLComputeCommandEncoder> enc_red = [cmd computeCommandEncoder];
                if (!use_filters) {
                    [enc_red setComputePipelineState:h->pso_reduce_spectra];
                    [enc_red setBytes:&rparams length:sizeof(ReduceSpectraParams) atIndex:0];
                    [enc_red setBuffer:buf_spectra    offset:0 atIndex:1];
                    [enc_red setBuffer:buf_batch_mean offset:0 atIndex:2];
                    [enc_red setBuffer:buf_batch_m2   offset:0 atIndex:3];
                    [enc_red dispatchThreadgroups:redGridUnfilt threadsPerThreadgroup:redTgSize];
                } else {
                    [enc_red setComputePipelineState:h->pso_reduce_spectra_filtered];
                    [enc_red setBytes:&rparams length:sizeof(ReduceSpectraParams) atIndex:0];
                    [enc_red setBuffer:buf_spectra    offset:0 atIndex:1];
                    [enc_red setBuffer:buf_fmat       offset:0 atIndex:2];
                    [enc_red setBuffer:buf_fspans     offset:0 atIndex:3];
                    [enc_red setBuffer:buf_batch_mean offset:0 atIndex:4];
                    [enc_red setBuffer:buf_batch_m2   offset:0 atIndex:5];
                    [enc_red dispatchThreadgroups:redGridFilt threadsPerThreadgroup:redTgSize];
                }
                [enc_red endEncoding];

                Py_BEGIN_ALLOW_THREADS
                [cmd commit];
                [cmd waitUntilCompleted];
                Py_END_ALLOW_THREADS

                if (cmd.status != MTLCommandBufferStatusCompleted) {
                    std::string msg = "Metal 2D spectral command buffer execution failed";
                    if (cmd.error) {
                        msg += ": ";
                        msg += [[cmd.error localizedDescription] UTF8String];
                    }
                    Py_DECREF(coords_arr);
                    Py_DECREF(out_mean);
                    Py_DECREF(out_var);
                    PyErr_SetString(PyExc_RuntimeError, msg.c_str());
                    return nullptr;
                }

                const float *bm       = (const float *)[buf_batch_mean contents];
                const float *bm_sm2   = (const float *)[buf_batch_m2 contents];
                const uint32_t *r_ptr = (const uint32_t *)[buf_rays contents];

                size_t n_ray_slots = (size_t)cur_px * (size_t)cur_s;
                for (size_t i = 0; i < n_ray_slots; ++i) {
                    total_rays += (uint64_t)r_ptr[i];
                }

                if (done_spp == 0u) {
                    for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                        double sm2 = (double)bm_sm2[idx];
                        tile_mean[idx] = (double)bm[idx];
                        tile_m2[idx]   = sm2 * sm2;
                    }
                } else {
                    double na = (double)done_spp;
                    double nb = (double)cur_s;
                    double nt = na + nb;
                    double nb_over_nt = nb / nt;
                    double na_nb_over_nt = (na * nb) / nt;
                    for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                        double sm2 = (double)bm_sm2[idx];
                        double d = (double)bm[idx] - tile_mean[idx];
                        tile_mean[idx] += d * nb_over_nt;
                        tile_m2[idx]   += sm2 * sm2 + d * d * na_nb_over_nt;
                    }
                }
                done_spp += cur_s;
            }

            size_t dst_off = (size_t)p_off * (size_t)n_out;
            for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                mean_ptr[dst_off + idx] = tile_mean[idx];
                var_ptr[dst_off + idx]  = tile_m2[idx] * inv_nm1;
            }
        }

        Py_DECREF(coords_arr);
        PyObject *rays_py = PyLong_FromUnsignedLongLong((unsigned long long)total_rays);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }
}

static bool ensure_optical_pipelines(MetalSceneHandle *h, const char *optical_shader_src, std::string &err_out) {
    if (h->pso_pinhole_optical_mono && h->pso_pinhole_optical_hero4) {
        return true;
    }
    NSError *err = nil;
    NSString *nsSrc = [NSString stringWithUTF8String:optical_shader_src];
    MTLCompileOptions *opts = [MTLCompileOptions new];
    id<MTLLibrary> lib = [h->device newLibraryWithSource:nsSrc options:opts error:&err];
    if (!lib) {
        err_out = "Metal optical shader compilation failed: ";
        if (err) err_out += [[err localizedDescription] UTF8String];
        return false;
    }
    h->pso_pinhole_optical_mono = compile_pso(h->device, lib, "render_pinhole_optical_mono", err_out);
    if (!h->pso_pinhole_optical_mono) return false;
    h->pso_pinhole_optical_hero4 = compile_pso(h->device, lib, "render_pinhole_optical_hero4", err_out);
    if (!h->pso_pinhole_optical_hero4) return false;
    return true;
}

static bool upload_importance_spheres(MetalSceneHandle *h, PyObject *imp_obj) {
    if (imp_obj == Py_None) return true;
    PyArrayObject *imp_arr = as_contig(imp_obj, NPY_FLOAT32);
    if (!imp_arr) return false;
    uint32_t n_imp = (PyArray_NDIM(imp_arr) == 2) ? (uint32_t)PyArray_DIM(imp_arr, 0) : 0u;
    h->n_imp_spheres = n_imp;
    if (n_imp > 0u) {
        std::vector<ImportanceSphere> spheres(n_imp);
        const float *ip = (const float *)PyArray_DATA(imp_arr);
        for (uint32_t i = 0; i < n_imp; ++i) {
            const float *row = ip + (size_t)i * 6u;
            spheres[i].center_rad  = simd_make_float4(row[0], row[1], row[2], row[3]);
            spheres[i].norm_weight = row[4];
            spheres[i].cdf         = row[5];
            spheres[i].pad0        = 0.0f;
            spheres[i].pad1        = 0.0f;
        }
        h->buf_imp_spheres = make_shared_buffer(h->device, spheres.data(), spheres.size() * sizeof(ImportanceSphere));
    } else {
        h->buf_imp_spheres = make_shared_buffer(h->device, nullptr, 0);
    }
    Py_DECREF(imp_arr);
    return true;
}

static PyObject *py_upload_optical_data(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    const char *optical_shader_src = nullptr;
    PyObject *imp_obj = nullptr;
    PyObject *mtypes_obj = nullptr;
    PyObject *mflags_obj = nullptr;
    PyObject *mparams_obj = nullptr;

    if (!PyArg_ParseTuple(
            args, "OsOOOO",
            &capsule, &optical_shader_src, &imp_obj, &mtypes_obj, &mflags_obj, &mparams_obj)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h) return nullptr;

    @autoreleasepool {
        std::string pso_err;
        if (!ensure_optical_pipelines(h, optical_shader_src, pso_err)) {
            PyErr_SetString(PyExc_RuntimeError, pso_err.c_str());
            return nullptr;
        }
        if (!upload_importance_spheres(h, imp_obj)) {
            return nullptr;
        }

        // Upload per-slice optical material table
        PyArrayObject *mt = as_contig(mtypes_obj, NPY_UINT32);
        PyArrayObject *mf = as_contig(mflags_obj, NPY_UINT32);
        PyArrayObject *mp = as_contig(mparams_obj, NPY_FLOAT32);
        if (!mt || !mf || !mp) {
            Py_XDECREF(mt); Py_XDECREF(mf); Py_XDECREF(mp);
            return nullptr;
        }
        uint32_t n_mats = (uint32_t)PyArray_DIM(mt, 0);
        const uint32_t *mt_p = (const uint32_t *)PyArray_DATA(mt);
        const uint32_t *mf_p = (const uint32_t *)PyArray_DATA(mf);
        const float    *mp_p = (const float *)PyArray_DATA(mp);

        size_t alloc_n = (n_mats > 0u) ? (size_t)n_mats : 1u;
        std::vector<OpticalMaterialInfo> mats(alloc_n);
        memset(mats.data(), 0, mats.size() * sizeof(OpticalMaterialInfo));
        for (uint32_t i = 0; i < n_mats; ++i) {
            mats[i].type  = mt_p[i];
            mats[i].flags = mf_p[i];
            mats[i].p0    = mp_p[i * 3u + 0u];
            mats[i].p1    = mp_p[i * 3u + 1u];
            mats[i].p2    = mp_p[i * 3u + 2u];
        }
        size_t nbytes = mats.size() * sizeof(OpticalMaterialInfo);
        if (h->buf_opt_materials && h->buf_opt_materials.length >= nbytes) {
            memcpy([h->buf_opt_materials contents], mats.data(), nbytes);
        } else {
            h->buf_opt_materials = make_shared_buffer(h->device, mats.data(), nbytes);
        }
        Py_DECREF(mt); Py_DECREF(mf); Py_DECREF(mp);
    }
    Py_RETURN_NONE;
}

static PyObject *py_render_pinhole_optical_mono(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *cam_dict = nullptr;
    PyObject *coords_obj = nullptr;
    uint32_t batch_spp = 16;
    uint32_t tile_pixels = 65536;

    if (!PyArg_ParseTuple(args, "OOO|II", &capsule, &cam_dict, &coords_obj, &batch_spp, &tile_pixels)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h || !h->pso_pinhole_optical_mono || !h->buf_opt_materials) {
        PyErr_SetString(PyExc_RuntimeError, "Optical Metal pipeline not initialized; call upload_optical_data first.");
        return nullptr;
    }

    PyArrayObject *coords_arr = as_contig(coords_obj, NPY_UINT32);
    if (!coords_arr) return nullptr;
    uint32_t total_tasks = (uint32_t)PyArray_DIM(coords_arr, 0);
    const uint32_t *coords_ptr = (const uint32_t *)PyArray_DATA(coords_arr);

    @autoreleasepool {
        OpticalParams params;
        memset(&params, 0, sizeof(params));

        PyArrayObject *c_orig = as_contig(PyDict_GetItemString(cam_dict, "origin"), NPY_FLOAT32);
        PyArrayObject *c_r    = as_contig(PyDict_GetItemString(cam_dict, "right"), NPY_FLOAT32);
        PyArrayObject *c_u    = as_contig(PyDict_GetItemString(cam_dict, "up"), NPY_FLOAT32);
        PyArrayObject *c_f    = as_contig(PyDict_GetItemString(cam_dict, "forward"), NPY_FLOAT32);

        const float *po = (const float *)PyArray_DATA(c_orig);
        const float *pr = (const float *)PyArray_DATA(c_r);
        const float *pu = (const float *)PyArray_DATA(c_u);
        const float *pf = (const float *)PyArray_DATA(c_f);

        float start_x = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_x"));
        float start_y = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_y"));
        float delta   = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_delta"));
        float sens    = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "sensitivity"));

        params.cam_origin_sx = simd_make_float4(po[0], po[1], po[2], start_x);
        params.cam_right_sy  = simd_make_float4(pr[0], pr[1], pr[2], start_y);
        params.cam_up_delta  = simd_make_float4(pu[0], pu[1], pu[2], delta);
        params.cam_fwd_sens  = simd_make_float4(pf[0], pf[1], pf[2], sens);
        Py_DECREF(c_orig); Py_DECREF(c_r); Py_DECREF(c_u); Py_DECREF(c_f);

        uint32_t total_spp = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "spp"));
        params.max_depth             = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "max_depth"));
        params.extinction_min_depth  = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "extinction_min_depth"));
        params.extinction_prob       = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "extinction_prob"));
        params.importance_sampling   = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "importance_sampling"));
        params.important_path_weight = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "important_path_weight"));
        params.n_imp_spheres         = h->n_imp_spheres;
        params.seed                  = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "seed"));
        params.slice_id              = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "slice_id"));

        if (tile_pixels == 0u) tile_pixels = 65536u;
        uint32_t max_tile = (total_tasks < tile_pixels) ? total_tasks : tile_pixels;
        if (max_tile == 0u) max_tile = 1u;

        // Cap primary rays per command buffer to ~1M so high-depth dielectrics never trip GPU watchdog
        uint32_t max_spp_cap = 1048576u / max_tile;
        if (max_spp_cap < 1u) max_spp_cap = 1u;
        if (batch_spp == 0u || batch_spp > max_spp_cap) batch_spp = max_spp_cap;

        id<MTLBuffer> buf_coords = ensure_shared_buffer(h->device, h->scratch_coords, (size_t)max_tile * 2u * sizeof(uint32_t));
        id<MTLBuffer> buf_mean   = ensure_shared_buffer(h->device, h->scratch_mean, (size_t)max_tile * sizeof(float));
        id<MTLBuffer> buf_var    = ensure_shared_buffer(h->device, h->scratch_var, (size_t)max_tile * sizeof(float));
        id<MTLBuffer> buf_rays   = ensure_shared_buffer(h->device, h->scratch_rays, (size_t)max_tile * sizeof(uint32_t));
        id<MTLBuffer> imp_buf    = h->buf_imp_spheres ? h->buf_imp_spheres : make_shared_buffer(h->device, nullptr, 0);

        npy_intp dim1[1] = {(npy_intp)total_tasks};
        PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(1, dim1, NPY_FLOAT64, 0);
        PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(1, dim1, NPY_FLOAT64, 0);
        double *mean_ptr = (double *)PyArray_DATA(out_mean);
        double *var_ptr  = (double *)PyArray_DATA(out_var);

        NSUInteger tg_w = 64;
        if (tg_w > h->pso_pinhole_optical_mono.maxTotalThreadsPerThreadgroup) {
            tg_w = h->pso_pinhole_optical_mono.maxTotalThreadsPerThreadgroup;
        }
        MTLSize tgSize = MTLSizeMake(tg_w, 1, 1);

        uint64_t total_rays = 0;

        for (uint32_t t_off = 0; t_off < total_tasks; t_off += max_tile) {
            uint32_t cur_tile = total_tasks - t_off;
            if (cur_tile > max_tile) cur_tile = max_tile;
            memcpy([buf_coords contents], coords_ptr + (size_t)t_off * 2u, (size_t)cur_tile * 2u * sizeof(uint32_t));

            uint32_t done_spp = 0;
            while (done_spp < total_spp) {
                uint32_t cur_spp = total_spp - done_spp;
                if (cur_spp > batch_spp) cur_spp = batch_spp;

                params.n_tasks = cur_tile;
                params.cur_spp = cur_spp;
                params.sample_offset = done_spp;

                id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:h->pso_pinhole_optical_mono];
                for (id<MTLAccelerationStructure> blas in h->blasArray) {
                    [enc useResource:blas usage:MTLResourceUsageRead];
                }
                [enc setAccelerationStructure:h->tlas atBufferIndex:0];
                [enc setBytes:&params length:sizeof(OpticalParams) atIndex:1];
                [enc setBuffer:h->buf_instances     offset:0 atIndex:2];
                [enc setBuffer:h->buf_meshes        offset:0 atIndex:3];
                [enc setBuffer:h->buf_verts_3d      offset:0 atIndex:4];
                [enc setBuffer:h->buf_tris_3d       offset:0 atIndex:5];
                [enc setBuffer:h->buf_vnorms_3d     offset:0 atIndex:6];
                [enc setBuffer:h->buf_vnorm_tris    offset:0 atIndex:7];
                [enc setBuffer:h->buf_opt_materials offset:0 atIndex:8];
                [enc setBuffer:imp_buf              offset:0 atIndex:9];
                [enc setBuffer:buf_coords           offset:0 atIndex:10];
                [enc setBuffer:buf_mean             offset:0 atIndex:11];
                [enc setBuffer:buf_var              offset:0 atIndex:12];
                [enc setBuffer:buf_rays             offset:0 atIndex:13];
                [enc setBuffer:h->buf_inst_tfs      offset:0 atIndex:14];
                [enc dispatchThreads:MTLSizeMake(cur_tile, 1, 1) threadsPerThreadgroup:tgSize];
                [enc endEncoding];

                Py_BEGIN_ALLOW_THREADS
                [cmd commit];
                [cmd waitUntilCompleted];
                Py_END_ALLOW_THREADS

                if (cmd.status != MTLCommandBufferStatusCompleted) {
                    std::string msg = "Metal optical command buffer execution failed";
                    if (cmd.error) {
                        msg += ": ";
                        msg += [[cmd.error localizedDescription] UTF8String];
                    }
                    Py_DECREF(coords_arr);
                    Py_DECREF(out_mean);
                    Py_DECREF(out_var);
                    PyErr_SetString(PyExc_RuntimeError, msg.c_str());
                    return nullptr;
                }

                const float *bm = (const float *)[buf_mean contents];
                const float *bv = (const float *)[buf_var contents];
                const uint32_t *br = (const uint32_t *)[buf_rays contents];

                for (uint32_t i = 0; i < cur_tile; ++i) {
                    total_rays += (uint64_t)br[i];
                }

                if (done_spp == 0u) {
                    for (uint32_t i = 0; i < cur_tile; ++i) {
                        mean_ptr[t_off + i] = (double)bm[i];
                        var_ptr[t_off + i]  = (double)bv[i];
                    }
                } else {
                    double na = (double)done_spp;
                    double nb = (double)cur_spp;
                    double n_tot = na + nb;
                    double na_m1 = (na > 1.0) ? (na - 1.0) : 0.0;
                    double nb_m1 = (nb > 1.0) ? (nb - 1.0) : 0.0;
                    double inv_nm1 = (n_tot > 1.0) ? (1.0 / (n_tot - 1.0)) : 0.0;
                    double na_nb_over_n = (na * nb) / n_tot;
                    for (uint32_t i = 0; i < cur_tile; ++i) {
                        size_t idx = (size_t)t_off + i;
                        double d = (double)bm[i] - mean_ptr[idx];
                        mean_ptr[idx] += d * (nb / n_tot);
                        double m2 = var_ptr[idx] * na_m1 + (double)bv[i] * nb_m1 + d * d * na_nb_over_n;
                        var_ptr[idx] = m2 * inv_nm1;
                    }
                }
                done_spp += cur_spp;
            }
        }

        Py_DECREF(coords_arr);
        PyObject *rays_py = PyLong_FromUnsignedLongLong((unsigned long long)total_rays);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }
}

static PyObject *py_upload_optical_spectrum(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    const char *optical_shader_src = nullptr;
    PyObject *imp_obj = nullptr;
    PyObject *meta_obj = nullptr;
    PyObject *spec_params_obj = nullptr;
    PyObject *xyz_weights_obj = nullptr;

    if (!PyArg_ParseTuple(
            args, "OsOOOO",
            &capsule, &optical_shader_src, &imp_obj, &meta_obj, &spec_params_obj, &xyz_weights_obj)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h) return nullptr;

    @autoreleasepool {
        std::string pso_err;
        if (!ensure_optical_pipelines(h, optical_shader_src, pso_err)) {
            PyErr_SetString(PyExc_RuntimeError, pso_err.c_str());
            return nullptr;
        }
        if (!upload_importance_spheres(h, imp_obj)) {
            return nullptr;
        }

        PyArrayObject *meta_arr = as_contig(meta_obj, NPY_UINT32);
        PyArrayObject *sp_arr   = as_contig(spec_params_obj, NPY_FLOAT32);
        PyArrayObject *xyz_arr  = as_contig(xyz_weights_obj, NPY_FLOAT32);
        if (!meta_arr || !sp_arr || !xyz_arr) {
            Py_XDECREF(meta_arr); Py_XDECREF(sp_arr); Py_XDECREF(xyz_arr);
            return nullptr;
        }

        h->opt_spec_n_bins = (uint32_t)PyArray_DIM(xyz_arr, 0);

        size_t meta_bytes = (size_t)PyArray_NBYTES(meta_arr);
        size_t sp_bytes   = (size_t)PyArray_NBYTES(sp_arr);
        size_t xyz_bytes  = (size_t)PyArray_NBYTES(xyz_arr);

        id<MTLBuffer> b_meta = ensure_shared_buffer(h->device, h->buf_opt_mat_meta, meta_bytes);
        if (meta_bytes > 0) memcpy([b_meta contents], PyArray_DATA(meta_arr), meta_bytes);

        id<MTLBuffer> b_sp = ensure_shared_buffer(h->device, h->buf_opt_spec_params, sp_bytes);
        if (sp_bytes > 0) memcpy([b_sp contents], PyArray_DATA(sp_arr), sp_bytes);

        id<MTLBuffer> b_xyz = ensure_shared_buffer(h->device, h->buf_opt_xyz_weights, xyz_bytes);
        if (xyz_bytes > 0) memcpy([b_xyz contents], PyArray_DATA(xyz_arr), xyz_bytes);

        Py_DECREF(meta_arr); Py_DECREF(sp_arr); Py_DECREF(xyz_arr);
    }
    Py_RETURN_NONE;
}

static PyObject *py_render_pinhole_optical_hero4(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *cam_dict = nullptr;
    PyObject *coords_obj = nullptr;
    uint32_t batch_spp = 32;
    uint32_t tile_pixels = 65536;

    if (!PyArg_ParseTuple(args, "OOO|II", &capsule, &cam_dict, &coords_obj, &batch_spp, &tile_pixels)) {
        return nullptr;
    }

    auto *h = get_metal_scene_handle(capsule);
    if (!h || !h->pso_pinhole_optical_hero4 || !h->buf_opt_spec_params || !h->buf_opt_xyz_weights) {
        PyErr_SetString(PyExc_RuntimeError, "Hero-wavelength optical Metal pipeline not initialized; call upload_optical_spectrum first.");
        return nullptr;
    }

    PyArrayObject *coords_arr = as_contig(coords_obj, NPY_UINT32);
    if (!coords_arr) return nullptr;
    uint32_t total_tasks = (uint32_t)PyArray_DIM(coords_arr, 0);
    const uint32_t *coords_ptr = (const uint32_t *)PyArray_DATA(coords_arr);

    @autoreleasepool {
        OpticalHeroParams params;
        memset(&params, 0, sizeof(params));

        PyArrayObject *c_orig = as_contig(PyDict_GetItemString(cam_dict, "origin"), NPY_FLOAT32);
        PyArrayObject *c_r    = as_contig(PyDict_GetItemString(cam_dict, "right"), NPY_FLOAT32);
        PyArrayObject *c_u    = as_contig(PyDict_GetItemString(cam_dict, "up"), NPY_FLOAT32);
        PyArrayObject *c_f    = as_contig(PyDict_GetItemString(cam_dict, "forward"), NPY_FLOAT32);

        const float *po = (const float *)PyArray_DATA(c_orig);
        const float *pr = (const float *)PyArray_DATA(c_r);
        const float *pu = (const float *)PyArray_DATA(c_u);
        const float *pf = (const float *)PyArray_DATA(c_f);

        float start_x = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_x"));
        float start_y = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_y"));
        float delta   = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_delta"));
        float sens    = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "sensitivity"));

        params.cam_origin_sx = simd_make_float4(po[0], po[1], po[2], start_x);
        params.cam_right_sy  = simd_make_float4(pr[0], pr[1], pr[2], start_y);
        params.cam_up_delta  = simd_make_float4(pu[0], pu[1], pu[2], delta);
        params.cam_fwd_sens  = simd_make_float4(pf[0], pf[1], pf[2], sens);
        Py_DECREF(c_orig); Py_DECREF(c_r); Py_DECREF(c_u); Py_DECREF(c_f);

        uint32_t total_spp = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "spp"));
        params.max_depth             = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "max_depth"));
        params.extinction_min_depth  = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "extinction_min_depth"));
        params.extinction_prob       = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "extinction_prob"));
        params.importance_sampling   = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "importance_sampling"));
        params.important_path_weight = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "important_path_weight"));
        params.n_imp_spheres         = h->n_imp_spheres;
        params.seed                  = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "seed"));
        uint32_t nb                  = h->opt_spec_n_bins;
        params.n_bins                = nb;
        params.bin_offsets           = simd_make_uint4(0u, nb / 4u, nb / 2u, (3u * nb) / 4u);

        if (tile_pixels == 0u) tile_pixels = 65536u;
        uint32_t max_tile = (total_tasks < tile_pixels) ? total_tasks : tile_pixels;
        if (max_tile == 0u) max_tile = 1u;

        uint32_t max_spp_cap = 1048576u / max_tile;
        if (max_spp_cap < 1u) max_spp_cap = 1u;
        if (batch_spp == 0u || batch_spp > max_spp_cap) batch_spp = max_spp_cap;

        id<MTLBuffer> buf_coords = ensure_shared_buffer(h->device, h->scratch_coords, (size_t)max_tile * 2u * sizeof(uint32_t));
        id<MTLBuffer> buf_mean   = ensure_shared_buffer(h->device, h->scratch_mean, (size_t)max_tile * 3u * sizeof(float));
        id<MTLBuffer> buf_var    = ensure_shared_buffer(h->device, h->scratch_var, (size_t)max_tile * 3u * sizeof(float));
        id<MTLBuffer> buf_rays   = ensure_shared_buffer(h->device, h->scratch_rays, (size_t)max_tile * sizeof(uint32_t));
        id<MTLBuffer> imp_buf    = h->buf_imp_spheres ? h->buf_imp_spheres : make_shared_buffer(h->device, nullptr, 0);

        npy_intp dim2[2] = {(npy_intp)total_tasks, 3};
        PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(2, dim2, NPY_FLOAT64, 0);
        PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(2, dim2, NPY_FLOAT64, 0);
        double *mean_ptr = (double *)PyArray_DATA(out_mean);
        double *var_ptr  = (double *)PyArray_DATA(out_var);

        NSUInteger tg_w = 64;
        if (tg_w > h->pso_pinhole_optical_hero4.maxTotalThreadsPerThreadgroup) {
            tg_w = h->pso_pinhole_optical_hero4.maxTotalThreadsPerThreadgroup;
        }
        MTLSize tgSize = MTLSizeMake(tg_w, 1, 1);

        uint64_t total_rays = 0;

        for (uint32_t t_off = 0; t_off < total_tasks; t_off += max_tile) {
            uint32_t cur_tile = total_tasks - t_off;
            if (cur_tile > max_tile) cur_tile = max_tile;
            memcpy([buf_coords contents], coords_ptr + (size_t)t_off * 2u, (size_t)cur_tile * 2u * sizeof(uint32_t));

            uint32_t done_spp = 0;
            while (done_spp < total_spp) {
                uint32_t cur_spp = total_spp - done_spp;
                if (cur_spp > batch_spp) cur_spp = batch_spp;

                params.n_tasks = cur_tile;
                params.cur_spp = cur_spp;
                params.sample_offset = done_spp;

                id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:h->pso_pinhole_optical_hero4];
                for (id<MTLAccelerationStructure> blas in h->blasArray) {
                    [enc useResource:blas usage:MTLResourceUsageRead];
                }
                [enc setAccelerationStructure:h->tlas atBufferIndex:0];
                [enc setBytes:&params length:sizeof(OpticalHeroParams) atIndex:1];
                [enc setBuffer:h->buf_instances       offset:0 atIndex:2];
                [enc setBuffer:h->buf_meshes          offset:0 atIndex:3];
                [enc setBuffer:h->buf_verts_3d        offset:0 atIndex:4];
                [enc setBuffer:h->buf_tris_3d         offset:0 atIndex:5];
                [enc setBuffer:h->buf_vnorms_3d       offset:0 atIndex:6];
                [enc setBuffer:h->buf_vnorm_tris      offset:0 atIndex:7];
                [enc setBuffer:h->buf_opt_mat_meta    offset:0 atIndex:8];
                [enc setBuffer:h->buf_opt_spec_params offset:0 atIndex:9];
                [enc setBuffer:h->buf_opt_xyz_weights offset:0 atIndex:10];
                [enc setBuffer:imp_buf                offset:0 atIndex:11];
                [enc setBuffer:buf_coords             offset:0 atIndex:12];
                [enc setBuffer:buf_mean               offset:0 atIndex:13];
                [enc setBuffer:buf_var                offset:0 atIndex:14];
                [enc setBuffer:buf_rays               offset:0 atIndex:15];
                [enc setBuffer:h->buf_inst_tfs        offset:0 atIndex:16];
                [enc dispatchThreads:MTLSizeMake(cur_tile, 1, 1) threadsPerThreadgroup:tgSize];
                [enc endEncoding];

                Py_BEGIN_ALLOW_THREADS
                [cmd commit];
                [cmd waitUntilCompleted];
                Py_END_ALLOW_THREADS

                if (cmd.status != MTLCommandBufferStatusCompleted) {
                    std::string msg = "Metal hero4 optical command buffer execution failed";
                    if (cmd.error) {
                        msg += ": ";
                        msg += [[cmd.error localizedDescription] UTF8String];
                    }
                    Py_DECREF(coords_arr);
                    Py_DECREF(out_mean);
                    Py_DECREF(out_var);
                    PyErr_SetString(PyExc_RuntimeError, msg.c_str());
                    return nullptr;
                }

                const float *bm = (const float *)[buf_mean contents];
                const float *bv = (const float *)[buf_var contents];
                const uint32_t *br = (const uint32_t *)[buf_rays contents];

                for (uint32_t i = 0; i < cur_tile; ++i) {
                    total_rays += (uint64_t)br[i];
                }

                size_t n_vals = (size_t)cur_tile * 3u;
                size_t base_v = (size_t)t_off * 3u;
                if (done_spp == 0u) {
                    for (size_t j = 0; j < n_vals; ++j) {
                        mean_ptr[base_v + j] = (double)bm[j];
                        var_ptr[base_v + j]  = (double)bv[j];
                    }
                } else {
                    double na = (double)done_spp;
                    double nb = (double)cur_spp;
                    double n_tot = na + nb;
                    double na_m1 = (na > 1.0) ? (na - 1.0) : 0.0;
                    double nb_m1 = (nb > 1.0) ? (nb - 1.0) : 0.0;
                    double inv_nm1 = (n_tot > 1.0) ? (1.0 / (n_tot - 1.0)) : 0.0;
                    double na_nb_over_n = (na * nb) / n_tot;
                    for (size_t j = 0; j < n_vals; ++j) {
                        size_t idx = base_v + j;
                        double d = (double)bm[j] - mean_ptr[idx];
                        mean_ptr[idx] += d * (nb / n_tot);
                        double m2 = var_ptr[idx] * na_m1 + (double)bv[j] * nb_m1 + d * d * na_nb_over_n;
                        var_ptr[idx] = m2 * inv_nm1;
                    }
                }
                done_spp += cur_spp;
            }
        }

        Py_DECREF(coords_arr);
        PyObject *rays_py = PyLong_FromUnsignedLongLong((unsigned long long)total_rays);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }
}

static bool ensure_stokes_psos(MetalSceneHandle *h, const char *shader_src) {
    if (h->pso_obs0d_stokes != nil && h->pso_pinhole_stokes != nil) return true;
    NSError *err = nil;
    NSString *srcStr = [NSString stringWithUTF8String:shader_src];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.fastMathEnabled = YES;
    id<MTLLibrary> lib = [h->device newLibraryWithSource:srcStr options:opts error:&err];
    if (!lib) {
        PyErr_Format(PyExc_RuntimeError, "Failed to compile stokes_trace.metal: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
        return false;
    }
    std::string pso_err;
    h->pso_obs0d_stokes = compile_pso(h->device, lib, "render_observer0d_stokes", pso_err);
    if (!h->pso_obs0d_stokes) {
        PyErr_Format(PyExc_RuntimeError, "Failed to create render_observer0d_stokes PSO: %s", pso_err.c_str());
        return false;
    }
    h->pso_pinhole_stokes = compile_pso(h->device, lib, "render_pinhole_stokes", pso_err);
    if (!h->pso_pinhole_stokes) {
        PyErr_Format(PyExc_RuntimeError, "Failed to create render_pinhole_stokes PSO: %s", pso_err.c_str());
        return false;
    }
    return true;
}

static void fill_stokes_common_params(MetalSceneHandle *h, StokesParams &p, PyObject *obs_dict,
                                      const float *ref3, const float *m16) {
    memset(&p, 0, sizeof(StokesParams));
    p.bins             = (uint32_t)PyLong_AsLong(PyDict_GetItemString(obs_dict, "bins"));
    p.max_depth        = (uint32_t)PyLong_AsLong(PyDict_GetItemString(obs_dict, "max_depth"));
    p.min_wavelength   = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "min_wavelength"));
    p.max_wavelength   = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "max_wavelength"));
    p.delta_wavelength = (p.max_wavelength - p.min_wavelength) / (float)p.bins;
    p.seed             = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "seed"));

    p.has_plasma    = h->has_plasma;
    p.n_lines       = h->spec_n_lines;
    p.has_continuum = h->spec_has_cont;
    p.has_bfield    = h->spec_has_bfield;
    p.grid_dim      = h->grid_dim;
    p.bgrid_dim     = h->bgrid_dim;
    p.cyl_r_out     = h->cyl_r_out;
    p.cyl_z_min     = h->cyl_z_min;
    p.cyl_z_max     = h->cyl_z_max;
    p.mesh_r_min    = h->mesh_r_min;
    p.mesh_r_max    = h->mesh_r_max;
    p.mesh_z_min    = h->mesh_z_min;
    p.mesh_z_max    = h->mesh_z_max;
    p.w2p_row0      = h->w2p_row0;
    p.w2p_row1      = h->w2p_row1;
    p.w2p_row2      = h->w2p_row2;

    p.det_ref_axis = simd_make_float4(ref3[0], ref3[1], ref3[2], 0.0f);
    p.det_m0 = simd_make_float4(m16[0],  m16[1],  m16[2],  m16[3]);
    p.det_m1 = simd_make_float4(m16[4],  m16[5],  m16[6],  m16[7]);
    p.det_m2 = simd_make_float4(m16[8],  m16[9],  m16[10], m16[11]);
    p.det_m3 = simd_make_float4(m16[12], m16[13], m16[14], m16[15]);
}

static void bind_stokes_buffers(id<MTLComputeCommandEncoder> enc, MetalSceneHandle *h,
                                const StokesParams &p, id<MTLBuffer> out_buf) {
    id<MTLBuffer> dummy = h->buf_materials;
    [enc setAccelerationStructure:h->tlas atBufferIndex:0];
    [enc setBytes:&p length:sizeof(StokesParams) atIndex:1];
    [enc setBuffer:h->buf_instances  offset:0 atIndex:2];
    [enc setBuffer:h->buf_meshes     offset:0 atIndex:3];
    [enc setBuffer:h->buf_verts_3d   offset:0 atIndex:4];
    [enc setBuffer:h->buf_tris_3d    offset:0 atIndex:5];
    [enc setBuffer:h->buf_vnorms_3d  offset:0 atIndex:6];
    [enc setBuffer:h->buf_vnorm_tris offset:0 atIndex:7];
    [enc setBuffer:h->buf_materials  offset:0 atIndex:8];
    [enc setBuffer:h->buf_nk_table   offset:0 atIndex:9];
    [enc setBuffer:(h->buf_grid_off     ?: dummy) offset:0 atIndex:10];
    [enc setBuffer:(h->buf_grid_tris    ?: dummy) offset:0 atIndex:11];
    [enc setBuffer:(h->buf_verts_2d     ?: dummy) offset:0 atIndex:12];
    [enc setBuffer:(h->buf_tris_2d      ?: dummy) offset:0 atIndex:13];
    [enc setBuffer:(h->buf_line_meta    ?: dummy) offset:0 atIndex:14];
    [enc setBuffer:(h->buf_line_rad_sig ?: dummy) offset:0 atIndex:15];
    [enc setBuffer:(h->buf_line_vel     ?: dummy) offset:0 atIndex:16];
    [enc setBuffer:(h->buf_tri_bfield   ?: dummy) offset:0 atIndex:17];
    [enc setBuffer:(h->buf_tri_cont     ?: dummy) offset:0 atIndex:18];
    [enc setBuffer:(h->buf_tri_flags    ?: dummy) offset:0 atIndex:19];
    [enc setBuffer:out_buf offset:0 atIndex:20];
    if (h->blasArray && h->blasArray.count > 0) {
        for (id<MTLAccelerationStructure> blas in h->blasArray) {
            [enc useResource:blas usage:MTLResourceUsageRead];
        }
    }
}

static PyObject *py_render_observer0d_stokes(PyObject *self, PyObject *args) {
    @autoreleasepool {
        PyObject *capsule = nullptr;
        const char *shader_src = nullptr;
        PyObject *obs_dict = nullptr;
        PyObject *ref_obj = nullptr;
        PyObject *mueller_obj = nullptr;
        if (!PyArg_ParseTuple(args, "OsOOO", &capsule, &shader_src, &obs_dict, &ref_obj, &mueller_obj)) {
            return nullptr;
        }
        auto *h = get_metal_scene_handle(capsule);
        if (!h) return nullptr;
        if (!ensure_stokes_psos(h, shader_src)) return nullptr;

        PyArrayObject *ref_arr = (PyArrayObject *)PyArray_FROM_OTF(ref_obj, NPY_FLOAT32, NPY_ARRAY_C_CONTIGUOUS);
        PyArrayObject *m_arr   = (PyArrayObject *)PyArray_FROM_OTF(mueller_obj, NPY_FLOAT32, NPY_ARRAY_C_CONTIGUOUS);
        if (!ref_arr || !m_arr) { Py_XDECREF(ref_arr); Py_XDECREF(m_arr); return nullptr; }

        StokesParams p;
        fill_stokes_common_params(h, p, obs_dict, (const float *)PyArray_DATA(ref_arr), (const float *)PyArray_DATA(m_arr));
        Py_DECREF(ref_arr); Py_DECREF(m_arr);

        uint32_t total_samples = (uint32_t)PyLong_AsLong(PyDict_GetItemString(obs_dict, "total_samples"));
        p.obs_is_fibre = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "obs_is_fibre"));
        PyObject *orig = PyDict_GetItemString(obs_dict, "origin");
        PyObject *right = PyDict_GetItemString(obs_dict, "right");
        PyObject *up = PyDict_GetItemString(obs_dict, "up");
        PyObject *fwd = PyDict_GetItemString(obs_dict, "forward");
        float rad = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "radius"));
        float cos_max = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "cos_max"));
        float sens = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "sensitivity"));
        p.obs_origin_a = simd_make_float4((float)PyFloat_AsDouble(PyTuple_GetItem(orig, 0)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(orig, 1)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(orig, 2)), rad);
        p.obs_right_b  = simd_make_float4((float)PyFloat_AsDouble(PyTuple_GetItem(right, 0)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(right, 1)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(right, 2)), cos_max);
        p.obs_up_c     = simd_make_float4((float)PyFloat_AsDouble(PyTuple_GetItem(up, 0)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(up, 1)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(up, 2)), 0.0f);
        p.obs_fwd_sens = simd_make_float4((float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 0)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 1)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 2)), sens);

        uint32_t bins = p.bins;
        uint32_t batch = std::min(total_samples, 1024u);
        size_t out_bytes = (size_t)batch * 4u * bins * sizeof(float);
        id<MTLBuffer> out_buf = [h->device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        npy_intp dims[2] = {4, (npy_intp)bins};
        PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(2, dims, NPY_FLOAT64, 0);
        PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(2, dims, NPY_FLOAT64, 0);
        double *mean_p = (double *)PyArray_DATA(out_mean);
        double *m2_p   = (double *)PyArray_DATA(out_var);
        uint64_t count = 0;

        for (uint32_t off = 0; off < total_samples; off += batch) {
            uint32_t cur = std::min(batch, total_samples - off);
            p.cur_samples = cur;
            p.sample_offset = off;

            id<MTLCommandBuffer> cb = [h->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:h->pso_obs0d_stokes];
            bind_stokes_buffers(enc, h, p, out_buf);
            NSUInteger tg = std::min((NSUInteger)64, h->pso_obs0d_stokes.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreads:MTLSizeMake(cur, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float *raw = (const float *)[out_buf contents];
            size_t row_len = 4u * bins;
            for (uint32_t s = 0; s < cur; ++s) {
                ++count;
                const float *r = raw + (size_t)s * row_len;
                for (size_t i = 0; i < row_len; ++i) {
                    double v = (double)r[i];
                    double d = v - mean_p[i];
                    mean_p[i] += d / (double)count;
                    m2_p[i]   += d * (v - mean_p[i]);
                }
            }
        }
        if (count > 1) {
            for (size_t i = 0; i < 4u * bins; ++i) m2_p[i] /= (double)(count - 1);
        }
        PyObject *ret = PyTuple_Pack(2, (PyObject *)out_mean, (PyObject *)out_var);
        Py_DECREF(out_mean); Py_DECREF(out_var);
        return ret;
    }
}

static PyObject *py_render_pinhole_stokes(PyObject *self, PyObject *args) {
    @autoreleasepool {
        PyObject *capsule = nullptr;
        const char *shader_src = nullptr;
        PyObject *cam_dict = nullptr;
        PyObject *ref_obj = nullptr;
        PyObject *mueller_obj = nullptr;
        if (!PyArg_ParseTuple(args, "OsOOO", &capsule, &shader_src, &cam_dict, &ref_obj, &mueller_obj)) {
            return nullptr;
        }
        auto *h = get_metal_scene_handle(capsule);
        if (!h) return nullptr;
        if (!ensure_stokes_psos(h, shader_src)) return nullptr;

        PyArrayObject *ref_arr = (PyArrayObject *)PyArray_FROM_OTF(ref_obj, NPY_FLOAT32, NPY_ARRAY_C_CONTIGUOUS);
        PyArrayObject *m_arr   = (PyArrayObject *)PyArray_FROM_OTF(mueller_obj, NPY_FLOAT32, NPY_ARRAY_C_CONTIGUOUS);
        if (!ref_arr || !m_arr) { Py_XDECREF(ref_arr); Py_XDECREF(m_arr); return nullptr; }

        StokesParams p;
        fill_stokes_common_params(h, p, cam_dict, (const float *)PyArray_DATA(ref_arr), (const float *)PyArray_DATA(m_arr));
        Py_DECREF(ref_arr); Py_DECREF(m_arr);

        p.nx = (uint32_t)PyLong_AsLong(PyDict_GetItemString(cam_dict, "nx"));
        p.ny = (uint32_t)PyLong_AsLong(PyDict_GetItemString(cam_dict, "ny"));
        p.cur_samples = (uint32_t)PyLong_AsLong(PyDict_GetItemString(cam_dict, "total_samples"));
        p.sample_offset = 0;

        PyObject *orig = PyDict_GetItemString(cam_dict, "origin");
        PyObject *right = PyDict_GetItemString(cam_dict, "right");
        PyObject *up = PyDict_GetItemString(cam_dict, "up");
        PyObject *fwd = PyDict_GetItemString(cam_dict, "forward");
        float sx = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_x"));
        float sy = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_start_y"));
        float dp = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "image_delta"));
        float sens = (float)PyFloat_AsDouble(PyDict_GetItemString(cam_dict, "sensitivity"));

        p.obs_origin_a = simd_make_float4((float)PyFloat_AsDouble(PyTuple_GetItem(orig, 0)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(orig, 1)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(orig, 2)), sx);
        p.obs_right_b  = simd_make_float4((float)PyFloat_AsDouble(PyTuple_GetItem(right, 0)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(right, 1)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(right, 2)), sy);
        p.obs_up_c     = simd_make_float4((float)PyFloat_AsDouble(PyTuple_GetItem(up, 0)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(up, 1)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(up, 2)), dp);
        p.obs_fwd_sens = simd_make_float4((float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 0)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 1)),
                                          (float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 2)), sens);

        uint32_t total_px = p.nx * p.ny;
        size_t out_elems = (size_t)total_px * 4u * p.bins;
        id<MTLBuffer> out_buf = [h->device newBufferWithLength:out_elems * sizeof(float) options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [h->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:h->pso_pinhole_stokes];
        bind_stokes_buffers(enc, h, p, out_buf);
        NSUInteger tg = std::min((NSUInteger)64, h->pso_pinhole_stokes.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(total_px, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        npy_intp dims[4] = {(npy_intp)p.nx, (npy_intp)p.ny, 4, (npy_intp)p.bins};
        PyArrayObject *out_mean = (PyArrayObject *)PyArray_EMPTY(4, dims, NPY_FLOAT64, 0);
        double *dst = (double *)PyArray_DATA(out_mean);
        const float *src = (const float *)[out_buf contents];
        for (size_t i = 0; i < out_elems; ++i) dst[i] = (double)src[i];
        return (PyObject *)out_mean;
    }
}

static PyMethodDef MetalBackendMethods[] = {
    {"is_available", py_is_available, METH_NOARGS, "Return True if Apple Metal ray tracing is available."},
    {"device_info", py_device_info, METH_NOARGS, "Return Metal GPU device information dict."},
    {"build_scene", py_build_scene, METH_VARARGS, "Compile shaders and build Metal BLAS/TLAS scene handle."},
    {"update_channels", py_update_channels, METH_VARARGS, "Update material NK offsets/table and plasma channel emissivity in-place."},
    {"upload_spectral_data", py_upload_spectral_data, METH_VARARGS, "Compile spectral shader lazily and upload full-res NK + Doppler/Zeeman line & continuum tables."},
    {"upload_optical_data", py_upload_optical_data, METH_VARARGS, "Compile optical shader lazily and upload importance spheres + per-slice optical material table."},
    {"upload_optical_spectrum", py_upload_optical_spectrum, METH_VARARGS, "Compile optical shader lazily and upload full-spectrum material table + CIE XYZ weights for Hero-Wavelength tracing."},
    {"render_pinhole_power", py_render_pinhole_power, METH_VARARGS, "Run Metal ray-tracing kernel for PinholeCamera."},
    {"render_pinhole_spectral", py_render_pinhole_spectral, METH_VARARGS, "Run 2D imaging spectroscopy Metal kernel for PinholeCamera (SpectralRadiancePipeline2D / SpectralPowerPipeline2D)."},
    {"render_pinhole_optical_mono", py_render_pinhole_optical_mono, METH_VARARGS, "Run dispersive optical Metal kernel for PinholeCamera (Dielectric / Emitter / RGBPipeline2D)."},
    {"render_pinhole_optical_hero4", py_render_pinhole_optical_hero4, METH_VARARGS, "Run 4-bin Hero-Wavelength spectral optical Metal kernel for RGBPipeline2D."},
    {"render_observer0d", py_render_observer0d, METH_VARARGS, "Run Metal ray-tracing kernel for FibreOptic / SightLine (0D / Polychromator)."},
    {"render_observer0d_spectral", py_render_observer0d_spectral, METH_VARARGS, "Run full high-resolution spectral Metal kernel (Spectrometer / Doppler / Zeeman)."},
    {"render_fan_spectral", py_render_fan_spectral, METH_VARARGS, "Run batched multi-chord high-resolution spectral Metal kernel for a fan of FibreOptic/SightLine observers."},
    {"render_observer0d_stokes", py_render_observer0d_stokes, METH_VARARGS, "Run polarized Stokes-Mueller 0D Metal kernel."},
    {"render_pinhole_stokes", py_render_pinhole_stokes, METH_VARARGS, "Run polarized Stokes-Mueller 2D PinholeCamera Metal kernel."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef metalbackendmodule = {
    PyModuleDef_HEAD_INIT,
    "_metal_backend",
    "Apple Metal hardware ray-tracing backend for CHERAB/Raysect.",
    -1,
    MetalBackendMethods
};

PyMODINIT_FUNC PyInit__metal_backend(void) {
    import_array();
    return PyModule_Create(&metalbackendmodule);
}
