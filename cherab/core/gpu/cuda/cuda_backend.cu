#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include "cuda_math.cuh"
#include "cuda_bvh.cuh"
#include "cuda_plasma_kernels.cuh"
#include "cuda_spectral_kernels.cuh"
#include "cuda_optical_kernels.cuh"
#include "cuda_stokes_kernels.cuh"

using namespace cherab_cuda;

namespace {

struct CudaBuffer {
    void  *ptr = nullptr;
    size_t capacity = 0;

    CudaBuffer() = default;
    ~CudaBuffer() { reset(); }
    CudaBuffer(const CudaBuffer &) = delete;
    CudaBuffer &operator=(const CudaBuffer &) = delete;

    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            capacity = 0;
        }
    }

    cudaError_t ensure(size_t nbytes) {
        if (nbytes < 16u) nbytes = 16u;
        if (ptr && capacity >= nbytes) return cudaSuccess;
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            capacity = 0;
        }
        cudaError_t err = cudaMalloc(&ptr, nbytes);
        if (err == cudaSuccess) {
            capacity = nbytes;
        }
        return err;
    }

    cudaError_t upload(const void *data, size_t nbytes) {
        if (nbytes == 0 || data == nullptr) {
            cudaError_t err = ensure(16u);
            if (err != cudaSuccess) return err;
            return cudaMemset(ptr, 0, 16u);
        }
        cudaError_t err = ensure(nbytes);
        if (err != cudaSuccess) return err;
        return cudaMemcpy(ptr, data, nbytes, cudaMemcpyHostToDevice);
    }

    cudaError_t download(void *dst, size_t nbytes) const {
        if (nbytes == 0 || dst == nullptr) return cudaSuccess;
        return cudaMemcpy(dst, ptr, nbytes, cudaMemcpyDeviceToHost);
    }

    template <typename T>
    T *as() { return static_cast<T *>(ptr); }

    template <typename T>
    const T *as() const { return static_cast<const T *>(ptr); }
};

struct CudaSceneHandle {
    pid_t creator_pid = getpid();
    int device_id = 0;

    // 2-level SAH BVH device buffers
    CudaBuffer buf_tlas_nodes;
    CudaBuffer buf_tlas_inst_indices;
    CudaBuffer buf_tlas_instances;
    CudaBuffer buf_blas_nodes;
    CudaBuffer buf_blas_prim_indices;
    uint32_t   has_tlas = 0u;

    // Common scene buffers
    CudaBuffer buf_instances;
    CudaBuffer buf_inst_tfs;
    CudaBuffer buf_meshes;
    CudaBuffer buf_verts_3d;
    CudaBuffer buf_tris_3d;
    CudaBuffer buf_vnorms_3d;
    CudaBuffer buf_vnorm_tris;
    CudaBuffer buf_materials;
    CudaBuffer buf_nk_table;

    std::vector<MaterialInfo> host_materials;

    // Axisymmetric 2D plasma mesh buffers
    CudaBuffer buf_verts_2d;
    CudaBuffer buf_tris_2d;
    CudaBuffer buf_nbrs_2d;
    CudaBuffer buf_tri_emiss;
    CudaBuffer buf_grid_off;
    CudaBuffer buf_grid_tris;
    CudaBuffer buf_bedge_p01;
    CudaBuffer buf_bedge_nc;
    CudaBuffer buf_bedge_tri;
    CudaBuffer buf_bgrid_off;
    CudaBuffer buf_bgrid_edges;

    // Persistent reusable scratch device buffers
    CudaBuffer scratch_coords;
    CudaBuffer scratch_mean;
    CudaBuffer scratch_var;
    CudaBuffer scratch_rays;
    CudaBuffer scratch_spectra;
    CudaBuffer scratch_filter_mat;
    CudaBuffer scratch_filter_spans;
    CudaBuffer scratch_chords;
    CudaBuffer scratch_scale;

    // Phase 2 full-resolution spectral buffers
    CudaBuffer buf_line_meta;
    CudaBuffer buf_line_rad_sig;
    CudaBuffer buf_line_vel;
    CudaBuffer buf_tri_bfield;
    CudaBuffer buf_tri_cont;
    CudaBuffer buf_tri_flags;
    CudaBuffer buf_beam_blob;
    uint32_t   spec_n_lines    = 0u;
    uint32_t   spec_has_cont   = 0u;
    uint32_t   spec_has_bfield = 0u;
    uint32_t   spec_n_beams    = 0u;
    bool       spectral_ready  = false;

    // Phase 3 general optical / dispersive RGB buffers
    CudaBuffer buf_opt_materials;
    CudaBuffer buf_opt_mat_meta;
    CudaBuffer buf_opt_spec_params;
    CudaBuffer buf_opt_xyz_weights;
    CudaBuffer buf_imp_spheres;
    uint32_t   n_imp_spheres   = 0u;
    uint32_t   opt_spec_n_bins = 0u;
    bool       optical_mono_ready  = false;
    bool       optical_hero4_ready = false;

    uint32_t has_plasma  = 0u;
    uint32_t grid_dim    = 1u;
    uint32_t bgrid_dim   = 1u;
    float    cyl_r_out   = 0.0f;
    float    cyl_r_in    = 0.0f;
    float    cyl_z_min   = 0.0f;
    float    cyl_z_max   = 0.0f;
    float    mesh_r_min  = 0.0f;
    float    mesh_r_max  = 0.0f;
    float    mesh_z_min  = 0.0f;
    float    mesh_z_max  = 0.0f;
    float4   w2p_row0    = {1.0f, 0.0f, 0.0f, 0.0f};
    float4   w2p_row1    = {0.0f, 1.0f, 0.0f, 0.0f};
    float4   w2p_row2    = {0.0f, 0.0f, 1.0f, 0.0f};

    BVHAccelView accel_view() const {
        BVHAccelView v;
        v.tlas_nodes        = buf_tlas_nodes.as<BVHNode>();
        v.tlas_inst_indices = buf_tlas_inst_indices.as<uint32_t>();
        v.tlas_instances    = buf_tlas_instances.as<TLASInstance>();
        v.blas_nodes        = buf_blas_nodes.as<BVHNode>();
        v.blas_prim_indices = buf_blas_prim_indices.as<uint32_t>();
        v.meshes            = buf_meshes.as<MeshInfo>();
        v.verts_3d          = buf_verts_3d.as<float3>();
        v.tris_3d           = buf_tris_3d.as<uint3>();
        v.has_tlas          = has_tlas;
        return v;
    }
};

static const char *kCudaSceneCapsuleName = "cherab.core.gpu.CudaScene";

static void cuda_scene_destructor(PyObject *capsule) {
    auto *h = static_cast<CudaSceneHandle *>(
        PyCapsule_GetPointer(capsule, kCudaSceneCapsuleName)
    );
    // Never release CUDA device handles inherited across fork() in a child process.
    if (!h || h->creator_pid != getpid()) {
        return;
    }
    cudaSetDevice(h->device_id);
    delete h;
}

static CudaSceneHandle *get_cuda_scene_handle(PyObject *capsule) {
    auto *h = static_cast<CudaSceneHandle *>(
        PyCapsule_GetPointer(capsule, kCudaSceneCapsuleName)
    );
    if (!h) return nullptr;
    if (h->creator_pid != getpid()) {
        PyErr_SetString(
            PyExc_RuntimeError,
            "CudaScene handle was created in a parent process and cannot be used after fork()."
        );
        return nullptr;
    }
    cudaError_t err = cudaSetDevice(h->device_id);
    if (err != cudaSuccess) {
        PyErr_Format(
            PyExc_RuntimeError,
            "cudaSetDevice(%d) failed: %s",
            h->device_id,
            cudaGetErrorString(err)
        );
        return nullptr;
    }
    return h;
}

static PyArrayObject *as_contig(PyObject *obj, int typenum) {
    return (PyArrayObject *)PyArray_FROM_OTF(obj, typenum, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
}

static bool check_cuda(cudaError_t err, const char *ctx, std::string &err_out) {
    if (err == cudaSuccess) return true;
    err_out = std::string(ctx) + ": " + cudaGetErrorString(err);
    return false;
}

static bool check_cuda_py(cudaError_t err, const char *ctx) {
    if (err == cudaSuccess) return true;
    std::string msg = std::string(ctx) + ": " + cudaGetErrorString(err);
    PyErr_SetString(PyExc_RuntimeError, msg.c_str());
    return false;
}

static void fill_scene_params(GPUParams &params, const CudaSceneHandle *h) {
    params.has_plasma  = h->has_plasma;
    params.grid_dim    = h->grid_dim;
    params.cyl_r_out   = h->cyl_r_out;
    params.cyl_r_in    = h->cyl_r_in;
    params.cyl_z_min   = h->cyl_z_min;
    params.cyl_z_max   = h->cyl_z_max;
    params.bgrid_dim   = h->bgrid_dim;
    params.pad0        = 0u;
    params.mesh_r_min  = h->mesh_r_min;
    params.mesh_r_max  = h->mesh_r_max;
    params.mesh_z_min  = h->mesh_z_min;
    params.mesh_z_max  = h->mesh_z_max;
    params.w2p_row0    = h->w2p_row0;
    params.w2p_row1    = h->w2p_row1;
    params.w2p_row2    = h->w2p_row2;
}

static PyObject *py_is_available(PyObject *self, PyObject *args) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err == cudaSuccess && count > 0) {
        Py_RETURN_TRUE;
    }
    (void)cudaGetLastError();
    Py_RETURN_FALSE;
}

static PyObject *py_device_info(PyObject *self, PyObject *args) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        Py_RETURN_NONE;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        Py_RETURN_NONE;
    }

    PyObject *d = PyDict_New();
    PyObject *name = PyUnicode_FromString(prop.name);
    PyObject *rt = PyBool_FromLong(1);
    PyObject *max_t = PyLong_FromLong((long)prop.maxThreadsPerBlock);
    PyObject *unified = PyBool_FromLong(prop.unifiedAddressing ? 1 : 0);
    std::string cc_str = std::to_string(prop.major) + "." + std::to_string(prop.minor);
    PyObject *cc = PyUnicode_FromString(cc_str.c_str());
    double mem_gb = double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    PyObject *mem = PyFloat_FromDouble(std::round(mem_gb * 100.0) / 100.0);
    PyObject *sms = PyLong_FromLong((long)prop.multiProcessorCount);
    PyObject *backend = PyUnicode_FromString("cuda");

    PyDict_SetItemString(d, "name", name);
    PyDict_SetItemString(d, "supports_raytracing", rt);
    PyDict_SetItemString(d, "max_threads_per_group", max_t);
    PyDict_SetItemString(d, "unified_memory", unified);
    PyDict_SetItemString(d, "compute_capability", cc);
    PyDict_SetItemString(d, "total_memory_gb", mem);
    PyDict_SetItemString(d, "multiprocessor_count", sms);
    PyDict_SetItemString(d, "backend", backend);

    Py_DECREF(name); Py_DECREF(rt); Py_DECREF(max_t); Py_DECREF(unified);
    Py_DECREF(cc); Py_DECREF(mem); Py_DECREF(sms); Py_DECREF(backend);
    return d;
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
            args, "zOOOOOOOOO",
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
    (void)shader_src;

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        PyErr_SetString(PyExc_RuntimeError, "No CUDA GPU device is available.");
        return nullptr;
    }

    auto *h = new CudaSceneHandle();
    if (cudaGetDevice(&h->device_id) != cudaSuccess) h->device_id = 0;

    // 1. Concatenate unique meshes
    Py_ssize_t n_meshes = PyList_Size(mesh_list_obj);
    std::vector<MeshInfo> mesh_infos;
    std::vector<uint32_t> mesh_tri_counts;
    mesh_infos.reserve((size_t)n_meshes);
    mesh_tri_counts.reserve((size_t)n_meshes);

    std::vector<float>    all_verts_3d;
    std::vector<uint32_t> all_tris_3d;
    std::vector<float>    all_vnorms_3d;
    std::vector<uint32_t> all_vnorm_tris;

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
        mi.vertex_offset    = (uint32_t)(all_verts_3d.size() / 3u);
        mi.tri_offset       = (uint32_t)(all_tris_3d.size() / 3u);
        mi.vnorm_offset     = (uint32_t)(all_vnorms_3d.size() / 3u);
        mi.vnorm_tri_offset = (uint32_t)(all_vnorm_tris.size() / 3u);

        const float *vptr = (const float *)PyArray_DATA(v_arr);
        const uint32_t *tptr = (const uint32_t *)PyArray_DATA(t_arr);
        all_verts_3d.insert(all_verts_3d.end(), vptr, vptr + (size_t)nv * 3u);
        all_tris_3d.insert(all_tris_3d.end(), tptr, tptr + (size_t)nt * 3u);

        if (vn_obj != Py_None && vt_obj != Py_None) {
            PyArrayObject *vn_arr = as_contig(vn_obj, NPY_FLOAT32);
            PyArrayObject *vt_arr = as_contig(vt_obj, NPY_UINT32);
            if (!vn_arr || !vt_arr) {
                Py_XDECREF(vn_arr); Py_XDECREF(vt_arr);
                Py_DECREF(v_arr); Py_DECREF(t_arr);
                delete h;
                return nullptr;
            }
            uint32_t nvn = (uint32_t)PyArray_DIM(vn_arr, 0);
            uint32_t nvt = (uint32_t)PyArray_DIM(vt_arr, 0);
            const float *vnptr = (const float *)PyArray_DATA(vn_arr);
            const uint32_t *vtptr = (const uint32_t *)PyArray_DATA(vt_arr);
            all_vnorms_3d.insert(all_vnorms_3d.end(), vnptr, vnptr + (size_t)nvn * 3u);
            all_vnorm_tris.insert(all_vnorm_tris.end(), vtptr, vtptr + (size_t)nvt * 3u);
            Py_DECREF(vn_arr);
            Py_DECREF(vt_arr);
        }

        mesh_infos.push_back(mi);
        mesh_tri_counts.push_back(nt);
        Py_DECREF(v_arr);
        Py_DECREF(t_arr);
    }

    // 2. Build InstanceInfos & 2-level SAH BVH on host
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

    std::vector<InstanceInfo> inst_infos(n_inst);
    std::vector<uint32_t>     inst_mesh_ids(n_inst);
    for (uint32_t i = 0; i < n_inst; ++i) {
        uint32_t mesh_id = meta_ptr[i * 4u + 0u];
        uint32_t mat_id  = meta_ptr[i * 4u + 1u];
        uint32_t smooth  = meta_ptr[i * 4u + 2u];
        uint32_t has_vn  = meta_ptr[i * 4u + 3u];
        inst_mesh_ids[i] = mesh_id;

        const float *nm = nmat_ptr + (size_t)i * 9u;
        InstanceInfo info;
        info.mesh_id      = mesh_id;
        info.material_id  = mat_id;
        info.smoothing    = smooth;
        info.has_vnormals = has_vn;
        info.nmat_row0    = make_f4(nm[0], nm[1], nm[2], 0.0f);
        info.nmat_row1    = make_f4(nm[3], nm[4], nm[5], 0.0f);
        info.nmat_row2    = make_f4(nm[6], nm[7], nm[8], 0.0f);
        inst_infos[i] = info;
    }

    HostBVHBuildResult bvh;
    Py_BEGIN_ALLOW_THREADS
    bvh = build_scene_bvh(
        mesh_infos, mesh_tri_counts, all_verts_3d, all_tris_3d,
        tf_ptr, inst_mesh_ids.data(), n_inst
    );
    Py_END_ALLOW_THREADS

    h->has_tlas = bvh.has_tlas;

    bool up_ok =
        check_cuda_py(h->buf_tlas_nodes.upload(bvh.tlas_nodes.data(), bvh.tlas_nodes.size() * sizeof(BVHNode)), "upload tlas_nodes") &&
        check_cuda_py(h->buf_tlas_inst_indices.upload(bvh.tlas_inst_indices.data(), bvh.tlas_inst_indices.size() * sizeof(uint32_t)), "upload tlas_inst_indices") &&
        check_cuda_py(h->buf_tlas_instances.upload(bvh.tlas_instances.data(), bvh.tlas_instances.size() * sizeof(TLASInstance)), "upload tlas_instances") &&
        check_cuda_py(h->buf_blas_nodes.upload(bvh.blas_nodes.data(), bvh.blas_nodes.size() * sizeof(BVHNode)), "upload blas_nodes") &&
        check_cuda_py(h->buf_blas_prim_indices.upload(bvh.blas_prim_indices.data(), bvh.blas_prim_indices.size() * sizeof(uint32_t)), "upload blas_prim_indices") &&
        check_cuda_py(h->buf_inst_tfs.upload(tf_ptr, (size_t)n_inst * 12u * sizeof(float)), "upload inst_tfs") &&
        check_cuda_py(h->buf_instances.upload(inst_infos.data(), inst_infos.size() * sizeof(InstanceInfo)), "upload instances") &&
        check_cuda_py(h->buf_meshes.upload(mesh_infos.data(), mesh_infos.size() * sizeof(MeshInfo)), "upload meshes") &&
        check_cuda_py(h->buf_verts_3d.upload(all_verts_3d.data(), all_verts_3d.size() * sizeof(float)), "upload verts_3d") &&
        check_cuda_py(h->buf_tris_3d.upload(all_tris_3d.data(), all_tris_3d.size() * sizeof(uint32_t)), "upload tris_3d") &&
        check_cuda_py(h->buf_vnorms_3d.upload(all_vnorms_3d.data(), all_vnorms_3d.size() * sizeof(float)), "upload vnorms_3d") &&
        check_cuda_py(h->buf_vnorm_tris.upload(all_vnorm_tris.data(), all_vnorm_tris.size() * sizeof(uint32_t)), "upload vnorm_tris");

    Py_DECREF(tf_arr); Py_DECREF(nmat_arr); Py_DECREF(meta_arr);
    if (!up_ok) {
        delete h;
        return nullptr;
    }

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
    up_ok =
        check_cuda_py(h->buf_materials.upload(h->host_materials.data(), h->host_materials.size() * sizeof(MaterialInfo)), "upload materials") &&
        check_cuda_py(h->buf_nk_table.upload(PyArray_DATA(nk_arr), (size_t)PyArray_NBYTES(nk_arr)), "upload nk_table");
    Py_DECREF(mt_arr); Py_DECREF(mr_arr); Py_DECREF(mno_arr); Py_DECREF(nk_arr);
    if (!up_ok) {
        delete h;
        return nullptr;
    }

    // 4. Upload Axisymmetric 2D Plasma Mesh (optional)
    if (plasma_dict != Py_None && PyDict_Check(plasma_dict)) {
        h->has_plasma = 1u;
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

        up_ok =
            check_cuda_py(h->buf_verts_2d.upload(PyArray_DATA(v2), (size_t)PyArray_NBYTES(v2)), "upload verts_2d") &&
            check_cuda_py(h->buf_tris_2d.upload(PyArray_DATA(t2), (size_t)PyArray_NBYTES(t2)), "upload tris_2d") &&
            check_cuda_py(h->buf_nbrs_2d.upload(PyArray_DATA(n2), (size_t)PyArray_NBYTES(n2)), "upload nbrs_2d") &&
            check_cuda_py(h->buf_tri_emiss.upload(PyArray_DATA(em), (size_t)PyArray_NBYTES(em)), "upload tri_emiss") &&
            check_cuda_py(h->buf_grid_off.upload(PyArray_DATA(go), (size_t)PyArray_NBYTES(go)), "upload grid_off") &&
            check_cuda_py(h->buf_grid_tris.upload(PyArray_DATA(gt), (size_t)PyArray_NBYTES(gt)), "upload grid_tris") &&
            check_cuda_py(h->buf_bedge_p01.upload(PyArray_DATA(bp), (size_t)PyArray_NBYTES(bp)), "upload bedge_p01") &&
            check_cuda_py(h->buf_bedge_nc.upload(PyArray_DATA(bn), (size_t)PyArray_NBYTES(bn)), "upload bedge_nc") &&
            check_cuda_py(h->buf_bedge_tri.upload(PyArray_DATA(bt), (size_t)PyArray_NBYTES(bt)), "upload bedge_tri") &&
            check_cuda_py(h->buf_bgrid_off.upload(PyArray_DATA(bgo), (size_t)PyArray_NBYTES(bgo)), "upload bgrid_off") &&
            check_cuda_py(h->buf_bgrid_edges.upload(PyArray_DATA(bge), (size_t)PyArray_NBYTES(bge)), "upload bgrid_edges");

        const float *wp = (const float *)PyArray_DATA(w2p);
        h->w2p_row0 = make_f4(wp[0], wp[1], wp[2], wp[3]);
        h->w2p_row1 = make_f4(wp[4], wp[5], wp[6], wp[7]);
        h->w2p_row2 = make_f4(wp[8], wp[9], wp[10], wp[11]);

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
        if (!up_ok) {
            delete h;
            return nullptr;
        }
    } else {
        h->has_plasma = 0u;
        h->buf_verts_2d.upload(nullptr, 0);
        h->buf_tris_2d.upload(nullptr, 0);
        h->buf_nbrs_2d.upload(nullptr, 0);
        h->buf_tri_emiss.upload(nullptr, 0);
        h->buf_grid_off.upload(nullptr, 0);
        h->buf_grid_tris.upload(nullptr, 0);
        h->buf_bedge_p01.upload(nullptr, 0);
        h->buf_bedge_nc.upload(nullptr, 0);
        h->buf_bedge_tri.upload(nullptr, 0);
        h->buf_bgrid_off.upload(nullptr, 0);
        h->buf_bgrid_edges.upload(nullptr, 0);
    }

    return PyCapsule_New(h, kCudaSceneCapsuleName, cuda_scene_destructor);
}

static PyObject *py_update_channels(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *nk_offsets_obj = nullptr;
    PyObject *nk_table_obj = nullptr;
    PyObject *emiss_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &capsule, &nk_offsets_obj, &nk_table_obj, &emiss_obj)) {
        return nullptr;
    }

    auto *h = get_cuda_scene_handle(capsule);
    if (!h) return nullptr;

    if (nk_offsets_obj != Py_None) {
        PyArrayObject *mno = as_contig(nk_offsets_obj, NPY_UINT32);
        if (!mno) return nullptr;
        uint32_t n_mats = (uint32_t)PyArray_DIM(mno, 0);
        const uint32_t *mno_p = (const uint32_t *)PyArray_DATA(mno);
        if (n_mats == h->host_materials.size()) {
            for (uint32_t i = 0; i < n_mats; ++i) {
                h->host_materials[i].nk_offset = mno_p[i];
            }
            if (!check_cuda_py(h->buf_materials.upload(h->host_materials.data(), n_mats * sizeof(MaterialInfo)), "update materials")) {
                Py_DECREF(mno);
                return nullptr;
            }
        }
        Py_DECREF(mno);
    }

    if (nk_table_obj != Py_None) {
        PyArrayObject *nk = as_contig(nk_table_obj, NPY_FLOAT32);
        if (!nk) return nullptr;
        bool ok = check_cuda_py(h->buf_nk_table.upload(PyArray_DATA(nk), (size_t)PyArray_NBYTES(nk)), "update nk_table");
        Py_DECREF(nk);
        if (!ok) return nullptr;
    }

    if (emiss_obj != Py_None) {
        PyArrayObject *em = as_contig(emiss_obj, NPY_FLOAT32);
        if (!em) return nullptr;
        bool ok = check_cuda_py(h->buf_tri_emiss.upload(PyArray_DATA(em), (size_t)PyArray_NBYTES(em)), "update tri_emiss");
        Py_DECREF(em);
        if (!ok) return nullptr;
    }

    Py_RETURN_NONE;
}

static PyObject *py_render_pinhole_power(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *cam_dict = nullptr;
    PyObject *scale_obj = nullptr;
    uint32_t batch_spp = 32u;

    if (!PyArg_ParseTuple(args, "OOO|I", &capsule, &cam_dict, &scale_obj, &batch_spp)) {
        return nullptr;
    }

    auto *h = get_cuda_scene_handle(capsule);
    if (!h) return nullptr;

    PyArrayObject *cs_arr = as_contig(scale_obj, NPY_FLOAT32);
    if (!cs_arr) return nullptr;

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

    params.cam_origin_sx = make_f4(po[0], po[1], po[2], image_start_x);
    params.cam_right_sy  = make_f4(pr[0], pr[1], pr[2], image_start_y);
    params.cam_up_delta  = make_f4(pu[0], pu[1], pu[2], image_delta);
    params.cam_fwd_sens  = make_f4(pf[0], pf[1], pf[2], sensitivity);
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

    bool ok =
        check_cuda_py(h->scratch_scale.upload(PyArray_DATA(cs_arr), (size_t)PyArray_NBYTES(cs_arr)), "upload chan_scale") &&
        check_cuda_py(h->scratch_mean.ensure(n_vals * sizeof(float)), "alloc pinhole mean") &&
        check_cuda_py(h->scratch_var.ensure(n_vals * sizeof(float)), "alloc pinhole var") &&
        check_cuda_py(h->scratch_rays.ensure(n_pix * sizeof(uint32_t)), "alloc pinhole rays");
    Py_DECREF(cs_arr);
    if (!ok) return nullptr;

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

    if (nx == 0u || ny == 0u || total_spp == 0u) {
        PyObject *rays_py = PyLong_FromUnsignedLongLong(0ull);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }

    std::vector<float>    host_mean(n_vals);
    std::vector<float>    host_var(n_vals);
    std::vector<uint32_t> host_rays(n_pix);

    dim3 block(8u, 8u, 1u);
    dim3 grid((nx + 7u) / 8u, (ny + 7u) / 8u, 1u);
    BVHAccelView accel = h->accel_view();

    uint64_t total_rays = 0;
    uint32_t done_spp = 0;
    if (batch_spp == 0u) batch_spp = 32u;

    while (done_spp < total_spp) {
        uint32_t cur_spp = total_spp - done_spp;
        if (cur_spp > batch_spp) cur_spp = batch_spp;

        params.spp = cur_spp;
        params.sample_offset = done_spp;

        cudaError_t err = cudaSuccess;
        Py_BEGIN_ALLOW_THREADS
        if (n_ch == 1u) {
            render_pinhole_power_mono<<<grid, block>>>(
                accel, params,
                h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
                h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
                h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
                h->buf_materials.as<MaterialInfo>(), h->buf_nk_table.as<float2>(),
                h->scratch_scale.as<float>(),
                h->buf_verts_2d.as<float2>(), h->buf_tris_2d.as<int3>(), h->buf_nbrs_2d.as<int3>(),
                h->buf_tri_emiss.as<float>(), h->buf_grid_off.as<uint32_t>(), h->buf_grid_tris.as<int32_t>(),
                h->buf_bedge_p01.as<float4>(), h->buf_bedge_nc.as<float4>(), h->buf_bedge_tri.as<int32_t>(),
                h->buf_bgrid_off.as<uint32_t>(), h->buf_bgrid_edges.as<int32_t>(),
                h->scratch_mean.as<float>(), h->scratch_var.as<float>(), h->scratch_rays.as<uint32_t>()
            );
        } else {
            render_pinhole_power_multi<<<grid, block>>>(
                accel, params,
                h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
                h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
                h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
                h->buf_materials.as<MaterialInfo>(), h->buf_nk_table.as<float2>(),
                h->scratch_scale.as<float>(),
                h->buf_verts_2d.as<float2>(), h->buf_tris_2d.as<int3>(), h->buf_nbrs_2d.as<int3>(),
                h->buf_tri_emiss.as<float>(), h->buf_grid_off.as<uint32_t>(), h->buf_grid_tris.as<int32_t>(),
                h->buf_bedge_p01.as<float4>(), h->buf_bedge_nc.as<float4>(), h->buf_bedge_tri.as<int32_t>(),
                h->buf_bgrid_off.as<uint32_t>(), h->buf_bgrid_edges.as<int32_t>(),
                h->scratch_mean.as<float>(), h->scratch_var.as<float>(), h->scratch_rays.as<uint32_t>()
            );
        }
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaDeviceSynchronize();
        if (err == cudaSuccess) err = h->scratch_mean.download(host_mean.data(), n_vals * sizeof(float));
        if (err == cudaSuccess) err = h->scratch_var.download(host_var.data(), n_vals * sizeof(float));
        if (err == cudaSuccess) err = h->scratch_rays.download(host_rays.data(), n_pix * sizeof(uint32_t));
        Py_END_ALLOW_THREADS

        if (!check_cuda_py(err, "CUDA pinhole power kernel failed")) {
            Py_DECREF(out_mean); Py_DECREF(out_var);
            return nullptr;
        }

        for (size_t p = 0; p < n_pix; ++p) total_rays += (uint64_t)host_rays[p];

        if (done_spp == 0u) {
            for (size_t i = 0; i < n_vals; ++i) {
                mean_ptr[i] = (double)host_mean[i];
                var_ptr[i]  = (double)host_var[i];
            }
        } else {
            double na = (double)done_spp;
            double nb = (double)cur_spp;
            double n_tot = na + nb;
            double inv_n = 1.0 / n_tot;
            double na_nb_over_n = (na * nb) * inv_n;
            double inv_nm1 = 1.0 / (n_tot - 1.0);
            double na_m1 = (done_spp > 1u) ? (na - 1.0) : 0.0;
            double nb_m1 = (cur_spp > 1u) ? (nb - 1.0) : 0.0;
            for (size_t i = 0; i < n_vals; ++i) {
                double ma = mean_ptr[i];
                double mb = (double)host_mean[i];
                double delta = mb - ma;
                mean_ptr[i] = ma + delta * (nb * inv_n);
                double m2 = var_ptr[i] * na_m1 + (double)host_var[i] * nb_m1 + delta * delta * na_nb_over_n;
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

static PyObject *py_render_observer0d(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *obs_dict = nullptr;
    PyObject *scale_obj = nullptr;
    uint32_t batch_samples = 32768u;

    if (!PyArg_ParseTuple(args, "OOO|I", &capsule, &obs_dict, &scale_obj, &batch_samples)) {
        return nullptr;
    }

    auto *h = get_cuda_scene_handle(capsule);
    if (!h) return nullptr;

    PyArrayObject *cs_arr = as_contig(scale_obj, NPY_FLOAT32);
    if (!cs_arr) return nullptr;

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

    params.cam_origin_sx = make_f4(po[0], po[1], po[2], fibre_radius);
    params.cam_right_sy  = make_f4(pr[0], pr[1], pr[2], fibre_cos_max);
    params.cam_up_delta  = make_f4(pu[0], pu[1], pu[2], 0.0f);
    params.cam_fwd_sens  = make_f4(pf[0], pf[1], pf[2], sensitivity);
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
    if (batch_samples == 0u) batch_samples = 32768u;
    uint32_t max_batch = (total_samples < batch_samples) ? total_samples : batch_samples;
    if (max_batch == 0u) max_batch = 1u;

    bool ok =
        check_cuda_py(h->scratch_scale.upload(PyArray_DATA(cs_arr), (size_t)PyArray_NBYTES(cs_arr)), "upload chan_scale") &&
        check_cuda_py(h->scratch_mean.ensure((size_t)max_batch * (size_t)n_out * sizeof(float)), "alloc obs0d samples") &&
        check_cuda_py(h->scratch_rays.ensure((size_t)max_batch * sizeof(uint32_t)), "alloc obs0d rays");
    Py_DECREF(cs_arr);
    if (!ok) return nullptr;

    std::vector<float>    host_samples((size_t)max_batch * (size_t)n_out);
    std::vector<uint32_t> host_rays((size_t)max_batch);
    std::vector<double>   mean(n_out, 0.0);
    std::vector<double>   m2(n_out, 0.0);

    BVHAccelView accel = h->accel_view();
    uint64_t total_rays = 0;
    uint32_t done = 0;

    while (done < total_samples) {
        uint32_t cur = total_samples - done;
        if (cur > max_batch) cur = max_batch;

        params.nx = cur;
        params.sample_offset = done;

        dim3 block(128u, 1u, 1u);
        dim3 grid((cur + 127u) / 128u, 1u, 1u);

        cudaError_t err = cudaSuccess;
        Py_BEGIN_ALLOW_THREADS
        if (n_ch == 1u) {
            render_observer0d_mono<<<grid, block>>>(
                accel, params,
                h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
                h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
                h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
                h->buf_materials.as<MaterialInfo>(), h->buf_nk_table.as<float2>(),
                h->scratch_scale.as<float>(),
                h->buf_verts_2d.as<float2>(), h->buf_tris_2d.as<int3>(), h->buf_nbrs_2d.as<int3>(),
                h->buf_tri_emiss.as<float>(), h->buf_grid_off.as<uint32_t>(), h->buf_grid_tris.as<int32_t>(),
                h->buf_bedge_p01.as<float4>(), h->buf_bedge_nc.as<float4>(), h->buf_bedge_tri.as<int32_t>(),
                h->buf_bgrid_off.as<uint32_t>(), h->buf_bgrid_edges.as<int32_t>(),
                h->scratch_mean.as<float>(), h->scratch_rays.as<uint32_t>()
            );
        } else {
            render_observer0d_multi<<<grid, block>>>(
                accel, params,
                h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
                h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
                h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
                h->buf_materials.as<MaterialInfo>(), h->buf_nk_table.as<float2>(),
                h->scratch_scale.as<float>(),
                h->buf_verts_2d.as<float2>(), h->buf_tris_2d.as<int3>(), h->buf_nbrs_2d.as<int3>(),
                h->buf_tri_emiss.as<float>(), h->buf_grid_off.as<uint32_t>(), h->buf_grid_tris.as<int32_t>(),
                h->buf_bedge_p01.as<float4>(), h->buf_bedge_nc.as<float4>(), h->buf_bedge_tri.as<int32_t>(),
                h->buf_bgrid_off.as<uint32_t>(), h->buf_bgrid_edges.as<int32_t>(),
                h->scratch_mean.as<float>(), h->scratch_rays.as<uint32_t>()
            );
        }
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaDeviceSynchronize();
        if (err == cudaSuccess) err = h->scratch_mean.download(host_samples.data(), (size_t)cur * (size_t)n_out * sizeof(float));
        if (err == cudaSuccess) err = h->scratch_rays.download(host_rays.data(), (size_t)cur * sizeof(uint32_t));
        Py_END_ALLOW_THREADS

        if (!check_cuda_py(err, "CUDA 0D observer kernel failed")) return nullptr;

        for (uint32_t i = 0; i < cur; ++i) {
            total_rays += (uint64_t)host_rays[i];
            double n_f = (double)(done + i + 1u);
            const float *row = host_samples.data() + (size_t)i * (size_t)n_out;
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

static PyObject *py_upload_spectral_data(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    const char *spectral_shader_src = nullptr;
    PyObject *nk_offsets_obj = nullptr;
    PyObject *nk_table_obj = nullptr;
    PyObject *spec_dict = nullptr;
    PyObject *beam_dict = Py_None;

    if (!PyArg_ParseTuple(
            args, "OzOOO|O",
            &capsule, &spectral_shader_src, &nk_offsets_obj, &nk_table_obj, &spec_dict, &beam_dict)) {
        return nullptr;
    }
    (void)spectral_shader_src;

    auto *h = get_cuda_scene_handle(capsule);
    if (!h) return nullptr;

    if (nk_offsets_obj != Py_None) {
        PyArrayObject *mno = as_contig(nk_offsets_obj, NPY_UINT32);
        if (!mno) return nullptr;
        uint32_t n_mats = (uint32_t)PyArray_DIM(mno, 0);
        const uint32_t *mno_p = (const uint32_t *)PyArray_DATA(mno);
        if (n_mats == h->host_materials.size()) {
            for (uint32_t i = 0; i < n_mats; ++i) {
                h->host_materials[i].nk_offset = mno_p[i];
            }
            if (!check_cuda_py(h->buf_materials.upload(h->host_materials.data(), n_mats * sizeof(MaterialInfo)), "upload spectral materials")) {
                Py_DECREF(mno);
                return nullptr;
            }
        }
        Py_DECREF(mno);
    }

    if (nk_table_obj != Py_None) {
        PyArrayObject *nk = as_contig(nk_table_obj, NPY_FLOAT32);
        if (!nk) return nullptr;
        bool ok = check_cuda_py(h->buf_nk_table.upload(PyArray_DATA(nk), (size_t)PyArray_NBYTES(nk)), "upload spectral nk_table");
        Py_DECREF(nk);
        if (!ok) return nullptr;
    }

    if (spec_dict != Py_None && PyDict_Check(spec_dict)) {
        uint32_t n_lines = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(spec_dict, "n_lines"));
        h->spec_n_lines    = n_lines;
        h->spec_has_cont   = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(spec_dict, "has_continuum"));
        h->spec_has_bfield = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(spec_dict, "has_bfield"));

        PyArrayObject *lwl  = as_contig(PyDict_GetItemString(spec_dict, "line_wavelengths"), NPY_FLOAT32);
        PyArrayObject *lt   = as_contig(PyDict_GetItemString(spec_dict, "line_types"), NPY_UINT32);
        PyArrayObject *lp   = as_contig(PyDict_GetItemString(spec_dict, "line_pols"), NPY_UINT32);
        PyArrayObject *la   = as_contig(PyDict_GetItemString(spec_dict, "line_alphas"), NPY_FLOAT32);
        PyArrayObject *lrs  = as_contig(PyDict_GetItemString(spec_dict, "line_rad_sigma"), NPY_FLOAT32);
        PyArrayObject *lv   = as_contig(PyDict_GetItemString(spec_dict, "line_vel"), NPY_FLOAT32);
        PyArrayObject *bf   = as_contig(PyDict_GetItemString(spec_dict, "tri_bfield"), NPY_FLOAT32);
        PyArrayObject *cont = as_contig(PyDict_GetItemString(spec_dict, "tri_cont"), NPY_FLOAT32);
        PyArrayObject *tfl  = as_contig(PyDict_GetItemString(spec_dict, "tri_flags"), NPY_UINT8);

        size_t n_meta = (n_lines > 0u) ? (size_t)n_lines : 1u;
        std::vector<LineMeta> metas(n_meta);
        const float    *wl_p = (const float *)PyArray_DATA(lwl);
        const uint32_t *lt_p = (const uint32_t *)PyArray_DATA(lt);
        const uint32_t *lp_p = (const uint32_t *)PyArray_DATA(lp);
        const float    *la_p = (const float *)PyArray_DATA(la);
        for (size_t i = 0; i < n_meta; ++i) {
            metas[i] = {wl_p[i], lt_p[i], lp_p[i], la_p[i]};
        }

        bool ok =
            check_cuda_py(h->buf_line_meta.upload(metas.data(), metas.size() * sizeof(LineMeta)), "upload line_meta") &&
            check_cuda_py(h->buf_line_rad_sig.upload(PyArray_DATA(lrs), (size_t)PyArray_NBYTES(lrs)), "upload line_rad_sig") &&
            check_cuda_py(h->buf_line_vel.upload(PyArray_DATA(lv), (size_t)PyArray_NBYTES(lv)), "upload line_vel") &&
            check_cuda_py(h->buf_tri_bfield.upload(PyArray_DATA(bf), (size_t)PyArray_NBYTES(bf)), "upload tri_bfield") &&
            check_cuda_py(h->buf_tri_cont.upload(PyArray_DATA(cont), (size_t)PyArray_NBYTES(cont)), "upload tri_cont") &&
            check_cuda_py(h->buf_tri_flags.upload(PyArray_DATA(tfl), (size_t)PyArray_NBYTES(tfl)), "upload tri_flags");

        Py_DECREF(lwl); Py_DECREF(lt); Py_DECREF(lp); Py_DECREF(la);
        Py_DECREF(lrs); Py_DECREF(lv); Py_DECREF(bf); Py_DECREF(cont); Py_DECREF(tfl);
        if (!ok) return nullptr;
    } else {
        h->spec_n_lines    = 0u;
        h->spec_has_cont   = 0u;
        h->spec_has_bfield = 0u;
        h->buf_line_meta.upload(nullptr, 0);
        h->buf_line_rad_sig.upload(nullptr, 0);
        h->buf_line_vel.upload(nullptr, 0);
        h->buf_tri_bfield.upload(nullptr, 0);
        h->buf_tri_cont.upload(nullptr, 0);
        h->buf_tri_flags.upload(nullptr, 0);
    }

    if (beam_dict != Py_None && PyDict_Check(beam_dict)) {
        uint32_t n_beams = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(beam_dict, "n_beams"));
        h->spec_n_beams = n_beams;
        PyArrayObject *bblob = as_contig(PyDict_GetItemString(beam_dict, "beam_blob"), NPY_FLOAT32);
        if (!bblob) return nullptr;
        bool ok = check_cuda_py(h->buf_beam_blob.upload(PyArray_DATA(bblob), (size_t)PyArray_NBYTES(bblob)), "upload beam_blob");
        Py_DECREF(bblob);
        if (!ok) return nullptr;
    } else {
        h->spec_n_beams = 0u;
        h->buf_beam_blob.upload(nullptr, 0);
    }

    h->spectral_ready = true;
    Py_RETURN_NONE;
}

static bool execute_spectral_chords(
    CudaSceneHandle *h,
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
    bool use_filters = (fmat_arr != nullptr);
    uint32_t n_filters = use_filters ? (uint32_t)PyArray_DIM(fmat_arr, 0) : 0u;

    uint32_t total_samples = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "total_samples"));
    uint32_t bins          = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(obs_dict, "bins"));
    uint32_t n_out         = use_filters ? n_filters : bins;
    n_out_ref = n_out;

    if (n_chords == 0u || total_samples == 0u || n_out == 0u) {
        out_mean_all.assign((size_t)n_chords * (size_t)n_out, 0.0);
        out_var_all.assign((size_t)n_chords * (size_t)n_out, 0.0);
        out_rays_per_chord.assign(n_chords, 0ull);
        return true;
    }

    SpectralParams params;
    memset(&params, 0, sizeof(params));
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

    out_mean_all.assign((size_t)n_chords * (size_t)n_out, 0.0);
    out_var_all.assign((size_t)n_chords * (size_t)n_out, 0.0);
    out_rays_per_chord.assign(n_chords, 0ull);

    if (use_filters) {
        const double *fmat_ptr = (const double *)PyArray_DATA(fmat_arr);
        size_t fmat_n = (size_t)n_filters * (size_t)bins;
        std::vector<float> fm_host(fmat_n);
        std::vector<uint2> fs_host(n_filters);
        for (uint32_t c = 0; c < n_filters; ++c) {
            uint32_t j0 = bins, j1 = 0;
            const double *row = fmat_ptr + (size_t)c * (size_t)bins;
            float *dst_row = fm_host.data() + (size_t)c * (size_t)bins;
            for (uint32_t j = 0; j < bins; ++j) {
                double v = row[j];
                dst_row[j] = (float)v;
                if (v != 0.0) {
                    if (j < j0) j0 = j;
                    if (j + 1u > j1) j1 = j + 1u;
                }
            }
            fs_host[c] = make_u2(j0, j1);
        }
        if (!check_cuda(h->scratch_filter_mat.upload(fm_host.data(), fm_host.size() * sizeof(float)), "upload filter_mat", err_out)) return false;
        if (!check_cuda(h->scratch_filter_spans.upload(fs_host.data(), fs_host.size() * sizeof(uint2)), "upload filter_spans", err_out)) return false;
    }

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

    if (!check_cuda(h->scratch_chords.ensure((size_t)max_chord_tile * sizeof(ChordGeom)), "alloc chords", err_out)) return false;
    if (!check_cuda(h->scratch_spectra.ensure((size_t)max_chord_tile * (size_t)max_batch * (size_t)bins * sizeof(float)), "alloc spectra", err_out)) return false;
    if (!check_cuda(h->scratch_rays.ensure((size_t)max_chord_tile * (size_t)max_batch * sizeof(uint32_t)), "alloc rays", err_out)) return false;
    if (!check_cuda(h->scratch_mean.ensure((size_t)max_chord_tile * (size_t)n_out * sizeof(float)), "alloc batch_mean", err_out)) return false;
    if (!check_cuda(h->scratch_var.ensure((size_t)max_chord_tile * (size_t)n_out * sizeof(float)), "alloc batch_sm2", err_out)) return false;

    std::vector<float>    host_bm((size_t)max_chord_tile * (size_t)n_out);
    std::vector<float>    host_sm2((size_t)max_chord_tile * (size_t)n_out);
    std::vector<uint32_t> host_rays((size_t)max_chord_tile * (size_t)max_batch);

    // Pack 4 warps/block for bins <= 1024 or bins > 4096 to maximize V100S SM occupancy
    bool use_shared = (bins <= SHARED_SPEC_MAX_BINS);
    uint32_t warps_per_block = (!use_shared || bins <= 1024u) ? 4u : 1u;
    uint32_t shared_stride_floats = use_shared ? ((bins + 3u) & ~3u) : 4u;
    size_t smem_bytes = use_shared ? ((size_t)warps_per_block * (size_t)shared_stride_floats * sizeof(float)) : 16u;
    if (smem_bytes < 16u) smem_bytes = 16u;

    dim3 traceBlock(32u, warps_per_block, 1u);
    dim3 redBlock(32u, 8u, 1u);
    BVHAccelView accel = h->accel_view();

    uint32_t base_seed = params.seed;
    double inv_nm1 = (total_samples > 1u) ? (1.0 / (double)(total_samples - 1u)) : 0.0;

    for (uint32_t c_off = 0; c_off < n_chords; c_off += max_chord_tile) {
        uint32_t cur_chords = n_chords - c_off;
        if (cur_chords > max_chord_tile) cur_chords = max_chord_tile;

        if (!check_cuda(h->scratch_chords.upload(chords.data() + c_off, (size_t)cur_chords * sizeof(ChordGeom)), "upload chords", err_out)) return false;
        params.n_chords = cur_chords;
        params.seed     = base_seed ^ (c_off * 1664525u);

        size_t n_tile_vals = (size_t)cur_chords * (size_t)n_out;
        std::vector<double> tile_mean(n_tile_vals, 0.0);
        std::vector<double> tile_m2(n_tile_vals, 0.0);

        dim3 redGridUnfilt((bins + 31u) / 32u, cur_chords, 1u);
        dim3 redGridFilt(n_filters > 0u ? n_filters : 1u, cur_chords, 1u);

        uint32_t done = 0;
        while (done < total_samples) {
            uint32_t cur = total_samples - done;
            if (cur > max_batch) cur = max_batch;

            params.cur_samples   = cur;
            params.sample_offset = done;

            dim3 traceGrid((cur + warps_per_block - 1u) / warps_per_block, cur_chords, 1u);
            ReduceSpectraParams rparams = {cur, bins, n_filters, cur_chords};

            cudaError_t err = cudaSuccess;
            Py_BEGIN_ALLOW_THREADS
            render_observer0d_spectral<<<traceGrid, traceBlock, smem_bytes>>>(
                accel, params,
                h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
                h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
                h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
                h->buf_materials.as<MaterialInfo>(), h->buf_nk_table.as<float2>(),
                h->buf_verts_2d.as<float2>(), h->buf_tris_2d.as<int3>(), h->buf_nbrs_2d.as<int3>(),
                h->buf_grid_off.as<uint32_t>(), h->buf_grid_tris.as<int32_t>(),
                h->buf_bedge_p01.as<float4>(), h->buf_bedge_nc.as<float4>(), h->buf_bedge_tri.as<int32_t>(),
                h->buf_bgrid_off.as<uint32_t>(), h->buf_bgrid_edges.as<int32_t>(),
                h->buf_line_meta.as<LineMeta>(), h->buf_line_rad_sig.as<float4>(),
                h->buf_line_vel.as<float4>(), h->buf_tri_bfield.as<float4>(),
                h->buf_tri_cont.as<float>(),
                h->scratch_spectra.as<float>(), h->scratch_rays.as<uint32_t>(),
                h->buf_tri_flags.as<uint8_t>(), h->scratch_chords.as<ChordGeom>(),
                h->buf_beam_blob.as<float4>(), shared_stride_floats
            );
            err = cudaGetLastError();
            if (err == cudaSuccess) {
                if (!use_filters) {
                    reduce_spectra_stats<<<redGridUnfilt, redBlock>>>(
                        rparams, h->scratch_spectra.as<float>(),
                        h->scratch_mean.as<float>(), h->scratch_var.as<float>()
                    );
                } else {
                    reduce_spectra_filtered<<<redGridFilt, redBlock>>>(
                        rparams, h->scratch_spectra.as<float>(),
                        h->scratch_filter_mat.as<float>(), h->scratch_filter_spans.as<uint2>(),
                        h->scratch_mean.as<float>(), h->scratch_var.as<float>()
                    );
                }
                err = cudaGetLastError();
            }
            if (err == cudaSuccess) err = cudaDeviceSynchronize();
            if (err == cudaSuccess) err = h->scratch_mean.download(host_bm.data(), n_tile_vals * sizeof(float));
            if (err == cudaSuccess) err = h->scratch_var.download(host_sm2.data(), n_tile_vals * sizeof(float));
            if (err == cudaSuccess) err = h->scratch_rays.download(host_rays.data(), (size_t)cur_chords * (size_t)cur * sizeof(uint32_t));
            Py_END_ALLOW_THREADS

            if (!check_cuda(err, "CUDA spectral execution failed", err_out)) return false;

            for (uint32_t k = 0; k < cur_chords; ++k) {
                const uint32_t *rk = host_rays.data() + (size_t)k * (size_t)cur;
                uint64_t rsum = 0;
                for (uint32_t i = 0; i < cur; ++i) rsum += (uint64_t)rk[i];
                out_rays_per_chord[c_off + k] += rsum;
            }

            if (done == 0u) {
                for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                    double sm2 = (double)host_sm2[idx];
                    tile_mean[idx] = (double)host_bm[idx];
                    tile_m2[idx]   = sm2 * sm2;
                }
            } else {
                double na = (double)done;
                double nb = (double)cur;
                double nt = na + nb;
                double nb_over_nt = nb / nt;
                double na_nb_over_nt = (na * nb) / nt;
                for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                    double sm2 = (double)host_sm2[idx];
                    double d = (double)host_bm[idx] - tile_mean[idx];
                    tile_mean[idx] += d * nb_over_nt;
                    tile_m2[idx]   += sm2 * sm2 + d * d * na_nb_over_nt;
                }
            }

            done += cur;
        }

        size_t dst_off = (size_t)c_off * (size_t)n_out;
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
    uint32_t batch_samples = 4096u;

    if (!PyArg_ParseTuple(args, "OO|OI", &capsule, &obs_dict, &filter_mat_obj, &batch_samples)) {
        return nullptr;
    }

    auto *h = get_cuda_scene_handle(capsule);
    if (!h || !h->spectral_ready) {
        PyErr_SetString(PyExc_RuntimeError, "Spectral CUDA pipeline not initialized; call upload_spectral_data first.");
        return nullptr;
    }

    PyArrayObject *fmat_arr = nullptr;
    if (filter_mat_obj != Py_None) {
        fmat_arr = as_contig(filter_mat_obj, NPY_FLOAT64);
        if (!fmat_arr) return nullptr;
    }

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
    cg.origin_rad = make_f4(po[0], po[1], po[2], fibre_radius);
    cg.right_cos  = make_f4(pr[0], pr[1], pr[2], fibre_cos_max);
    cg.up_type    = make_f4(pu[0], pu[1], pu[2], (obs_type == 1u) ? 1.0f : 0.0f);
    cg.fwd_sens   = make_f4(pf[0], pf[1], pf[2], sensitivity);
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
    if (n_out > 0u) {
        memcpy(PyArray_DATA(out_mean), mean_all.data(), (size_t)n_out * sizeof(double));
        memcpy(PyArray_DATA(out_var),  var_all.data(),  (size_t)n_out * sizeof(double));
    }

    PyObject *rays_py = PyLong_FromUnsignedLongLong((unsigned long long)rays_all[0]);
    PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
    Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
    return ret;
}

static PyObject *py_render_fan_spectral(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *chords_arr_obj = nullptr;
    PyObject *obs_dict = nullptr;
    PyObject *filter_mat_obj = Py_None;
    uint32_t batch_samples = 4096u;

    if (!PyArg_ParseTuple(args, "OOO|OI", &capsule, &chords_arr_obj, &obs_dict, &filter_mat_obj, &batch_samples)) {
        return nullptr;
    }

    auto *h = get_cuda_scene_handle(capsule);
    if (!h || !h->spectral_ready) {
        PyErr_SetString(PyExc_RuntimeError, "Spectral CUDA pipeline not initialized; call upload_spectral_data first.");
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

    std::vector<ChordGeom> chords(n_chords);
    const float *cp = (const float *)PyArray_DATA(ch_arr);
    for (uint32_t k = 0; k < n_chords; ++k) {
        const float *r = cp + (size_t)k * 16u;
        chords[k].origin_rad = make_f4(r[0],  r[1],  r[2],  r[3]);
        chords[k].right_cos  = make_f4(r[4],  r[5],  r[6],  r[7]);
        chords[k].up_type    = make_f4(r[8],  r[9],  r[10], r[11]);
        chords[k].fwd_sens   = make_f4(r[12], r[13], r[14], r[15]);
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

static PyObject *py_render_pinhole_spectral(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *cam_dict = nullptr;
    PyObject *coords_obj = nullptr;
    uint32_t batch_spp = 64u;
    PyObject *filter_mat_obj = Py_None;

    if (!PyArg_ParseTuple(args, "OOO|IO", &capsule, &cam_dict, &coords_obj, &batch_spp, &filter_mat_obj)) {
        return nullptr;
    }

    auto *h = get_cuda_scene_handle(capsule);
    if (!h || !h->spectral_ready) {
        PyErr_SetString(PyExc_RuntimeError, "Spectral CUDA pipeline not initialized; call upload_spectral_data first.");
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

    params.cam_origin_sx = make_f4(po[0], po[1], po[2], start_x);
    params.cam_right_sy  = make_f4(pr[0], pr[1], pr[2], start_y);
    params.cam_up_delta  = make_f4(pu[0], pu[1], pu[2], delta);
    params.cam_fwd_sens  = make_f4(pf[0], pf[1], pf[2], sens);
    Py_DECREF(c_orig); Py_DECREF(c_r); Py_DECREF(c_u); Py_DECREF(c_f);

    uint32_t total_spp = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "spp"));
    uint32_t bins      = (uint32_t)PyLong_AsUnsignedLong(PyDict_GetItemString(cam_dict, "bins"));
    uint32_t n_out     = use_filters ? n_filters : bins;

    npy_intp dim2[2] = {(npy_intp)total_tasks, (npy_intp)n_out};
    PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(2, dim2, NPY_FLOAT64, 0);
    PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(2, dim2, NPY_FLOAT64, 0);
    double *mean_ptr = (double *)PyArray_DATA(out_mean);
    double *var_ptr  = (double *)PyArray_DATA(out_var);

    if (total_tasks == 0u || total_spp == 0u || n_out == 0u) {
        Py_DECREF(coords_arr);
        Py_XDECREF(fmat_arr);
        PyObject *rays_py = PyLong_FromUnsignedLongLong(0ull);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }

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

    if (use_filters) {
        const double *fmat_ptr = (const double *)PyArray_DATA(fmat_arr);
        size_t fmat_n = (size_t)n_filters * (size_t)bins;
        std::vector<float> fm_host(fmat_n);
        std::vector<uint2> fs_host(n_filters);
        for (uint32_t c = 0; c < n_filters; ++c) {
            uint32_t j0 = bins, j1 = 0;
            const double *row = fmat_ptr + (size_t)c * (size_t)bins;
            float *dst_row = fm_host.data() + (size_t)c * (size_t)bins;
            for (uint32_t j = 0; j < bins; ++j) {
                double v = row[j];
                dst_row[j] = (float)v;
                if (v != 0.0) {
                    if (j < j0) j0 = j;
                    if (j + 1u > j1) j1 = j + 1u;
                }
            }
            fs_host[c] = make_u2(j0, j1);
        }
        Py_DECREF(fmat_arr);
        fmat_arr = nullptr;
        if (!check_cuda_py(h->scratch_filter_mat.upload(fm_host.data(), fm_host.size() * sizeof(float)), "upload filter_mat") ||
            !check_cuda_py(h->scratch_filter_spans.upload(fs_host.data(), fs_host.size() * sizeof(uint2)), "upload filter_spans")) {
            Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
            return nullptr;
        }
    }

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

    bool alloc_ok =
        check_cuda_py(h->scratch_coords.ensure((size_t)max_px_tile * 2u * sizeof(uint32_t)), "alloc coords") &&
        check_cuda_py(h->scratch_spectra.ensure((size_t)max_px_tile * (size_t)cur_batch_spp * (size_t)bins * sizeof(float)), "alloc spectra") &&
        check_cuda_py(h->scratch_rays.ensure((size_t)max_px_tile * (size_t)cur_batch_spp * sizeof(uint32_t)), "alloc rays") &&
        check_cuda_py(h->scratch_mean.ensure((size_t)max_px_tile * (size_t)n_out * sizeof(float)), "alloc batch_mean") &&
        check_cuda_py(h->scratch_var.ensure((size_t)max_px_tile * (size_t)n_out * sizeof(float)), "alloc batch_sm2");
    if (!alloc_ok) {
        Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
        return nullptr;
    }

    std::vector<float>    host_bm((size_t)max_px_tile * (size_t)n_out);
    std::vector<float>    host_sm2((size_t)max_px_tile * (size_t)n_out);
    std::vector<uint32_t> host_rays((size_t)max_px_tile * (size_t)cur_batch_spp);

    bool use_shared = (bins <= SHARED_SPEC_MAX_BINS);
    uint32_t warps_per_block = (!use_shared || bins <= 1024u) ? 4u : 1u;
    uint32_t shared_stride_floats = use_shared ? ((bins + 3u) & ~3u) : 4u;
    size_t smem_bytes = use_shared ? ((size_t)warps_per_block * (size_t)shared_stride_floats * sizeof(float)) : 16u;
    if (smem_bytes < 16u) smem_bytes = 16u;

    dim3 traceBlock(32u, warps_per_block, 1u);
    dim3 redBlock(32u, 8u, 1u);
    BVHAccelView accel = h->accel_view();

    double inv_nm1 = (total_spp > 1u) ? (1.0 / (double)(total_spp - 1u)) : 0.0;
    uint64_t total_rays = 0;

    for (uint32_t p_off = 0; p_off < total_tasks; p_off += max_px_tile) {
        uint32_t cur_px = total_tasks - p_off;
        if (cur_px > max_px_tile) cur_px = max_px_tile;
        if (!check_cuda_py(h->scratch_coords.upload(coords_ptr + (size_t)p_off * 2u, (size_t)cur_px * 2u * sizeof(uint32_t)), "upload coords")) {
            Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
            return nullptr;
        }

        params.n_chords = cur_px;
        size_t n_tile_vals = (size_t)cur_px * (size_t)n_out;
        std::vector<double> tile_mean(n_tile_vals, 0.0);
        std::vector<double> tile_m2(n_tile_vals, 0.0);

        dim3 redGridUnfilt((bins + 31u) / 32u, cur_px, 1u);
        dim3 redGridFilt(n_filters > 0u ? n_filters : 1u, cur_px, 1u);

        uint32_t done_spp = 0;
        while (done_spp < total_spp) {
            uint32_t cur_s = total_spp - done_spp;
            if (cur_s > cur_batch_spp) cur_s = cur_batch_spp;

            params.cur_samples   = cur_s;
            params.sample_offset = done_spp;

            dim3 traceGrid((cur_s + warps_per_block - 1u) / warps_per_block, cur_px, 1u);
            ReduceSpectraParams rparams = {cur_s, bins, n_filters, cur_px};

            cudaError_t err = cudaSuccess;
            Py_BEGIN_ALLOW_THREADS
            render_pinhole_spectral<<<traceGrid, traceBlock, smem_bytes>>>(
                accel, params,
                h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
                h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
                h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
                h->buf_materials.as<MaterialInfo>(), h->buf_nk_table.as<float2>(),
                h->buf_verts_2d.as<float2>(), h->buf_tris_2d.as<int3>(), h->buf_nbrs_2d.as<int3>(),
                h->buf_grid_off.as<uint32_t>(), h->buf_grid_tris.as<int32_t>(),
                h->buf_bedge_p01.as<float4>(), h->buf_bedge_nc.as<float4>(), h->buf_bedge_tri.as<int32_t>(),
                h->buf_bgrid_off.as<uint32_t>(), h->buf_bgrid_edges.as<int32_t>(),
                h->buf_line_meta.as<LineMeta>(), h->buf_line_rad_sig.as<float4>(),
                h->buf_line_vel.as<float4>(), h->buf_tri_bfield.as<float4>(),
                h->buf_tri_cont.as<float>(),
                h->scratch_spectra.as<float>(), h->scratch_rays.as<uint32_t>(),
                h->buf_tri_flags.as<uint8_t>(), h->scratch_coords.as<uint2>(),
                h->buf_beam_blob.as<float4>(), shared_stride_floats
            );
            err = cudaGetLastError();
            if (err == cudaSuccess) {
                if (!use_filters) {
                    reduce_spectra_stats<<<redGridUnfilt, redBlock>>>(
                        rparams, h->scratch_spectra.as<float>(),
                        h->scratch_mean.as<float>(), h->scratch_var.as<float>()
                    );
                } else {
                    reduce_spectra_filtered<<<redGridFilt, redBlock>>>(
                        rparams, h->scratch_spectra.as<float>(),
                        h->scratch_filter_mat.as<float>(), h->scratch_filter_spans.as<uint2>(),
                        h->scratch_mean.as<float>(), h->scratch_var.as<float>()
                    );
                }
                err = cudaGetLastError();
            }
            if (err == cudaSuccess) err = cudaDeviceSynchronize();
            if (err == cudaSuccess) err = h->scratch_mean.download(host_bm.data(), n_tile_vals * sizeof(float));
            if (err == cudaSuccess) err = h->scratch_var.download(host_sm2.data(), n_tile_vals * sizeof(float));
            if (err == cudaSuccess) err = h->scratch_rays.download(host_rays.data(), (size_t)cur_px * (size_t)cur_s * sizeof(uint32_t));
            Py_END_ALLOW_THREADS

            if (!check_cuda_py(err, "CUDA 2D spectral kernel failed")) {
                Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
                return nullptr;
            }

            size_t n_ray_slots = (size_t)cur_px * (size_t)cur_s;
            for (size_t i = 0; i < n_ray_slots; ++i) total_rays += (uint64_t)host_rays[i];

            if (done_spp == 0u) {
                for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                    double sm2 = (double)host_sm2[idx];
                    tile_mean[idx] = (double)host_bm[idx];
                    tile_m2[idx]   = sm2 * sm2;
                }
            } else {
                double na = (double)done_spp;
                double nb = (double)cur_s;
                double nt = na + nb;
                double nb_over_nt = nb / nt;
                double na_nb_over_nt = (na * nb) / nt;
                for (size_t idx = 0; idx < n_tile_vals; ++idx) {
                    double sm2 = (double)host_sm2[idx];
                    double d = (double)host_bm[idx] - tile_mean[idx];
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

static bool upload_importance_spheres(CudaSceneHandle *h, PyObject *imp_obj) {
    if (imp_obj == Py_None) {
        if (!h->buf_imp_spheres.ptr) {
            return check_cuda_py(h->buf_imp_spheres.upload(nullptr, 0), "init imp_spheres");
        }
        return true;
    }
    PyArrayObject *imp_arr = as_contig(imp_obj, NPY_FLOAT32);
    if (!imp_arr) return false;
    uint32_t n_imp = (PyArray_NDIM(imp_arr) == 2) ? (uint32_t)PyArray_DIM(imp_arr, 0) : 0u;
    h->n_imp_spheres = n_imp;
    bool ok = true;
    if (n_imp > 0u) {
        std::vector<ImportanceSphere> spheres(n_imp);
        const float *ip = (const float *)PyArray_DATA(imp_arr);
        for (uint32_t i = 0; i < n_imp; ++i) {
            const float *row = ip + (size_t)i * 6u;
            spheres[i].center_rad  = make_f4(row[0], row[1], row[2], row[3]);
            spheres[i].norm_weight = row[4];
            spheres[i].cdf         = row[5];
            spheres[i].pad0        = 0.0f;
            spheres[i].pad1        = 0.0f;
        }
        ok = check_cuda_py(h->buf_imp_spheres.upload(spheres.data(), spheres.size() * sizeof(ImportanceSphere)), "upload imp_spheres");
    } else {
        ok = check_cuda_py(h->buf_imp_spheres.upload(nullptr, 0), "upload empty imp_spheres");
    }
    Py_DECREF(imp_arr);
    return ok;
}

static PyObject *py_upload_optical_data(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    const char *optical_shader_src = nullptr;
    PyObject *imp_obj = nullptr;
    PyObject *mtypes_obj = nullptr;
    PyObject *mflags_obj = nullptr;
    PyObject *mparams_obj = nullptr;

    if (!PyArg_ParseTuple(
            args, "OzOOOO",
            &capsule, &optical_shader_src, &imp_obj, &mtypes_obj, &mflags_obj, &mparams_obj)) {
        return nullptr;
    }
    (void)optical_shader_src;

    auto *h = get_cuda_scene_handle(capsule);
    if (!h) return nullptr;

    if (!upload_importance_spheres(h, imp_obj)) return nullptr;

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
    bool ok = check_cuda_py(h->buf_opt_materials.upload(mats.data(), mats.size() * sizeof(OpticalMaterialInfo)), "upload opt_materials");
    Py_DECREF(mt); Py_DECREF(mf); Py_DECREF(mp);
    if (!ok) return nullptr;

    h->optical_mono_ready = true;
    Py_RETURN_NONE;
}

static PyObject *py_render_pinhole_optical_mono(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *cam_dict = nullptr;
    PyObject *coords_obj = nullptr;
    uint32_t batch_spp = 16u;
    uint32_t tile_pixels = 65536u;

    if (!PyArg_ParseTuple(args, "OOO|II", &capsule, &cam_dict, &coords_obj, &batch_spp, &tile_pixels)) {
        return nullptr;
    }

    auto *h = get_cuda_scene_handle(capsule);
    if (!h || !h->optical_mono_ready) {
        PyErr_SetString(PyExc_RuntimeError, "Optical CUDA pipeline not initialized; call upload_optical_data first.");
        return nullptr;
    }

    PyArrayObject *coords_arr = as_contig(coords_obj, NPY_UINT32);
    if (!coords_arr) return nullptr;
    uint32_t total_tasks = (uint32_t)PyArray_DIM(coords_arr, 0);
    const uint32_t *coords_ptr = (const uint32_t *)PyArray_DATA(coords_arr);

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

    params.cam_origin_sx = make_f4(po[0], po[1], po[2], start_x);
    params.cam_right_sy  = make_f4(pr[0], pr[1], pr[2], start_y);
    params.cam_up_delta  = make_f4(pu[0], pu[1], pu[2], delta);
    params.cam_fwd_sens  = make_f4(pf[0], pf[1], pf[2], sens);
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

    npy_intp dim1[1] = {(npy_intp)total_tasks};
    PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(1, dim1, NPY_FLOAT64, 0);
    PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(1, dim1, NPY_FLOAT64, 0);
    double *mean_ptr = (double *)PyArray_DATA(out_mean);
    double *var_ptr  = (double *)PyArray_DATA(out_var);

    if (total_tasks == 0u || total_spp == 0u) {
        Py_DECREF(coords_arr);
        PyObject *rays_py = PyLong_FromUnsignedLongLong(0ull);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }

    if (tile_pixels == 0u) tile_pixels = 65536u;
    uint32_t max_tile = (total_tasks < tile_pixels) ? total_tasks : tile_pixels;
    if (max_tile == 0u) max_tile = 1u;

    uint32_t max_spp_cap = 1048576u / max_tile;
    if (max_spp_cap < 1u) max_spp_cap = 1u;
    if (batch_spp == 0u || batch_spp > max_spp_cap) batch_spp = max_spp_cap;

    bool alloc_ok =
        check_cuda_py(h->scratch_coords.ensure((size_t)max_tile * 2u * sizeof(uint32_t)), "alloc coords") &&
        check_cuda_py(h->scratch_mean.ensure((size_t)max_tile * sizeof(float)), "alloc opt mean") &&
        check_cuda_py(h->scratch_var.ensure((size_t)max_tile * sizeof(float)), "alloc opt var") &&
        check_cuda_py(h->scratch_rays.ensure((size_t)max_tile * sizeof(uint32_t)), "alloc opt rays");
    if (!alloc_ok) {
        Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
        return nullptr;
    }

    std::vector<float>    host_mean(max_tile);
    std::vector<float>    host_var(max_tile);
    std::vector<uint32_t> host_rays(max_tile);
    BVHAccelView accel = h->accel_view();
    uint64_t total_rays = 0;

    for (uint32_t t_off = 0; t_off < total_tasks; t_off += max_tile) {
        uint32_t cur_tile = total_tasks - t_off;
        if (cur_tile > max_tile) cur_tile = max_tile;
        if (!check_cuda_py(h->scratch_coords.upload(coords_ptr + (size_t)t_off * 2u, (size_t)cur_tile * 2u * sizeof(uint32_t)), "upload opt coords")) {
            Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
            return nullptr;
        }

        uint32_t done_spp = 0;
        while (done_spp < total_spp) {
            uint32_t cur_spp = total_spp - done_spp;
            if (cur_spp > batch_spp) cur_spp = batch_spp;

            params.n_tasks = cur_tile;
            params.cur_spp = cur_spp;
            params.sample_offset = done_spp;

            dim3 block(128u, 1u, 1u);
            dim3 grid((cur_tile + 127u) / 128u, 1u, 1u);

            cudaError_t err = cudaSuccess;
            Py_BEGIN_ALLOW_THREADS
            render_pinhole_optical_mono<<<grid, block>>>(
                accel, params,
                h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
                h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
                h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
                h->buf_opt_materials.as<OpticalMaterialInfo>(), h->buf_imp_spheres.as<ImportanceSphere>(),
                h->scratch_coords.as<uint2>(),
                h->scratch_mean.as<float>(), h->scratch_var.as<float>(), h->scratch_rays.as<uint32_t>(),
                h->buf_inst_tfs.as<float4>()
            );
            err = cudaGetLastError();
            if (err == cudaSuccess) err = cudaDeviceSynchronize();
            if (err == cudaSuccess) err = h->scratch_mean.download(host_mean.data(), (size_t)cur_tile * sizeof(float));
            if (err == cudaSuccess) err = h->scratch_var.download(host_var.data(), (size_t)cur_tile * sizeof(float));
            if (err == cudaSuccess) err = h->scratch_rays.download(host_rays.data(), (size_t)cur_tile * sizeof(uint32_t));
            Py_END_ALLOW_THREADS

            if (!check_cuda_py(err, "CUDA optical mono kernel failed")) {
                Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
                return nullptr;
            }

            for (uint32_t i = 0; i < cur_tile; ++i) total_rays += (uint64_t)host_rays[i];

            if (done_spp == 0u) {
                for (uint32_t i = 0; i < cur_tile; ++i) {
                    mean_ptr[t_off + i] = (double)host_mean[i];
                    var_ptr[t_off + i]  = (double)host_var[i];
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
                    double d = (double)host_mean[i] - mean_ptr[idx];
                    mean_ptr[idx] += d * (nb / n_tot);
                    double m2 = var_ptr[idx] * na_m1 + (double)host_var[i] * nb_m1 + d * d * na_nb_over_n;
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

static PyObject *py_upload_optical_spectrum(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    const char *optical_shader_src = nullptr;
    PyObject *imp_obj = nullptr;
    PyObject *meta_obj = nullptr;
    PyObject *spec_params_obj = nullptr;
    PyObject *xyz_weights_obj = nullptr;

    if (!PyArg_ParseTuple(
            args, "OzOOOO",
            &capsule, &optical_shader_src, &imp_obj, &meta_obj, &spec_params_obj, &xyz_weights_obj)) {
        return nullptr;
    }
    (void)optical_shader_src;

    auto *h = get_cuda_scene_handle(capsule);
    if (!h) return nullptr;

    if (!upload_importance_spheres(h, imp_obj)) return nullptr;

    PyArrayObject *meta_arr = as_contig(meta_obj, NPY_UINT32);
    PyArrayObject *sp_arr   = as_contig(spec_params_obj, NPY_FLOAT32);
    PyArrayObject *xyz_arr  = as_contig(xyz_weights_obj, NPY_FLOAT32);
    if (!meta_arr || !sp_arr || !xyz_arr) {
        Py_XDECREF(meta_arr); Py_XDECREF(sp_arr); Py_XDECREF(xyz_arr);
        return nullptr;
    }

    h->opt_spec_n_bins = (uint32_t)PyArray_DIM(xyz_arr, 0);

    bool ok =
        check_cuda_py(h->buf_opt_mat_meta.upload(PyArray_DATA(meta_arr), (size_t)PyArray_NBYTES(meta_arr)), "upload opt_mat_meta") &&
        check_cuda_py(h->buf_opt_spec_params.upload(PyArray_DATA(sp_arr), (size_t)PyArray_NBYTES(sp_arr)), "upload opt_spec_params") &&
        check_cuda_py(h->buf_opt_xyz_weights.upload(PyArray_DATA(xyz_arr), (size_t)PyArray_NBYTES(xyz_arr)), "upload opt_xyz_weights");

    Py_DECREF(meta_arr); Py_DECREF(sp_arr); Py_DECREF(xyz_arr);
    if (!ok) return nullptr;

    h->optical_hero4_ready = true;
    Py_RETURN_NONE;
}

static PyObject *py_render_pinhole_optical_hero4(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *cam_dict = nullptr;
    PyObject *coords_obj = nullptr;
    uint32_t batch_spp = 32u;
    uint32_t tile_pixels = 65536u;

    if (!PyArg_ParseTuple(args, "OOO|II", &capsule, &cam_dict, &coords_obj, &batch_spp, &tile_pixels)) {
        return nullptr;
    }

    auto *h = get_cuda_scene_handle(capsule);
    if (!h || !h->optical_hero4_ready) {
        PyErr_SetString(PyExc_RuntimeError, "Hero-wavelength optical CUDA pipeline not initialized; call upload_optical_spectrum first.");
        return nullptr;
    }

    PyArrayObject *coords_arr = as_contig(coords_obj, NPY_UINT32);
    if (!coords_arr) return nullptr;
    uint32_t total_tasks = (uint32_t)PyArray_DIM(coords_arr, 0);
    const uint32_t *coords_ptr = (const uint32_t *)PyArray_DATA(coords_arr);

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

    params.cam_origin_sx = make_f4(po[0], po[1], po[2], start_x);
    params.cam_right_sy  = make_f4(pr[0], pr[1], pr[2], start_y);
    params.cam_up_delta  = make_f4(pu[0], pu[1], pu[2], delta);
    params.cam_fwd_sens  = make_f4(pf[0], pf[1], pf[2], sens);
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
    params.bin_offsets           = make_u4(0u, nb / 4u, nb / 2u, (3u * nb) / 4u);

    npy_intp dim2[2] = {(npy_intp)total_tasks, 3};
    PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(2, dim2, NPY_FLOAT64, 0);
    PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(2, dim2, NPY_FLOAT64, 0);
    double *mean_ptr = (double *)PyArray_DATA(out_mean);
    double *var_ptr  = (double *)PyArray_DATA(out_var);

    if (total_tasks == 0u || total_spp == 0u) {
        Py_DECREF(coords_arr);
        PyObject *rays_py = PyLong_FromUnsignedLongLong(0ull);
        PyObject *ret = PyTuple_Pack(3, (PyObject *)out_mean, (PyObject *)out_var, rays_py);
        Py_DECREF(out_mean); Py_DECREF(out_var); Py_DECREF(rays_py);
        return ret;
    }

    if (tile_pixels == 0u) tile_pixels = 65536u;
    uint32_t max_tile = (total_tasks < tile_pixels) ? total_tasks : tile_pixels;
    if (max_tile == 0u) max_tile = 1u;

    uint32_t max_spp_cap = 1048576u / max_tile;
    if (max_spp_cap < 1u) max_spp_cap = 1u;
    if (batch_spp == 0u || batch_spp > max_spp_cap) batch_spp = max_spp_cap;

    bool alloc_ok =
        check_cuda_py(h->scratch_coords.ensure((size_t)max_tile * 2u * sizeof(uint32_t)), "alloc hero4 coords") &&
        check_cuda_py(h->scratch_mean.ensure((size_t)max_tile * 3u * sizeof(float)), "alloc hero4 mean") &&
        check_cuda_py(h->scratch_var.ensure((size_t)max_tile * 3u * sizeof(float)), "alloc hero4 var") &&
        check_cuda_py(h->scratch_rays.ensure((size_t)max_tile * sizeof(uint32_t)), "alloc hero4 rays");
    if (!alloc_ok) {
        Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
        return nullptr;
    }

    std::vector<float>    host_mean((size_t)max_tile * 3u);
    std::vector<float>    host_var((size_t)max_tile * 3u);
    std::vector<uint32_t> host_rays(max_tile);
    BVHAccelView accel = h->accel_view();
    uint64_t total_rays = 0;

    for (uint32_t t_off = 0; t_off < total_tasks; t_off += max_tile) {
        uint32_t cur_tile = total_tasks - t_off;
        if (cur_tile > max_tile) cur_tile = max_tile;
        if (!check_cuda_py(h->scratch_coords.upload(coords_ptr + (size_t)t_off * 2u, (size_t)cur_tile * 2u * sizeof(uint32_t)), "upload hero4 coords")) {
            Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
            return nullptr;
        }

        uint32_t done_spp = 0;
        while (done_spp < total_spp) {
            uint32_t cur_spp = total_spp - done_spp;
            if (cur_spp > batch_spp) cur_spp = batch_spp;

            params.n_tasks = cur_tile;
            params.cur_spp = cur_spp;
            params.sample_offset = done_spp;

            dim3 block(128u, 1u, 1u);
            dim3 grid((cur_tile + 127u) / 128u, 1u, 1u);

            cudaError_t err = cudaSuccess;
            Py_BEGIN_ALLOW_THREADS
            render_pinhole_optical_hero4<<<grid, block>>>(
                accel, params,
                h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
                h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
                h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
                h->buf_opt_mat_meta.as<uint2>(), h->buf_opt_spec_params.as<float4>(),
                h->buf_opt_xyz_weights.as<float4>(), h->buf_imp_spheres.as<ImportanceSphere>(),
                h->scratch_coords.as<uint2>(),
                h->scratch_mean.as<float3>(), h->scratch_var.as<float3>(), h->scratch_rays.as<uint32_t>(),
                h->buf_inst_tfs.as<float4>()
            );
            err = cudaGetLastError();
            if (err == cudaSuccess) err = cudaDeviceSynchronize();
            if (err == cudaSuccess) err = h->scratch_mean.download(host_mean.data(), (size_t)cur_tile * 3u * sizeof(float));
            if (err == cudaSuccess) err = h->scratch_var.download(host_var.data(), (size_t)cur_tile * 3u * sizeof(float));
            if (err == cudaSuccess) err = h->scratch_rays.download(host_rays.data(), (size_t)cur_tile * sizeof(uint32_t));
            Py_END_ALLOW_THREADS

            if (!check_cuda_py(err, "CUDA hero4 optical kernel failed")) {
                Py_DECREF(coords_arr); Py_DECREF(out_mean); Py_DECREF(out_var);
                return nullptr;
            }

            for (uint32_t i = 0; i < cur_tile; ++i) total_rays += (uint64_t)host_rays[i];

            size_t n_vals = (size_t)cur_tile * 3u;
            size_t base_v = (size_t)t_off * 3u;
            if (done_spp == 0u) {
                for (size_t j = 0; j < n_vals; ++j) {
                    mean_ptr[base_v + j] = (double)host_mean[j];
                    var_ptr[base_v + j]  = (double)host_var[j];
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
                    double d = (double)host_mean[j] - mean_ptr[idx];
                    mean_ptr[idx] += d * (nb / n_tot);
                    double m2 = var_ptr[idx] * na_m1 + (double)host_var[j] * nb_m1 + d * d * na_nb_over_n;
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

static void fill_stokes_common_params_cuda(const CudaSceneHandle *h, StokesParams &p, PyObject *obs_dict,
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
    p.cyl_r_out     = h->cyl_r_out;
    p.cyl_r_in      = h->cyl_r_in;
    p.cyl_z_min     = h->cyl_z_min;
    p.cyl_z_max     = h->cyl_z_max;
    p.mesh_r_min    = h->mesh_r_min;
    p.mesh_r_max    = h->mesh_r_max;
    p.mesh_z_min    = h->mesh_z_min;
    p.mesh_z_max    = h->mesh_z_max;
    p.w2p_row0      = h->w2p_row0;
    p.w2p_row1      = h->w2p_row1;
    p.w2p_row2      = h->w2p_row2;

    p.det_ref_axis = make_f4(ref3[0], ref3[1], ref3[2], 0.0f);
    p.det_m0 = make_f4(m16[0],  m16[1],  m16[2],  m16[3]);
    p.det_m1 = make_f4(m16[4],  m16[5],  m16[6],  m16[7]);
    p.det_m2 = make_f4(m16[8],  m16[9],  m16[10], m16[11]);
    p.det_m3 = make_f4(m16[12], m16[13], m16[14], m16[15]);
}

static PyObject *py_render_observer0d_stokes(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    const char *shader_src = nullptr;
    PyObject *obs_dict = nullptr;
    PyObject *ref_obj = nullptr;
    PyObject *mueller_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OsOOO", &capsule, &shader_src, &obs_dict, &ref_obj, &mueller_obj)) {
        return nullptr;
    }
    (void)shader_src;
    auto *h = get_cuda_scene_handle(capsule);
    if (!h) return nullptr;

    PyArrayObject *ref_arr = as_contig(ref_obj, NPY_FLOAT32);
    PyArrayObject *m_arr   = as_contig(mueller_obj, NPY_FLOAT32);
    if (!ref_arr || !m_arr) { Py_XDECREF(ref_arr); Py_XDECREF(m_arr); return nullptr; }

    StokesParams p;
    fill_stokes_common_params_cuda(h, p, obs_dict, (const float *)PyArray_DATA(ref_arr), (const float *)PyArray_DATA(m_arr));
    Py_DECREF(ref_arr); Py_DECREF(m_arr);

    uint32_t total_samples = (uint32_t)PyLong_AsLong(PyDict_GetItemString(obs_dict, "total_samples"));
    p.obs_is_fibre = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "obs_is_fibre"));
    PyObject *orig  = PyDict_GetItemString(obs_dict, "origin");
    PyObject *right = PyDict_GetItemString(obs_dict, "right");
    PyObject *up    = PyDict_GetItemString(obs_dict, "up");
    PyObject *fwd   = PyDict_GetItemString(obs_dict, "forward");
    float rad     = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "radius"));
    float cos_max = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "cos_max"));
    float sens    = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "sensitivity"));
    p.obs_origin_a = make_f4((float)PyFloat_AsDouble(PyTuple_GetItem(orig, 0)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(orig, 1)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(orig, 2)), rad);
    p.obs_right_b  = make_f4((float)PyFloat_AsDouble(PyTuple_GetItem(right, 0)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(right, 1)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(right, 2)), cos_max);
    p.obs_up_c     = make_f4((float)PyFloat_AsDouble(PyTuple_GetItem(up, 0)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(up, 1)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(up, 2)), 0.0f);
    p.obs_fwd_sens = make_f4((float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 0)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 1)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 2)), sens);

    uint32_t bins = p.bins;
    uint32_t batch = (total_samples < 1024u) ? total_samples : 1024u;
    size_t out_floats = (size_t)batch * 4u * bins;
    if (!check_cuda_py(h->scratch_spectra.ensure(out_floats * sizeof(float)), "CUDA Stokes 0D scratch alloc failed")) {
        return nullptr;
    }
    std::vector<float> host_buf(out_floats, 0.0f);

    npy_intp dims[2] = {4, (npy_intp)bins};
    PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(2, dims, NPY_FLOAT64, 0);
    PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(2, dims, NPY_FLOAT64, 0);
    double *mean_p = (double *)PyArray_DATA(out_mean);
    double *m2_p   = (double *)PyArray_DATA(out_var);
    uint64_t count = 0;

    BVHAccelView accel = h->accel_view();
    for (uint32_t off = 0; off < total_samples; off += batch) {
        uint32_t cur = ((total_samples - off) < batch) ? (total_samples - off) : batch;
        p.cur_samples = cur;
        p.sample_offset = off;

        dim3 block(128u, 1u, 1u);
        dim3 grid((cur + 127u) / 128u, 1u, 1u);
        cudaError_t err = cudaSuccess;
        Py_BEGIN_ALLOW_THREADS
        render_observer0d_stokes_kernel<<<grid, block>>>(
            accel, p,
            h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
            h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
            h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
            h->buf_materials.as<MaterialInfo>(), h->buf_nk_table.as<float2>(),
            h->buf_grid_off.as<uint32_t>(), h->buf_grid_tris.as<uint32_t>(),
            h->buf_verts_2d.as<float2>(), h->buf_tris_2d.as<uint3>(),
            h->buf_line_meta.as<LineMeta>(), h->buf_line_rad_sig.as<float4>(),
            h->buf_line_vel.as<float4>(), h->buf_tri_bfield.as<float4>(),
            h->buf_tri_cont.as<float>(), h->buf_tri_flags.as<uint8_t>(),
            h->scratch_spectra.as<float>()
        );
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaDeviceSynchronize();
        if (err == cudaSuccess) err = h->scratch_spectra.download(host_buf.data(), (size_t)cur * 4u * bins * sizeof(float));
        Py_END_ALLOW_THREADS

        if (!check_cuda_py(err, "CUDA observer0d Stokes kernel failed")) {
            Py_DECREF(out_mean); Py_DECREF(out_var);
            return nullptr;
        }
        size_t stride = 4u * (size_t)bins;
        for (uint32_t s = 0; s < cur; ++s) {
            ++count;
            const float *row = host_buf.data() + (size_t)s * stride;
            double inv_c = 1.0 / (double)count;
            for (size_t k = 0; k < stride; ++k) {
                double val = (double)row[k];
                double d = val - mean_p[k];
                mean_p[k] += d * inv_c;
                m2_p[k]   += d * (val - mean_p[k]);
            }
        }
    }
    if (count > 1) {
        double inv = 1.0 / (double)(count - 1);
        for (size_t k = 0; k < 4u * (size_t)bins; ++k) m2_p[k] *= inv;
    }
    PyObject *ret = PyTuple_Pack(2, (PyObject *)out_mean, (PyObject *)out_var);
    Py_DECREF(out_mean); Py_DECREF(out_var);
    return ret;
}

static PyObject *py_render_pinhole_stokes(PyObject *self, PyObject *args) {
    PyObject *capsule = nullptr;
    const char *shader_src = nullptr;
    PyObject *obs_dict = nullptr;
    PyObject *ref_obj = nullptr;
    PyObject *mueller_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OsOOO", &capsule, &shader_src, &obs_dict, &ref_obj, &mueller_obj)) {
        return nullptr;
    }
    (void)shader_src;
    auto *h = get_cuda_scene_handle(capsule);
    if (!h) return nullptr;

    PyArrayObject *ref_arr = as_contig(ref_obj, NPY_FLOAT32);
    PyArrayObject *m_arr   = as_contig(mueller_obj, NPY_FLOAT32);
    if (!ref_arr || !m_arr) { Py_XDECREF(ref_arr); Py_XDECREF(m_arr); return nullptr; }

    StokesParams p;
    fill_stokes_common_params_cuda(h, p, obs_dict, (const float *)PyArray_DATA(ref_arr), (const float *)PyArray_DATA(m_arr));
    Py_DECREF(ref_arr); Py_DECREF(m_arr);

    p.nx = (uint32_t)PyLong_AsLong(PyDict_GetItemString(obs_dict, "nx"));
    p.ny = (uint32_t)PyLong_AsLong(PyDict_GetItemString(obs_dict, "ny"));
    uint32_t total_spp = (uint32_t)PyLong_AsLong(PyDict_GetItemString(obs_dict, "spp"));
    PyObject *orig  = PyDict_GetItemString(obs_dict, "origin");
    PyObject *right = PyDict_GetItemString(obs_dict, "right");
    PyObject *up    = PyDict_GetItemString(obs_dict, "up");
    PyObject *fwd   = PyDict_GetItemString(obs_dict, "forward");
    float sx = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "image_start_x"));
    float sy = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "image_start_y"));
    float dp = (float)PyFloat_AsDouble(PyDict_GetItemString(obs_dict, "pixel_step"));
    p.obs_origin_a = make_f4((float)PyFloat_AsDouble(PyTuple_GetItem(orig, 0)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(orig, 1)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(orig, 2)), sx);
    p.obs_right_b  = make_f4((float)PyFloat_AsDouble(PyTuple_GetItem(right, 0)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(right, 1)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(right, 2)), sy);
    p.obs_up_c     = make_f4((float)PyFloat_AsDouble(PyTuple_GetItem(up, 0)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(up, 1)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(up, 2)), dp);
    p.obs_fwd_sens = make_f4((float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 0)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 1)),
                             (float)PyFloat_AsDouble(PyTuple_GetItem(fwd, 2)), 1.0f);

    uint32_t total_px = p.nx * p.ny;
    uint32_t bins = p.bins;
    size_t n_floats = (size_t)total_px * 4u * bins;
    if (!check_cuda_py(h->scratch_spectra.ensure(n_floats * sizeof(float)), "CUDA Stokes 2D scratch alloc failed")) {
        return nullptr;
    }
    std::vector<float> host_buf(n_floats, 0.0f);

    p.cur_samples = total_spp;
    p.sample_offset = 0u;
    dim3 block(128u, 1u, 1u);
    dim3 grid((total_px + 127u) / 128u, 1u, 1u);
    BVHAccelView accel = h->accel_view();

    cudaError_t err = cudaSuccess;
    Py_BEGIN_ALLOW_THREADS
    render_pinhole_stokes_kernel<<<grid, block>>>(
        accel, p,
        h->buf_instances.as<InstanceInfo>(), h->buf_meshes.as<MeshInfo>(),
        h->buf_verts_3d.as<float3>(), h->buf_tris_3d.as<uint3>(),
        h->buf_vnorms_3d.as<float3>(), h->buf_vnorm_tris.as<uint3>(),
        h->buf_materials.as<MaterialInfo>(), h->buf_nk_table.as<float2>(),
        h->buf_grid_off.as<uint32_t>(), h->buf_grid_tris.as<uint32_t>(),
        h->buf_verts_2d.as<float2>(), h->buf_tris_2d.as<uint3>(),
        h->buf_line_meta.as<LineMeta>(), h->buf_line_rad_sig.as<float4>(),
        h->buf_line_vel.as<float4>(), h->buf_tri_bfield.as<float4>(),
        h->buf_tri_cont.as<float>(), h->buf_tri_flags.as<uint8_t>(),
        h->scratch_spectra.as<float>()
    );
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = h->scratch_spectra.download(host_buf.data(), n_floats * sizeof(float));
    Py_END_ALLOW_THREADS

    if (!check_cuda_py(err, "CUDA pinhole Stokes kernel failed")) {
        return nullptr;
    }

    npy_intp dims[4] = {(npy_intp)p.nx, (npy_intp)p.ny, 4, (npy_intp)bins};
    PyArrayObject *out_mean = (PyArrayObject *)PyArray_ZEROS(4, dims, NPY_FLOAT64, 0);
    PyArrayObject *out_var  = (PyArrayObject *)PyArray_ZEROS(4, dims, NPY_FLOAT64, 0);
    double *dst = (double *)PyArray_DATA(out_mean);
    for (size_t i = 0; i < n_floats; ++i) dst[i] = (double)host_buf[i];

    PyObject *ret = PyTuple_Pack(2, (PyObject *)out_mean, (PyObject *)out_var);
    Py_DECREF(out_mean); Py_DECREF(out_var);
    return ret;
}

static PyMethodDef CudaBackendMethods[] = {
    {"is_available", py_is_available, METH_NOARGS, "Return True if an NVIDIA CUDA GPU is available."},
    {"device_info", py_device_info, METH_NOARGS, "Return CUDA GPU device information dict."},
    {"build_scene", py_build_scene, METH_VARARGS, "Build 2-level SAH BVH and upload scene buffers to CUDA GPU."},
    {"update_channels", py_update_channels, METH_VARARGS, "Update material NK offsets/table and plasma channel emissivity in-place."},
    {"upload_spectral_data", py_upload_spectral_data, METH_VARARGS, "Upload full-res NK + Doppler/Zeeman/Stark/Beam tables to CUDA GPU."},
    {"upload_optical_data", py_upload_optical_data, METH_VARARGS, "Upload importance spheres + per-slice optical material table to CUDA GPU."},
    {"upload_optical_spectrum", py_upload_optical_spectrum, METH_VARARGS, "Upload full-spectrum material table + CIE XYZ weights for Hero-Wavelength tracing."},
    {"render_pinhole_power", py_render_pinhole_power, METH_VARARGS, "Run CUDA ray-tracing kernel for PinholeCamera."},
    {"render_pinhole_spectral", py_render_pinhole_spectral, METH_VARARGS, "Run 2D imaging spectroscopy CUDA kernel for PinholeCamera."},
    {"render_pinhole_optical_mono", py_render_pinhole_optical_mono, METH_VARARGS, "Run dispersive optical CUDA kernel for PinholeCamera."},
    {"render_pinhole_optical_hero4", py_render_pinhole_optical_hero4, METH_VARARGS, "Run 4-bin Hero-Wavelength spectral optical CUDA kernel for RGBPipeline2D."},
    {"render_observer0d", py_render_observer0d, METH_VARARGS, "Run CUDA ray-tracing kernel for FibreOptic / SightLine (0D / Polychromator)."},
    {"render_observer0d_spectral", py_render_observer0d_spectral, METH_VARARGS, "Run full high-resolution spectral CUDA kernel."},
    {"render_fan_spectral", py_render_fan_spectral, METH_VARARGS, "Run batched multi-chord high-resolution spectral CUDA kernel."},
    {"render_observer0d_stokes", py_render_observer0d_stokes, METH_VARARGS, "Run polarized Stokes-Mueller 0D CUDA kernel."},
    {"render_pinhole_stokes", py_render_pinhole_stokes, METH_VARARGS, "Run polarized Stokes-Mueller 2D PinholeCamera CUDA kernel."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef cudabackendmodule = {
    PyModuleDef_HEAD_INIT,
    "_cuda_backend",
    "NVIDIA CUDA ray-tracing backend (2-level SAH BVH) for CHERAB/Raysect.",
    -1,
    CudaBackendMethods
};

} // namespace

PyMODINIT_FUNC PyInit__cuda_backend(void) {
    import_array();
    return PyModule_Create(&cudabackendmodule);
}
