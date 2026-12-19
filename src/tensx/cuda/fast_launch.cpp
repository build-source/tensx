#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <dlfcn.h>
#include <stdint.h>

typedef int CUresult;
typedef void* CUfunction;
typedef void* CUstream;

typedef CUresult (*cuLaunchKernel_fn)(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams,
    void** extra);

static cuLaunchKernel_fn g_cuLaunchKernel = nullptr;

static int ensure_cuda_driver() {
    if (g_cuLaunchKernel) return 0;
    void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        PyErr_SetString(PyExc_RuntimeError, "Nao foi possivel abrir libcuda.so.1");
        return -1;
    }
    g_cuLaunchKernel = (cuLaunchKernel_fn)dlsym(handle, "cuLaunchKernel");
    if (!g_cuLaunchKernel) {
        PyErr_SetString(PyExc_RuntimeError, "Simbolo cuLaunchKernel ausente em libcuda");
        return -1;
    }
    return 0;
}

// launch_fused(func, grid_x, block_x, p0, p1, p2, p3, p4, x_ptr, out_ptr, rows, cols, stream)
static PyObject* py_launch_fused(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 13) {
        PyErr_SetString(PyExc_TypeError, "launch_fused espera 13 argumentos");
        return nullptr;
    }
    if (!g_cuLaunchKernel && ensure_cuda_driver() < 0) return nullptr;

    CUfunction func = (CUfunction)(uintptr_t)PyLong_AsUnsignedLongLong(args[0]);
    unsigned int gx = (unsigned int)PyLong_AsUnsignedLong(args[1]);
    unsigned int bx = (unsigned int)PyLong_AsUnsignedLong(args[2]);
    uint64_t p0 = PyLong_AsUnsignedLongLong(args[3]);
    uint64_t p1 = PyLong_AsUnsignedLongLong(args[4]);
    uint64_t p2 = PyLong_AsUnsignedLongLong(args[5]);
    uint64_t p3 = PyLong_AsUnsignedLongLong(args[6]);
    uint64_t p4 = PyLong_AsUnsignedLongLong(args[7]);
    uint64_t xp = PyLong_AsUnsignedLongLong(args[8]);
    uint64_t op = PyLong_AsUnsignedLongLong(args[9]);
    int32_t rows = (int32_t)PyLong_AsLong(args[10]);
    int32_t cols = (int32_t)PyLong_AsLong(args[11]);
    CUstream stream = (CUstream)(uintptr_t)PyLong_AsUnsignedLongLong(args[12]);

    if (PyErr_Occurred()) return nullptr;

    void* params[9] = {&p0, &p1, &p2, &p3, &p4, &xp, &op, &rows, &cols};
    CUresult err = g_cuLaunchKernel(func, gx, 1, 1, bx, 1, 1, 0, stream, params, nullptr);
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "cuLaunchKernel falhou com codigo %d", err);
        return nullptr;
    }
    Py_RETURN_NONE;
}

// launch_unpack(func, grid_x, block_x, p0, p1, p2, p3, p4, out_ptr, tiles, stream)
static PyObject* py_launch_unpack(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 11) {
        PyErr_SetString(PyExc_TypeError, "launch_unpack espera 11 argumentos");
        return nullptr;
    }
    if (!g_cuLaunchKernel && ensure_cuda_driver() < 0) return nullptr;

    CUfunction func = (CUfunction)(uintptr_t)PyLong_AsUnsignedLongLong(args[0]);
    unsigned int gx = (unsigned int)PyLong_AsUnsignedLong(args[1]);
    unsigned int bx = (unsigned int)PyLong_AsUnsignedLong(args[2]);
    uint64_t p0 = PyLong_AsUnsignedLongLong(args[3]);
    uint64_t p1 = PyLong_AsUnsignedLongLong(args[4]);
    uint64_t p2 = PyLong_AsUnsignedLongLong(args[5]);
    uint64_t p3 = PyLong_AsUnsignedLongLong(args[6]);
    uint64_t p4 = PyLong_AsUnsignedLongLong(args[7]);
    uint64_t op = PyLong_AsUnsignedLongLong(args[8]);
    int32_t tiles = (int32_t)PyLong_AsLong(args[9]);
    CUstream stream = (CUstream)(uintptr_t)PyLong_AsUnsignedLongLong(args[10]);

    if (PyErr_Occurred()) return nullptr;

    void* params[7] = {&p0, &p1, &p2, &p3, &p4, &op, &tiles};
    CUresult err = g_cuLaunchKernel(func, gx, 1, 1, bx, 1, 1, 0, stream, params, nullptr);
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "cuLaunchKernel falhou com codigo %d", err);
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"launch_fused", (PyCFunction)py_launch_fused, METH_FASTCALL, "Lanca kernel fundido WXE1 via cuLaunchKernel."},
    {"launch_unpack", (PyCFunction)py_launch_unpack, METH_FASTCALL, "Lanca kernel unpack WXE1 via cuLaunchKernel."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_tensx_fast_launch",
    "Lancador C++ de baixo overhead para kernels CUDA TensX.",
    -1,
    methods
};

PyMODINIT_FUNC PyInit__tensx_fast_launch(void) {
    return PyModule_Create(&moduledef);
}
