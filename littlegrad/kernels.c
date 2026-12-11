#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

/* A batch of rows times a table of weights. Transposes passed by the
   backward pass are converted to row-major arrays at this boundary. */
static PyObject *matmul(PyObject *self, PyObject *args) {
    PyObject *left, *right;
    if (!PyArg_ParseTuple(args, "OO", &left, &right)) return NULL;
    PyArrayObject *a = (PyArrayObject *)PyArray_FROM_OTF(left, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if (!a) return NULL;
    PyArrayObject *b = (PyArrayObject *)PyArray_FROM_OTF(right, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    PyArrayObject *out = NULL;
    if (!b) goto done;
    int dims = PyArray_NDIM(a);
    if (dims < 2 || PyArray_NDIM(b) != dims ||
        PyArray_DIM(a, dims - 1) != PyArray_DIM(b, dims - 2)) {
        PyErr_SetString(PyExc_ValueError, "expected compatible matrices or stacks of matrices");
        goto done;
    }
    npy_intp shape[NPY_MAXDIMS];
    for (int d = 0; d < dims - 2; ++d) {
        shape[d] = PyArray_DIM(a, d);
        if (shape[d] != PyArray_DIM(b, d)) {
            PyErr_SetString(PyExc_ValueError, "native matrix stacks need matching batch dimensions");
            goto done;
        }
    }
    npy_intp rows = PyArray_DIM(a, dims - 2), inner = PyArray_DIM(a, dims - 1);
    npy_intp cols = PyArray_DIM(b, dims - 1);
    shape[dims - 2] = rows;
    shape[dims - 1] = cols;
    out = (PyArrayObject *)PyArray_ZEROS(dims, shape, NPY_DOUBLE, 0);
    if (!out || !PyArray_SIZE(out) || !inner) goto done;
    npy_intp batches = PyArray_SIZE(out) / rows / cols;
    const double *x = PyArray_DATA(a), *w = PyArray_DATA(b);
    double *y = PyArray_DATA(out);
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp batch = 0; batch < batches; ++batch) {
        for (npy_intp i = 0; i < rows; ++i) {
            for (npy_intp k = 0; k < inner; ++k) {
                double value = x[i * inner + k];
                for (npy_intp j = 0; j < cols; ++j) {
                    y[i * cols + j] += value * w[k * cols + j];
                }
            }
        }
        x += rows * inner;
        w += inner * cols;
        y += rows * cols;
    }
    Py_END_ALLOW_THREADS
done:
    Py_DECREF(a);
    Py_XDECREF(b);
    return (PyObject *)out;
}

static PyMethodDef methods[] = {
    {"matmul", matmul, METH_VARARGS, "Multiply two matrices."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_kernels", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__kernels(void) {
    import_array();
    return PyModule_Create(&module);
}
