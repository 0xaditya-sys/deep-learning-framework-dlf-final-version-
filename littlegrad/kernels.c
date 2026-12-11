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
    if (PyArray_NDIM(a) != 2 || PyArray_NDIM(b) != 2 ||
        PyArray_DIM(a, 1) != PyArray_DIM(b, 0)) {
        PyErr_SetString(PyExc_ValueError, "matmul expects compatible two-dimensional arrays");
        goto done;
    }
    npy_intp rows = PyArray_DIM(a, 0), inner = PyArray_DIM(a, 1), cols = PyArray_DIM(b, 1);
    npy_intp shape[] = {rows, cols};
    out = (PyArrayObject *)PyArray_ZEROS(2, shape, NPY_DOUBLE, 0);
    if (!out) goto done;
    const double *x = PyArray_DATA(a), *w = PyArray_DATA(b);
    double *y = PyArray_DATA(out);
    for (npy_intp i = 0; i < rows; ++i) {
        for (npy_intp k = 0; k < inner; ++k) {
            double value = x[i * inner + k];
            for (npy_intp j = 0; j < cols; ++j) {
                y[i * cols + j] += value * w[k * cols + j];
            }
        }
    }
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
