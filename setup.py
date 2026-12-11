from setuptools import Extension, setup
import numpy

setup(
    packages=["littlegrad"],
    ext_modules=[Extension("littlegrad._kernels", ["littlegrad/kernels.c"],
                           include_dirs=[numpy.get_include()])],
)
