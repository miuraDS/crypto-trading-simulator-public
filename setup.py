from setuptools import setup
from Cython.Build import cythonize
import numpy

setup(
    ext_modules=cythonize(
        [
            "src/trading_modules/module_v93.py",
            "src/trading_modules/module_v93_kaggle.py",
        ],
        compiler_directives={'language_level' : "3"}
    ),
    include_dirs=[numpy.get_include()]
)
