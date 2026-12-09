"""Flat-folder package entry point for the portable v3 distribution.

`halludet.data` and other submodules remain regular Python modules. Their
files live beside this entry point instead of in a nested package directory.
"""
from pathlib import Path
import sys

# The uploaded source folder stays flat when used as a Python package.
sys.dont_write_bytecode = True
__path__ = [str(Path(__file__).resolve().parent)]
__version__ = "3.0.0"
