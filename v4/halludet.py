"""Flat-folder package entry point for the portable v4 distribution.

`halludet.data` and other submodules remain regular Python modules. Their
files live beside this entry point instead of in a nested package directory.
"""
from pathlib import Path
import importlib
import sys

# The uploaded source folder stays flat when used as a Python package.
sys.dont_write_bytecode = True
__path__ = [str(Path(__file__).resolve().parent)]
__version__ = "4.1.0"

# Transport can be repaired independently from the frozen data/adapter source
# identity in older checkpoints. Conversion, ordering and split stay unchanged.
_data = importlib.import_module(__name__ + ".data")
_transport = importlib.import_module(__name__ + ".transport")
_data.iter_http_jsonl = _transport.iter_http_jsonl
