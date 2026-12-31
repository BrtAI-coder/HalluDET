"""Web evidence verification with a pretrained Qwen planner and NLI model."""
import os

# Configure before importing torch, including inside notebooks.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

__version__ = "2.0.0"
