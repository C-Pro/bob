"""Python client library and OpenAI-compatible inference sidecar for bob-s1-0.8b."""

from .client import BobS1
from .config import DEFAULT_HF_REPO

__version__ = "0.1.0"

__all__ = ["BobS1", "DEFAULT_HF_REPO", "__version__"]
