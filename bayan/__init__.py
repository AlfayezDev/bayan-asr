"""BAYAN: a training-free decoding layer on top of the frozen Cohere Transcribe 2.0 Nano ASR model."""
from .pipeline import Bayan

__all__ = ["Bayan"]
__version__ = "0.1.0"
