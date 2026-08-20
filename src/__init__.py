"""
rPPG Health Monitor - Core Package
Modular Remote Photoplethysmography (rPPG) System
"""

from .capture import FaceVideoProcessor, ROISelector
from .signal_processing import SignalProcessor, RPPGAlgorithm

__all__ = [
    "FaceVideoProcessor",
    "ROISelector",
    "SignalProcessor",
    "RPPGAlgorithm",
]
