"""CrowdSense: space-aware crowd detection."""

from crowdsense.geometry import CameraConfig, Homography, Zone, load_camera
from crowdsense.metrics import FrameMetrics, Settings, compute_metrics
from crowdsense.motion import Motion, SpeedEstimator

__all__ = [
    "CameraConfig",
    "FrameMetrics",
    "Homography",
    "Motion",
    "Settings",
    "SpeedEstimator",
    "Zone",
    "compute_metrics",
    "load_camera",
]
__version__ = "0.1.0"
