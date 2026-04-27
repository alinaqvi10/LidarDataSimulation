"""Abstract base class and core detection contract for methods."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class DetectionResult:
    detected_locations: np.ndarray          # (K, 2) XY of detected tree centroids
    detected_polygons: Optional[list] = None      # Optional shapely polygons / masks
    instance_labels: Optional[np.ndarray] = None  # (N,) int, per-point label
    metadata: dict = field(default_factory=dict)   # runtime_s, params, etc.


class BaseMethod(ABC):
    """
    Implement this to plug in a new segmentation method.
    Receives a (pre-processed) point cloud, returns DetectionResult.
    """

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def run(self, pointcloud: np.ndarray) -> DetectionResult: ...

    @property
    @abstractmethod
    def name(self) -> str: ...
