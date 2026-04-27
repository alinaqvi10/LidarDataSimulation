"""Abstract base class and core data contract for datasets."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional
import numpy as np


@dataclass
class Scene:
    scene_id: str
    pointcloud: np.ndarray           # (N, 3+) float32
    gt_tree_locations: np.ndarray    # (M, 2) XY centroids
    gt_tree_polygons: Optional[list] = None   # Optional shapely polygons
    metadata: dict = field(default_factory=dict)


class BaseDataset(ABC):
    """
    Implement this to plug in a new dataset.
    The only requirement: __iter__ yields Scene objects.
    """

    def __init__(self, root: Path, config: dict):
        self.root = Path(root)
        self.config = config

    @abstractmethod
    def __iter__(self) -> Iterator[Scene]: ...

    @abstractmethod
    def __len__(self) -> int: ...

    @property
    @abstractmethod
    def name(self) -> str: ...
