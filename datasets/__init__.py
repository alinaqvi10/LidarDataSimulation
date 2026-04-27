from datasets.base_dataset import Scene, BaseDataset
from datasets.dataset_registry import register_dataset, get_dataset, list_datasets
import datasets.standard_lidar_dataset  # noqa: F401 — triggers @register_dataset
