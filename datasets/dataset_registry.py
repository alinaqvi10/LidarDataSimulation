"""Registry for dataset implementations."""
from __future__ import annotations
from pathlib import Path

_REGISTRY: dict[str, type] = {}


def register_dataset(name: str):
    """Decorator — registers a dataset class under the given name."""
    def decorator(cls):
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_dataset(name: str, root: Path, config: dict | None = None):
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown dataset '{name}'. Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](root=root, config=config or {})


def list_datasets() -> list[str]:
    return sorted(_REGISTRY.keys())
