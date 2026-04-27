"""Registry for segmentation method implementations."""
from __future__ import annotations

_REGISTRY: dict[str, type] = {}


def register_method(name: str):
    """Decorator — registers a method class under the given name."""
    def decorator(cls):
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_method(name: str, config: dict | None = None):
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown method '{name}'. Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](config=config or {})


def list_methods() -> list[str]:
    return sorted(_REGISTRY.keys())
