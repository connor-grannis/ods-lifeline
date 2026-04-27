"""Feature set registry — maps names to FeatureBuilder instances."""
from __future__ import annotations

from lifeline.features.base import FeatureBuilder

_REGISTRY: dict[str, FeatureBuilder] = {}


def register(builder: FeatureBuilder) -> FeatureBuilder:
    _REGISTRY[builder.name] = builder
    return builder


def get(name: str) -> FeatureBuilder:
    if name not in _REGISTRY:
        raise KeyError(f"Feature builder '{name}' not registered. Available: {list(_REGISTRY)}")
    return _REGISTRY[name]


def list_registered() -> list[str]:
    return list(_REGISTRY.keys())
