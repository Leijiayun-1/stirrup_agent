from __future__ import annotations

from .stirrup import StirrupAdapter


def get_framework_adapter(name: str):
    normalized = name.strip().lower().replace("-", "_")
    if normalized == "stirrup":
        return StirrupAdapter()
    raise ValueError(f"Unsupported framework adapter for the AAAI experiments: {name}. Use stirrup.")


__all__ = ["StirrupAdapter", "get_framework_adapter"]
