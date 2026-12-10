"""Production-shaped CADEngBench-P dataset preparation pipeline."""

from typing import Any

from .config import PipelineConfig, load_config

__all__ = ["PipelineConfig", "PipelineRunner", "STAGE_ORDER", "load_config"]


def __getattr__(name: str) -> Any:
    if name in {"PipelineRunner", "STAGE_ORDER"}:
        from .runner import PipelineRunner, STAGE_ORDER

        globals().update({"PipelineRunner": PipelineRunner, "STAGE_ORDER": STAGE_ORDER})
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
