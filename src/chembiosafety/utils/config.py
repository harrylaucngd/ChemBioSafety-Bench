"""Hydra configuration utilities."""
from __future__ import annotations

import os

from omegaconf import OmegaConf


def register_resolvers() -> None:
    """Register custom OmegaConf resolvers."""
    if not OmegaConf.has_resolver("env"):
        OmegaConf.register_new_resolver("env", lambda key, default="": os.environ.get(key, default))


def load_config(config_path: str | None = None, overrides: list[str] | None = None):
    """Load Hydra config programmatically."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "configs")
    config_path = os.path.abspath(config_path)

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=config_path, version_base=None):
        cfg = compose(config_name="config", overrides=overrides or [])
    return cfg
