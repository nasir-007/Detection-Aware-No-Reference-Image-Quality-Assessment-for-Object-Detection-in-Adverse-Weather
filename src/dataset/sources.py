"""Enumerate candidate images from the six source datasets (Section III-B)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

from .config import CONDITIONS, IMAGE_EXTENSIONS

AUTO_DAYNIGHT = "auto_daynight"


@dataclass
class Source:
    name: str
    condition: str
    root: str | None
    exclude: list[str] = field(default_factory=list)
    verify_daynight: bool = False   # Day/Night source: drop images the brightness rule disagrees with

    def __post_init__(self):
        if self.condition not in (*CONDITIONS, AUTO_DAYNIGHT):
            raise ValueError(f"{self.name}: unknown condition '{self.condition}'")


def load_config(path: str) -> tuple[list[Source], str]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    sources = [Source(s["name"], s["condition"], s.get("root"), s.get("exclude") or [],
                      bool(s.get("verify_daynight", False)))
               for s in cfg["sources"]]
    return sources, cfg.get("output_dir", "outputs/benchmark")


def list_images(source: Source) -> list[str]:
    """All image files under `source.root`, sorted for determinism."""
    if not source.root:
        print(f"[skip] {source.name}: no root configured")
        return []
    if not os.path.isdir(source.root):
        print(f"[skip] {source.name}: not found -> {source.root}")
        return []
    files = []
    for dirpath, _, names in os.walk(source.root):
        if any(x in dirpath for x in source.exclude):
            continue
        files += [os.path.join(dirpath, n) for n in names
                  if n.lower().endswith(IMAGE_EXTENSIONS)]
    files.sort()
    print(f"[src]  {source.name:<17} {source.condition:<13} {len(files):>7} images  {source.root}")
    return files
