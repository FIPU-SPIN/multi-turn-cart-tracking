"""Merges an adapter into the original weights: python3 -m training.merge MODEL ADAPTER OUT

W + scale * B @ A in 32 bits, rounded once to 16 bits. All other files are copied.
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path


def places(adapter: Iterable[str], names: set[str]) -> dict[str, tuple[str, str]]:
    """Weight name in the model files: (name of A, name of B) in the adapter."""
    found: dict[str, dict[str, str]] = defaultdict(dict)
    for key in adapter:
        layer, part = key.removeprefix("base_model.model.").rsplit(".lora_", 1)
        name = f"{layer}.weight"
        if name not in names:
            name = name.replace("model.layers.", "model.language_model.layers.", 1)
        if name not in names:
            raise ValueError(f"{key} is not in the model files")
        found[name][part[0]] = key
    return {name: (pair["A"], pair["B"]) for name, pair in found.items()}


def main() -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from evaluation.run import MODELS
    from writer.run import REVISIONS, model_path

    name, revision, _ = MODELS[sys.argv[1]]
    REVISIONS[name] = revision
    source, adapter, out = Path(model_path(name)), Path(sys.argv[2]), Path(sys.argv[3])
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert not any(config.get(k) for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern"))
    scale = config["lora_alpha"] / config["r"]
    lora = load_file(adapter / "adapter_model.safetensors")
    shards = sorted(source.glob("*.safetensors"))
    pairs = places(lora, {n for f in shards for n in safe_open(f, "pt").keys()})
    out.mkdir(parents=True)
    for f in source.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copyfile(f, out / f.name)
    merged, biggest = 0, 0.0
    for f in shards:
        with safe_open(f, "pt") as opened:
            tensors = {n: opened.get_tensor(n) for n in opened.keys()}
            meta = opened.metadata() or {"format": "pt"}
        for n in pairs.keys() & tensors.keys():
            old, (a, b) = tensors[n].cuda().float(), pairs[n]
            change = scale * lora[b].cuda().float() @ lora[a].cuda().float()
            assert old.shape == change.shape, (n, old.shape, change.shape)
            biggest = max(biggest, (change.norm() / old.norm()).item())
            tensors[n] = (old + change).to(tensors[n].dtype).cpu()
            merged += 1
        save_file(tensors, out / f.name, metadata=meta)
    assert merged == len(pairs)
    print(f"merged {merged} layers from {adapter}, largest relative change {biggest:.3f}", flush=True)


if __name__ == "__main__":
    main()
