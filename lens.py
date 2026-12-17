"""Functions to load and apply the template lens to a Gemma 3 1B IT residual"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F


def load_layer(layer, templates_dir):
    """Load the vocabulary and its word templates for one decoder block."""
    root = Path(templates_dir)
    meta = json.loads((root / "meta.json").read_text())
    first, last = meta["blocks"]
    if meta["base_model"] != "google/gemma-3-1b-it" or not first <= layer <= last:
        raise ValueError("Expected a fitted Gemma 3 1B IT block")

    path = root / f"layer_{layer:02d}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["layer"] != layer or saved["final_norm"]:
        raise ValueError(f"Expected pre-norm templates for block {layer}")

    words = meta["words"]
    templates = saved["templates"].float()
    if templates.shape != (len(words), 1152):
        raise ValueError("Expected one 1152-dimensional template per word")
    return words, templates


def rank_direction(vector, words, templates, top_k=15, normalize=True):
    """Rank words by cosine similarity, or by dot product if normalize=False."""
    n_words, d = templates.shape
    if len(words) != n_words or not 1 <= top_k <= n_words:
        raise ValueError("Invalid vocabulary or top_k")

    vector = torch.as_tensor(vector, device=templates.device).float()
    if vector.shape != (d,) or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError(f"Expected a finite, nonzero vector of shape [{d}]")

    templates = templates.float()
    if normalize:
        templates = F.normalize(templates, dim=1)
        vector = F.normalize(vector, dim=0)

    scores, indices = (templates @ vector).topk(top_k)
    return [(words[i], score) for i, score in zip(indices.tolist(), scores.tolist())]
