# gemma3-1b-it-template-lens

code to generate & use a [template lens](https://transformer-circuits.pub/2026/workspace/#app-template-lens) for [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it)

data from [andyx10/template-lens-qwen3-4b](https://huggingface.co/andyx10/template-lens-qwen3-4b/tree/f6086c5b1f6f5214a006c5673151f225f0ad86e3). code also based on Andy's with significant changes, to make it smaller and hopefully more readable.

Licensed under the [Apache 2.0 license](LICENSE).


## how to run

### kaggle
- upload a kaggle dataset with `fit.py`, `config.json`, `pyproject.toml` and `uv.lock` in one folder
- import kaggle.ipynb to a kaggle notebook
- attach the dataset to the notebook
- select GPU T4 x2 runtime and enable internet
- run all cells in notebook, authenticate with HF. remember, you need to have accepted Gemma licence terms

### general 

you need a device with CUDA support and > 10GB RAM. if you are getting OOMs, try decreasing batch_size in config.json. outputs files of about \~6gb 

- set HF_TOKEN. remember, you need to have accepted Gemma licence terms
- `uv run --frozen --python 3.12 torchrun --standalone --nproc-per-node=NUM_GPUS fit.py --output OUTPUT_PATH`

## how to apply template lens to a vector

```python
from lens import load_layer, rank_direction

words, templates = load_layer(12, "outputs/gemma/templates")
results = rank_direction(residual_vector, words, templates)
```

## tests

`uv run python -m unittest`
