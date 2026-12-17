"""Fit template lens for all layers of Gemma 3 1B IT"""

import argparse
import hashlib
import json
import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import batched, islice
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


CONFIG = Path(__file__).with_name("config.json")

# -----------------------------------------------------------------------------
# Data

@dataclass
class Corpus:
    vocab: list[str]
    paths: list[Path]
    passage_counts: Counter[str]
    digest: str


def download_corpus_file(filename):
    return Path(hf_hub_download(
        repo_id="andyx10/template-lens-qwen3-4b",
        revision="f6086c5b1f6f5214a006c5673151f225f0ad86e3",
        filename=filename,
    ))


def read_passages(paths, digest=None):
    for path in paths:
        with open(path, "rb") as handle:
            for line in handle:
                if digest is not None:
                    digest.update(line)
                row = json.loads(line)
                yield row["w"], row["t"]


def prepare_corpus() -> Corpus:
    vocab = json.loads(download_corpus_file("vocab.json").read_text())["words"]
    paths = [download_corpus_file(f"data/passages/{part}/passages.jsonl")
             for part in ("base", "content-extension")]
    # Keep cache paths local to each worker. Only rank zero scans for metadata.
    counts = checksum = None
    primary = not dist.is_initialized() or dist.get_rank() == 0
    if primary:
        digest = hashlib.sha256()
        rows = tqdm(read_passages(paths, digest), desc="Scanning corpus", unit="passage")
        counts = Counter(w for w, _ in rows)
        checksum = digest.hexdigest()
    if dist.is_initialized():
        metadata = [counts, checksum]
        dist.broadcast_object_list(metadata, src=0)
        counts, checksum = metadata
    missing = sum(counts[w] == 0 for w in vocab)
    if missing == len(vocab):
        raise ValueError("No passages matched the vocabulary")
    if missing and primary:
        print(f"Warning: {missing} of {len(vocab)} vocabulary words have no passages "
              "and will receive zero templates.", flush=True)
    return Corpus(vocab=vocab, paths=paths, passage_counts=counts, digest=checksum)


def passage_batches(paths, index, batch_size, start):
    rows = ((index[w], text) for w, text in read_passages(paths) if w in index)
    return batched(islice(rows, start, None), batch_size)


# -----------------------------------------------------------------------------
# Model

def load_model(config):
    name, revision = config["base_model"], config["base_revision"]
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.padding_side = "right" 
    tok.truncation_side = "left"  # Keep the tokens immediately before the target.
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=dtype, attn_implementation="sdpa"
    ).to("cuda").eval()
    return model, tok


@contextmanager
def residual_capture(model):
    """Install hooks once and return a batch reader for pre-norm block outputs."""
    rows = last = None
    handles = []
    captured = []

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[rows, last])

    @torch.inference_mode()
    def capture(encoded):
        nonlocal rows, last
        last = encoded["attention_mask"].sum(dim=1) - 1
        rows = torch.arange(len(last), device=model.device)
        captured.clear()
        model.model(**encoded, use_cache=False)
        return torch.stack(captured, dim=1).float()

    try:
        for layer in model.model.layers:
            handles.append(layer.register_forward_hook(hook))
        yield capture
    finally:
        for handle in handles:
            handle.remove()


# -----------------------------------------------------------------------------
# Distributed accumulation and checkpoints

@dataclass
class CheckpointSignature:
    base_model: str
    base_revision: str
    dtype: str
    max_length: int
    vocab: list[str]
    digest: str


def reduce_sums(sums, rank, world):
    # Only rank zero carries the previous global sums into the next interval.
    if world > 1:
        for tensor in sums.values():
            dist.reduce(tensor, dst=0)
            if rank != 0:
                tensor.zero_()


def restore_checkpoint(path, signature, sums, rank):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if saved["signature"] != vars(signature):
        raise ValueError("Checkpoint model, fit settings or input data differ")
    if rank == 0:
        for name, tensor in sums.items():
            tensor.copy_(saved["sums"][name])
    return saved["seen"]


def save_checkpoint(root, signature, seen, sums):
    tmp = root / "checkpoint.tmp"
    torch.save(dict(signature=vars(signature), seen=seen, sums=sums), tmp)
    tmp.replace(root / "checkpoint.pt")
    tqdm.write(f"Checkpoint saved at {seen} passages")


# -----------------------------------------------------------------------------
# Stage 1: collect activation means & covariance matrix

@dataclass
class Moments:
    word_mu: torch.Tensor
    mu: torch.Tensor
    sigma: torch.Tensor
    word_n: torch.Tensor

    def for_storage(self):
        return Moments(word_mu=self.word_mu.cpu(), mu=self.mu.cpu(),
                       sigma=self.sigma.cpu(), word_n=self.word_n.cpu())


def init_sums(n_words, layers, d, device):
    return {
        "word_sum": torch.zeros(n_words, layers, d, device=device),
        "word_n": torch.zeros(n_words, device=device),
        "gram": torch.zeros(layers, d, d, device=device),
    }


def accumulate_batch(sums, ids, acts, weights):
    sums["word_sum"].index_add_(0, ids, acts)
    sums["word_n"].index_add_(0, ids, torch.ones_like(weights))

    # Each word has unit total weight across all its passages.
    x = acts.transpose(0, 1)
    sums["gram"].baddbmm_(x.transpose(1, 2), x * weights[None, :, None])


def finalize_moments(sums) -> Moments:
    """Consume the accumulators, reusing word_sum for the means."""
    word_n = sums["word_n"]
    word_mu = sums["word_sum"].div_(word_n.clamp(min=1)[:, None, None])
    n = word_n.count_nonzero()
    mu = word_mu.sum(0) / n
    sigma = sums["gram"].div_(n)
    sigma.baddbmm_(mu.unsqueeze(2), mu.unsqueeze(1), alpha=-1) # Covariance matrix = 2nd moment matrix - mu @ mu^T
    return Moments(word_mu=word_mu, mu=mu, sigma=sigma, word_n=word_n)


def collect_moments(corpus, config, root, resume, rank, world) -> Moments | None:
    vocab = corpus.vocab
    model, tok = load_model(config)
    index = {word: i for i, word in enumerate(vocab)}
    counts = corpus.passage_counts
    weights = torch.tensor([1 / max(counts[w], 1) for w in vocab], device=model.device)
    layers = model.config.num_hidden_layers
    sums = init_sums(len(vocab), layers, model.config.hidden_size, model.device)

    signature = CheckpointSignature(
        base_model=config["base_model"], base_revision=config["base_revision"],
        dtype=str(model.dtype), max_length=config["max_length"],
        vocab=vocab, digest=corpus.digest,
    )
    seen = restore_checkpoint(resume, signature, sums, rank) if resume else 0
    max_length = config["max_length"]
    interval = config["checkpoint_every"]
    stream = passage_batches(corpus.paths, index, config["batch_size"] * world, seen)

    # Every rank sees the same global batch boundaries, including the final partial batch.
    with residual_capture(model) as capture, tqdm(
        total=sum(counts[w] for w in index), initial=seen, disable=rank != 0,
        desc="Collecting moments", unit="passage",
    ) as progress:
        for step, batch in enumerate(stream, 1):
            local = batch[rank::world]
            if local:
                ids, texts = zip(*local)
                ids = torch.tensor(ids, device=model.device)
                encoded = tok(list(texts), padding=True, return_tensors="pt",
                              truncation=True, max_length=max_length)
                activations = capture(encoded.to(model.device))
                accumulate_batch(sums, ids, activations, weights[ids])

            seen += len(batch)
            progress.update(len(batch))
            if interval and step % interval == 0:
                reduce_sums(sums, rank, world)
                if rank == 0:
                    save_checkpoint(root, signature, seen, sums)

    reduce_sums(sums, rank, world)
    if rank == 0:
        return finalize_moments(sums)


def moment_metadata(config, vocab, stats):
    layers, d = stats.mu.shape
    return {
        "base_model": config["base_model"], "base_revision": config["base_revision"],
        "words": vocab, "passages": int(stats.word_n.sum()),
        "n_blocks": layers, "d": d, "blocks": [0, layers - 1],
        "final_norm": False, "activation_space": "block_output_pre_final_norm_v1",
        "balanced": len(set(stats.word_n.tolist())) == 1,
    }


# -----------------------------------------------------------------------------
# Stage 2: solve the ridge system for each layer

def solve_layer(word_mu, mu, covariance, ridge_c):
    sigma = covariance.clone()
    lam = ridge_c * sigma.diagonal().mean()
    sigma.diagonal().add_(lam)
    centered = word_mu - mu
    templates = torch.cholesky_solve(centered.T, torch.linalg.cholesky(sigma)).T
    return templates, float(lam)


def solve_and_save_templates(root, stats, metadata, ridge_c):
    out = root / "templates"
    out.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    empty = (stats.word_n == 0).to(device)
    for layer, covariance in enumerate(tqdm(stats.sigma, desc="Solving templates", unit="layer")):
        templates, lam = solve_layer(stats.word_mu[:, layer].to(device),
                                     stats.mu[layer].to(device),
                                     covariance.to(device), ridge_c)
        templates[empty] = 0
        torch.save({"layer": layer, "ridge_c": ridge_c, "lambda": lam,
                    "final_norm": False, "templates": templates.cpu()},
                   out / f"layer_{layer:02d}.pt")

    keys = ("base_model", "base_revision", "blocks", "words", "activation_space", "passages")
    meta = {key: metadata[key] for key in keys}
    meta.update(ridge_c=ridge_c, vocabulary=len(meta["words"]), balanced_passages=metadata["balanced"])
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Templates saved to {out}")


# -----------------------------------------------------------------------------
# Entry point

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/gemma"))
    parser.add_argument("--resume", type=Path, help="path to checkpoint.pt")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    args.output.mkdir(parents=True, exist_ok=True)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = 0
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        rank = dist.get_rank()
    try:
        corpus = prepare_corpus()
        stats = collect_moments(corpus, config, args.output, args.resume, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()

    if rank == 0:
        metadata = moment_metadata(config, corpus.vocab, stats)
        torch.save({**metadata, **vars(stats.for_storage())}, args.output / "moments.pt")
        solve_and_save_templates(args.output, stats, metadata, config["ridge_c"])


if __name__ == "__main__":
    main()
