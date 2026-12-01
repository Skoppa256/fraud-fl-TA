"""CUDA-graph training and inference for the small torch models (FFD, BERT).

Why: FFD and BERT are small (13 input features, batch 64/80), so on the GPU every
step costs far more in kernel *launches* than in arithmetic — under WSL2 a BERT
step took ~6 ms on its own. Recording one step as a CUDA graph and replaying it
launches the same kernels, in the same order, on the same data, so the result is
bit-for-bit the eager result (checked on the GPU box, 2026-12-01: weights equal
with max|diff| = 0 after full epochs, dropout included) at 5-7x the speed.

Exactness contract — the graphed path must reproduce the eager code it replaces:

* ``train_epochs`` replaces ``DataLoader(TensorDataset(x, y), batch_size,
  shuffle=True)`` + ``zero_grad / loss.backward / step``. Per epoch the DataLoader
  draws two int64 values from torch's global CPU generator (the iterator's
  ``_base_seed``, then RandomSampler's seed) and shuffles with
  ``randperm(n, Generator(seed))``; batches are consecutive slices of that
  permutation, the last one partial. ``_epoch_permutation`` makes the same two
  draws at the same point, so the batches — and torch's CPU RNG state afterwards —
  are identical. Gradients are zeroed inside the graph rather than set to None;
  ``0 + g == g`` exactly.
* ``predict_proba`` replaces the chunked ``softmax(model(x))`` loop with the same
  chunk size; full chunks replay a graph, the last partial chunk runs eagerly.

Anything else (CPU device, tiny inputs, or ``FRAUD_FL_CUDA_GRAPHS=0``) runs the
original eager code unchanged.
"""

from __future__ import annotations

import copy
import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ENV_SWITCH = "FRAUD_FL_CUDA_GRAPHS"


def graphs_enabled(device: torch.device) -> bool:
    """CUDA graphs only on a CUDA device, and only unless switched off."""
    return torch.device(device).type == "cuda" and os.environ.get(ENV_SWITCH, "1") != "0"


_WARMUP_STREAMS: dict = {}


def _warmup_stream(device) -> "torch.cuda.Stream":
    """One side stream per device, reused for every warm-up.

    cuBLAS keeps a workspace for every stream it has seen (32 MiB under
    CUBLAS_WORKSPACE_CONFIG=:4096:8) and never frees it, so a new stream per
    warm-up leaked 64 MiB per client round on the VM (2026-12-01).
    """
    dev = torch.device(device)
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _WARMUP_STREAMS:
        _WARMUP_STREAMS[key] = torch.cuda.Stream(device=dev)
    return _WARMUP_STREAMS[key]


def _epoch_permutation(n: int) -> torch.Tensor:
    """The row order one epoch of ``DataLoader(..., shuffle=True)`` would use."""
    torch.empty((), dtype=torch.int64).random_()  # _BaseDataLoaderIter._base_seed
    seed = int(torch.empty((), dtype=torch.int64).random_().item())  # RandomSampler
    gen = torch.Generator()
    gen.manual_seed(seed)
    return torch.randperm(n, generator=gen)


class EpochTrainer:
    """One shuffled epoch at a time over ``(x, y)``; see the module docstring.

    Construct it where the eager code built its ``DataLoader`` (after the model,
    optimizer and seeding), then call ``epoch()`` once per epoch. ``epoch()``
    returns the per-step losses as Python floats in step order — the values
    ``float(loss.item())`` gives in the eager loop — when ``keep_losses`` is set,
    else ``None``. It puts the model in train mode itself, so evaluating between
    epochs is fine.
    """

    def __init__(
        self,
        model: nn.Module,
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        keep_losses: bool = False,
    ) -> None:
        self.model, self.optimizer, self.criterion = model, optimizer, criterion
        self.batch_size, self.keep_losses = int(batch_size), bool(keep_losses)
        self.n = int(len(x))
        self.graphed = graphs_enabled(model.device) and self.n >= self.batch_size
        if not self.graphed:
            dataset = TensorDataset(
                torch.from_numpy(x.astype(np.float32)),
                torch.from_numpy(y.astype(np.int64)),
            )
            self.loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            return

        dev = model.device
        self.xd = torch.from_numpy(x.astype(np.float32)).to(dev)
        self.yd = torch.from_numpy(y.astype(np.int64)).to(dev)
        self.static_x = torch.zeros((self.batch_size,) + tuple(self.xd.shape[1:]),
                                    dtype=self.xd.dtype, device=dev)
        self.static_y = torch.zeros((self.batch_size,), dtype=self.yd.dtype, device=dev)
        self.params = [p for p in model.parameters() if p.requires_grad]
        model.train()

        # Warm up on a throwaway copy (cuBLAS/cuDNN handles, allocator) so the real
        # model, its optimizer state and both RNG streams are untouched by it.
        cuda_rng = torch.cuda.get_rng_state(dev)
        side = _warmup_stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            warm = copy.deepcopy(model)
            warm.train()
            for _ in range(3):
                for p in warm.parameters():
                    p.grad = None
                criterion(warm(self.static_x), self.static_y).backward()
            del warm
        torch.cuda.current_stream(dev).wait_stream(side)
        torch.cuda.set_rng_state(cuda_rng, dev)

        for p in self.params:
            p.grad = torch.zeros_like(p)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for p in self.params:
                p.grad.zero_()
            self.static_loss = criterion(model(self.static_x), self.static_y)
            self.static_loss.backward()
        torch.cuda.set_rng_state(cuda_rng, dev)  # capture records dropout, it does not draw

        self.n_full = self.n // self.batch_size
        self.n_steps = self.n_full + (1 if self.n % self.batch_size else 0)
        self.loss_buf = (torch.empty(self.n_steps, dtype=self.static_loss.dtype, device=dev)
                         if self.keep_losses else None)

    def epoch(self) -> Optional[List[float]]:
        model, optimizer, criterion = self.model, self.optimizer, self.criterion
        model.train()
        if not self.graphed:  # the original loop, verbatim
            losses: List[float] = []
            for xb, yb in self.loader:
                xb, yb = xb.to(model.device), yb.to(model.device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                if self.keep_losses:
                    losses.append(float(loss.item()))
            return losses if self.keep_losses else None

        bs = self.batch_size
        perm = _epoch_permutation(self.n).to(model.device)
        for k in range(self.n_full):
            idx = perm[k * bs:(k + 1) * bs]
            self.static_x.copy_(self.xd[idx])
            self.static_y.copy_(self.yd[idx])
            self.graph.replay()
            optimizer.step()
            if self.loss_buf is not None:
                # detach: copying a grad-carrying loss records a CopySlices node per
                # step; over 20 PaySim epochs (~1.1M steps) that chain overflowed the
                # C stack when freed (segfault, seed 1 on the VM, 2026-12-01).
                self.loss_buf[k].copy_(self.static_loss.detach())
        if self.n_full < self.n_steps:  # last partial batch, eagerly (grads are tensors, not None)
            idx = perm[self.n_full * bs:]
            for p in self.params:
                p.grad.zero_()
            loss = criterion(model(self.xd[idx]), self.yd[idx])
            loss.backward()
            optimizer.step()
            if self.loss_buf is not None:
                self.loss_buf[self.n_full].copy_(loss.detach())
        return [float(v) for v in self.loss_buf.tolist()] if self.loss_buf is not None else None

    def release(self) -> None:
        """Free the graph, its private memory pool and the GPU copy of the data.

        A Flower client is rebuilt every round inside a long-lived Ray actor; without
        this, each round's graph pool stays cached in the actor, five actors fill an
        8 GB card within a cell, and WSL2 then pages GPU memory to the host (rounds
        slowed from 4 s to 50 s on the VM). Freeing memory changes no value.
        """
        if self.graphed:
            for name in ("graph", "static_x", "static_y", "static_loss", "loss_buf", "xd", "yd"):
                if hasattr(self, name):
                    delattr(self, name)
            self.graphed = False
            torch.cuda.empty_cache()


def train_epochs(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> None:
    """``epochs`` shuffled epochs over ``(x, y)``, as the clients' eager loop ran them."""
    trainer = EpochTrainer(model, x, y, batch_size, optimizer, criterion)
    try:
        for _ in range(int(epochs)):
            trainer.epoch()
    finally:
        trainer.release()


def predict_proba(model: nn.Module, x_np: np.ndarray, batch_size: int) -> np.ndarray:
    """``softmax(model(x))`` in chunks of ``batch_size``, in eval mode, as float32 (N, C).

    Same chunking and arithmetic as the models' own eager loops.
    """
    model.eval()
    x_all = np.ascontiguousarray(x_np, dtype=np.float32)
    n = x_all.shape[0]
    dev = model.device
    with torch.no_grad():
        if not graphs_enabled(dev) or n < 2 * batch_size:
            parts = []
            for start in range(0, n, batch_size):
                xb = torch.from_numpy(x_all[start:start + batch_size]).to(dev)
                parts.append(torch.softmax(model(xb), dim=1).cpu().numpy())
            return np.concatenate(parts, axis=0) if parts else np.empty((0, 2), np.float32)

        static_x = torch.from_numpy(x_all[:batch_size]).to(dev)
        side = _warmup_stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(2):
                torch.softmax(model(static_x), dim=1)
        torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = torch.softmax(model(static_x), dim=1)

        out = None
        n_full = n // batch_size
        for k in range(n_full):
            static_x.copy_(torch.from_numpy(x_all[k * batch_size:(k + 1) * batch_size]))
            graph.replay()
            chunk = static_out.cpu().numpy()
            if out is None:
                out = np.empty((n, chunk.shape[1]), dtype=chunk.dtype)
            out[k * batch_size:(k + 1) * batch_size] = chunk
        if n_full * batch_size < n:
            xb = torch.from_numpy(x_all[n_full * batch_size:]).to(dev)
            out[n_full * batch_size:] = torch.softmax(model(xb), dim=1).cpu().numpy()
        del graph, static_x, static_out  # see EpochTrainer.release
        torch.cuda.empty_cache()
        return out
