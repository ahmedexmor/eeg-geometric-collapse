# Copyright 2026 Ahmed El Badaoui and co-authors
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Model-agnostic PyTorch diagnostic hook probe and synthetic demo probes.

The two tiny reference classifiers defined here (CollapsedEEGProbe and
RegularizedEEGProbe) are minimal synthetic demonstrators ONLY. They illustrate
the three diagnostic signatures from El Badaoui et al., Signals 2026, 7(4), 76
without reproducing any separate unpublished model training pipelines.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eeg_collapse.dirichlet import build_distance_adjacency, propagation_matrix


class DiagnosticProbe:
    """Attach forward hooks to named PyTorch modules to capture intermediate tensors.

    Example
    -------
    >>> probe = DiagnosticProbe(model, layer_names=["gcn1", "gcn2", "encoder"])
    >>> _ = model(x)
    >>> feats = probe.get_numpy("encoder")
    >>> probe.close()
    """

    def __init__(self, model: nn.Module, layer_names: Iterable[str]) -> None:
        self.model = model
        self.layer_names = list(layer_names)
        self._outputs: dict[str, list[torch.Tensor]] = {name: [] for name in self.layer_names}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

        named_modules = dict(model.named_modules())
        missing = [name for name in self.layer_names if name not in named_modules]
        if missing:
            raise KeyError(f"Modules not found in model: {missing}")

        for name in self.layer_names:
            module = named_modules[name]
            handle = module.register_forward_hook(self._make_hook(name))
            self._handles.append(handle)

    def _make_hook(self, name: str):
        def hook(_module: nn.Module, _inputs: tuple, output: object) -> None:
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(tensor, torch.Tensor):
                self._outputs[name].append(tensor.detach().cpu())

        return hook

    def clear(self) -> None:
        """Clear all captured tensors while keeping hooks attached."""
        for name in self._outputs:
            self._outputs[name].clear()

    def get_tensors(self, name: str) -> list[torch.Tensor]:
        """Return captured CPU tensors for ``name``."""
        if name not in self._outputs:
            raise KeyError(f"Layer '{name}' is not registered on this probe.")
        return list(self._outputs[name])

    def get_numpy(self, name: str, concat: bool = False) -> np.ndarray | list[np.ndarray]:
        """Return captured activations as NumPy arrays (optionally concatenated on dim 0)."""
        tensors = self.get_tensors(name)
        if not tensors:
            raise RuntimeError(f"No activations captured yet for layer '{name}'.")
        if concat:
            return torch.cat(tensors, dim=0).numpy()
        return [t.numpy() for t in tensors]

    def close(self) -> None:
        """Remove all registered forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> DiagnosticProbe:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


class _FixedGraphLayer(nn.Module):
    """Minimal static graph propagation layer for diagnostic demonstrations."""

    def __init__(
        self,
        prop: np.ndarray,
        in_dim: int,
        out_dim: int,
        residual: float = 0.0,
        activation: bool = False,
    ):
        super().__init__()
        self.register_buffer("prop", torch.tensor(prop, dtype=torch.float32))
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.residual = float(residual)
        self.activation = activation

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, N, d)
        propagated = torch.einsum("ij,bjd->bid", self.prop, h)
        out = self.proj(propagated)
        if self.activation:
            out = F.gelu(out)
        if self.residual > 0.0 and h.shape[-1] == out.shape[-1]:
            out = (1.0 - self.residual) * out + self.residual * h
        return out


class CollapsedEEGProbe(nn.Module):
    """Synthetic baseline probe exhibiting over-smoothing and low-rank collapse."""

    def __init__(
        self,
        num_channels: int = 32,
        in_features: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 4,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        # Dense adjacency with strong volume-conduction coupling + self-loops.
        adj = np.ones((num_channels, num_channels), dtype=np.float64) * 0.85
        np.fill_diagonal(adj, 1.0)
        prop = propagation_matrix(adj, add_self_loops=True)

        self.gcn_layers = nn.ModuleList()
        for i in range(num_layers):
            in_d = in_features if i == 0 else hidden_dim
            layer = _FixedGraphLayer(prop, in_d, hidden_dim, residual=0.0)
            nn.init.orthogonal_(layer.proj.weight)
            self.gcn_layers.append(layer)

        # Low-rank bottleneck projection induces dimensional collapse (NRUI < 0.70).
        self.bottleneck = nn.Linear(hidden_dim, 4, bias=False)
        self.encoder = nn.Linear(4, hidden_dim, bias=False)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.gcn_layers:
            h = layer(h)
        pooled = h.mean(dim=1)
        z = self.encoder(self.bottleneck(pooled))
        return self.classifier(z)


class RegularizedEEGProbe(nn.Module):
    """Synthetic demo probe applying hollow graph, residual skip, and hypersphere norm."""

    def __init__(
        self,
        num_channels: int = 32,
        in_features: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 4,
        num_classes: int = 3,
        noise_scale: float = 0.2,
    ) -> None:
        super().__init__()
        adj = build_distance_adjacency(num_channels, decay=3.0, threshold=0.25, hollow=True)
        prop = propagation_matrix(adj, add_self_loops=False)
        self.noise_scale = float(noise_scale)

        self.gcn_layers = nn.ModuleList()
        for i in range(num_layers):
            in_d = in_features if i == 0 else hidden_dim
            res = 0.0 if i == 0 else 0.75
            layer = _FixedGraphLayer(prop, in_d, hidden_dim, residual=res, activation=True)
            nn.init.orthogonal_(layer.proj.weight)
            self.gcn_layers.append(layer)

        self.encoder = _HypersphereEncoder(hidden_dim, noise_scale=self.noise_scale)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.gcn_layers:
            h = layer(h)
        pooled = h.mean(dim=1)
        z = self.encoder(pooled)
        return self.classifier(z)


class _HypersphereEncoder(nn.Module):
    """Linear projection with unit-hypersphere normalization and isotropic noise."""

    def __init__(self, dim: int, noise_scale: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.noise_scale = float(noise_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(self.proj(x))
        z = F.normalize(z, p=2, dim=-1)
        if self.noise_scale > 0.0:
            z = z + self.noise_scale * torch.randn_like(z)
        return z
