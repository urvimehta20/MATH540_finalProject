"""Incidence-matrix HGNN, clique-expansion GCN, and hyperedge decoder."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class IncidenceConv(nn.Module):
    """Vertex -> hyperedge -> vertex convolution on H (HNHN-style)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W_e = nn.Linear(in_dim, out_dim)
        self.W_v = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        # H: n x m
        if H.numel() == 0 or H.shape[1] == 0:
            return self.W_v(self.W_e(x))
        edge_deg = H.sum(dim=0).clamp(min=1.0)
        node_deg = H.sum(dim=1).clamp(min=1.0)
        e = torch.relu(self.W_e(H.t() @ x) / edge_deg.unsqueeze(-1))
        v = torch.relu(self.W_v(H @ e) / node_deg.unsqueeze(-1))
        return v


class SpectralHGNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(n_layers):
            layers.append(IncidenceConv(d, hidden_dim))
            d = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.dropout = dropout
        self.out_dim = hidden_dim
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def encode(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, H)
            if i < len(self.layers) - 1:
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def score(self, z: torch.Tensor, members: Sequence[int]) -> torch.Tensor:
        zi = z[list(members)]
        pooled = torch.cat(
            [
                zi.mean(dim=0),
                zi.max(dim=0).values,
                zi.std(dim=0, unbiased=False),
                (zi.max(dim=0).values - zi.min(dim=0).values),
            ]
        )
        span = torch.tensor(
            [(max(members) - min(members)) / max(z.shape[0] - 1, 1), float(len(members))],
            device=z.device,
            dtype=z.dtype,
        )
        return self.decoder(torch.cat([pooled, span]))

    def score_batch(self, z: torch.Tensor, batch: List[Sequence[int]]) -> torch.Tensor:
        return torch.stack([self.score(z, members) for members in batch], dim=0)


class CliqueGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.W1 = nn.Linear(in_dim, hidden_dim)
        self.W2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.out_dim = hidden_dim

    def encode(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        deg = A.sum(dim=1)
        A_hat = A + torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
        d = (deg + 1.0).clamp(min=1.0)
        D_inv_sqrt = torch.diag(torch.pow(d, -0.5))
        norm = D_inv_sqrt @ A_hat @ D_inv_sqrt
        h = torch.relu(norm @ self.W1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = torch.relu(norm @ self.W2(h))
        return h

    def score(self, z: torch.Tensor, members: Sequence[int]) -> torch.Tensor:
        zi = z[list(members)]
        pooled = torch.cat(
            [
                zi.mean(dim=0),
                zi.max(dim=0).values,
                zi.std(dim=0, unbiased=False),
                (zi.max(dim=0).values - zi.min(dim=0).values),
            ]
        )
        span = torch.tensor(
            [(max(members) - min(members)) / max(z.shape[0] - 1, 1), float(len(members))],
            device=z.device,
            dtype=z.dtype,
        )
        return self.decoder(torch.cat([pooled, span]))

    def score_batch(self, z: torch.Tensor, batch: List[Sequence[int]]) -> torch.Tensor:
        return torch.stack([self.score(z, members) for members in batch], dim=0)


def split_incidence(H: np.ndarray, keep_idx: Sequence[int]) -> np.ndarray:
    if H.shape[1] == 0:
        return H
    return H[:, list(keep_idx)]
