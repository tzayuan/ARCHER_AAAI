"""Readout heads for pre-pixel states and raw tokens."""

import torch
from torch import nn
from torch.nn import functional as F


class AttentionAccess(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.empty(input_dim))
        nn.init.normal_(self.query, std=input_dim**-0.5)
        self.projection = nn.Linear(input_dim, output_dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(sequence @ self.query, dim=1).unsqueeze(-1)
        return self.projection((sequence * weights).sum(dim=1))


class MeanAccess(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.projection = nn.Linear(input_dim, output_dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return self.projection(sequence.mean(dim=1))


class ParameterMatchedTokenAccess(nn.Module):
    def __init__(self, input_dim: int, width: int, output_dim: int):
        super().__init__()
        self.expand = nn.Linear(input_dim, width)
        self.query = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.query, std=width**-0.5)
        self.projection = nn.Linear(width, output_dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        sequence = F.gelu(self.expand(sequence))
        weights = torch.softmax(sequence @ self.query, dim=1).unsqueeze(-1)
        return self.projection((sequence * weights).sum(dim=1))


def load_head(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["route"] == "ARCHERAttention" and payload["layer"] == 7:
        head = AttentionAccess(payload["input_dim"], payload["output_dim"])
    elif payload["route"] == "RawTokenParamMatched":
        head = ParameterMatchedTokenAccess(payload["input_dim"], payload["width"], payload["output_dim"])
    else:
        raise ValueError(f"Unsupported readout in {path}")
    head.load_state_dict(payload["state_dict"])
    return head.eval()
