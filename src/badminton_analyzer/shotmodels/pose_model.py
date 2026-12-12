"""Shot type from the hitter's pose sequence: a small transformer encoder over 32 time steps."""
import torch
from torch import nn


class PoseTransformer(nn.Module):
    """(B, T, 51) normalised keypoints (x, y, conf for 17 joints) -> (B, n_classes) logits."""

    def __init__(self, n_classes: int = 8, d: int = 128, layers: int = 4, heads: int = 4, t: int = 32,
                 in_features: int = 51, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Linear(in_features, d)
        self.pos = nn.Parameter(torch.zeros(1, t, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.embed(x) + self.pos[:, : x.shape[1]])
        return self.head(self.norm(h).mean(dim=1))
