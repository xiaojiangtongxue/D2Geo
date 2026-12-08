"""
Directional Spatial Decoder (DSD) module for geo-aware cross-view retrieval.
Injects geometric priors into cross-attention to align satellite image patches
with directional text queries (Left, Front, Right).
"""

import torch
import torch.nn as nn
import math


class DirectionalSpatialDecoder(nn.Module):
    """
    Decodes satellite patch features into three directional visual features
    (Left, Front, Right) using learnable directional queries with geometrically
    initialized spatial attention biases.
    """

    def __init__(self, dim=768, num_heads=8, num_layers=2, grid_size=24):
        super().__init__()
        self.dim = dim

        # Learnable directional queries for Left, Front, Right
        self.direction_queries = nn.Parameter(torch.randn(3, dim) * 0.02)

        # Learnable spatial attention bias with geometric prior initialization
        self.spatial_bias = nn.Parameter(torch.zeros(3, grid_size * grid_size))
        self._init_geometric_prior(grid_size)

        # Deep cross-attention decoder layers
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'cross_attn': nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=0.1),
                'norm1': nn.LayerNorm(dim),
                'ffn': nn.Sequential(
                    nn.Linear(dim, dim * 4),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(dim * 4, dim)
                ),
                'norm2': nn.LayerNorm(dim)
            }) for _ in range(num_layers)
        ])

    def _init_geometric_prior(self, grid_size):
        """Initialize spatial bias with geometric angular sectors."""
        y, x = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing='ij')
        cx, cy = grid_size / 2.0 - 0.5, grid_size / 2.0 - 0.5
        angle = torch.atan2(cy - y, x - cx) * 180 / math.pi

        mask_f = (angle >= 30) & (angle <= 150)
        mask_l = (angle >= 150) | (angle <= -90)
        mask_r = (angle >= -90) & (angle <= 30)

        with torch.no_grad():
            self.spatial_bias[0].masked_fill_(~mask_l.flatten(), -9.0)
            self.spatial_bias[1].masked_fill_(~mask_f.flatten(), -9.0)
            self.spatial_bias[2].masked_fill_(~mask_r.flatten(), -9.0)

    def forward(self, patch_feats):
        """
        Args:
            patch_feats: [B, N_patches, D] satellite patch features

        Returns:
            v_l, v_f, v_r: [B, D] directional visual features
        """
        B = patch_feats.shape[0]

        # Expand queries to batch size: [B, 3, D]
        q = self.direction_queries.unsqueeze(0).expand(B, -1, -1)

        # Expand attention bias for multi-head: [B * num_heads, 3, N_patches]
        bias = self.spatial_bias.unsqueeze(0).expand(B, -1, -1)
        num_heads = self.layers[0]['cross_attn'].num_heads
        attn_mask = bias.repeat_interleave(num_heads, dim=0)

        # Iterative cross-attention decoding
        for layer in self.layers:
            q_res = q
            q, _ = layer['cross_attn'](
                query=layer['norm1'](q),
                key=patch_feats,
                value=patch_feats,
                attn_mask=attn_mask
            )
            q = q + q_res
            q = q + layer['ffn'](layer['norm2'](q))

        # Split into three directional features
        v_l = q[:, 0, :]
        v_f = q[:, 1, :]
        v_r = q[:, 2, :]

        return v_l, v_f, v_r