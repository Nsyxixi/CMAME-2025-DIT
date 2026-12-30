"""Remove only conditioning-encoder FiLM. Never change U-Net's noise modulation."""
import torch
from torch import nn


class PlainFieldEmbeddings(nn.Module):
    """E: linear projection of [Voronoi, mask]. F: projection of Voronoi alone."""
    def __init__(self, original, include_mask):
        super().__init__()
        self.patch_embedding = original.patch_embedding
        self.register_buffer('pos_embed', original.pos_embed, persistent=False)
        if include_mask:
            # Copy the baseline field kernels and the shift half of the mask kernels.
            # The joint projection has one bias, initialized to the sum (zero).
            x = self.patch_embedding.proj
            m = original.sensing_array_patch_embedding.proj
            assert m.out_channels == 2*x.out_channels
            joint = nn.Conv2d(x.in_channels+1, x.out_channels, x.kernel_size, stride=x.stride)
            with torch.no_grad():
                joint.weight.copy_(torch.cat((x.weight, m.weight[x.out_channels:]), dim=1))
                joint.bias.copy_(x.bias + m.bias[x.out_channels:])
            self.patch_embedding.proj = joint

    def forward(self, pixel_values):
        return self.patch_embedding(pixel_values) + self.pos_embed
