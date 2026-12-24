"""SD-Turbo U-Net with SCEdit adapters on the twelve skip connections."""

from pathlib import Path

import torch
from torch import nn

from .scedit import CSCEAdapter


class ControlledUNet(nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet
        embedding = Path(__file__).with_name("sd_null_emb.pt")
        self.register_buffer(
            "null_embeds", torch.load(embedding, map_location="cpu", weights_only=True)
        )
        channels = [320] * 4 + [640] * 3 + [1280] * 5
        self.csc_editors = nn.ModuleList(CSCEAdapter(c, c, 256) for c in channels)

    def forward(self, sample, control, timesteps):
        context = self.null_embeds.expand(sample.size(0), -1, -1)
        emb = self.unet.time_embedding(self.unet.time_proj(timesteps).to(sample.dtype))
        x = self.unet.conv_in(sample)
        skips = [x]
        for block in self.unet.down_blocks:
            kwargs = (
                {"encoder_hidden_states": context}
                if getattr(block, "has_cross_attention", False)
                else {}
            )
            x, features = block(x, emb, **kwargs)
            skips.extend(features)
        x = self.unet.mid_block(x, emb, encoder_hidden_states=context)
        skips = [
            adapter(feature, control[feature.shape[-1]])
            for adapter, feature in zip(self.csc_editors, skips, strict=True)
        ]
        for block in self.unet.up_blocks:
            count = len(block.resnets)
            kwargs = (
                {"encoder_hidden_states": context}
                if getattr(block, "has_cross_attention", False)
                else {}
            )
            x = block(x, tuple(skips[-count:]), emb, **kwargs)
            del skips[-count:]
        return self.unet.conv_out(self.unet.conv_act(self.unet.conv_norm_out(x)))
