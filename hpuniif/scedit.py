"""
Adapted from: SCEdit
model -> https://github.com/modelscope/scepter/blob/main/scepter/modules/model/tuner/sce/scetuning.py
config -> https://github.com/modelscope/scepter/tree/main/scepter/methods/scedit/ctr
"""

from torch import nn


class CSCEAdapter(nn.Module):
    def __init__(self, c_in, c_emb, c_cond):
        super().__init__()

        self.proj = nn.Conv2d(c_cond, c_in, 1)

        # pw-conv is slightly faster than permute+linear
        self.tuner = nn.Sequential(
            nn.Conv2d(c_in, c_emb, 1), nn.GELU(), nn.Conv2d(c_emb, c_in, 1)
        )

    def forward(self, x, condition):
        proj_cond = self.proj(condition)

        return self.tuner(x + proj_cond) + proj_cond + x
