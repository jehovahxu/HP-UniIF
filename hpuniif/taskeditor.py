import torch
import torch.nn.functional as F
from torch import Tensor, nn


class TaskFeatureAdapter(nn.Module):
    def __init__(
        self,
        c_out=512,
        c_skip=256,
        prompt_len=1,
        last_layer=False,
        condition_dim: int | None = None,
        next_condition_dim: int | None = None,
    ):
        """
        c_out: output channel, align to the latent features, fixed in 512
        c_skip: residual feature dimension, default: 512, 256, 128
        prompt_len: length of condition prompt
        condition_dim: task-condition channel width consumed at this stage
        next_condition_dim: task-condition channel width passed to the next stage
        """
        super().__init__()
        c_emb = c_skip
        self.t_gate1 = nn.Conv2d(c_skip, c_emb, 1)
        self.t_gate2 = nn.Conv2d(c_emb, c_skip, 1)
        self.conv_out = nn.Conv2d(c_skip + c_out, c_out, 1)

        ############## Condition Gate ###########
        self.prompt_dim = int(condition_dim or c_emb)
        self.prompt_len = prompt_len

        hidden_dim = self.prompt_dim * prompt_len
        # filter-gate, input: res_feat (B, C, H, W)
        self.filter_gate = nn.Sequential(
            nn.InstanceNorm2d(c_skip),  # (B, C, H, W)
            nn.Conv2d(c_skip, c_skip, kernel_size=3, padding=1),  # (B, C, H, W)
            nn.GELU(),  # (B, C, H, W)
            nn.Conv2d(c_skip, hidden_dim, kernel_size=3, padding=1),  # (B, T*D, H, W)
            nn.AdaptiveAvgPool2d(1),  # (B, T*D)
        )  # -> reshape to (B, T, D), then F.softmax(x, dim=-1)          # (B, T, D)

        # info-gate, input: res_feat (B, C, H, W)
        self.info_gate = nn.Sequential(
            nn.InstanceNorm2d(c_skip),  # (B, C, H, W)
            nn.Conv2d(c_skip, c_skip, kernel_size=3, padding=1),  # (B, C, H, W)
            nn.GELU(),  # (B, C, H, W)
            nn.Conv2d(c_skip, hidden_dim, kernel_size=3, padding=1),  # (B, T*D, H, W)
            nn.AdaptiveAvgPool2d(1),  # (B, T*D)
        )  # -> reshape to (B, T, D), then F.softmax(x, dim=-1)          # (B, T, D)

        # content_trans, input: res_feat (B, C, H, W)
        self.content_trans = nn.Sequential(
            nn.InstanceNorm2d(c_skip),  # (B, C, H, W)
            nn.Conv2d(c_skip, c_skip, kernel_size=3, padding=1),  # (B, C, H, W)
            nn.GELU(),  # (B, C, H, W)
            nn.Conv2d(c_skip, hidden_dim, kernel_size=3, padding=1),  # (B, T*D, H, W)
            nn.AdaptiveAvgPool2d(1),  # (B, T*D)
            nn.Tanh(),  # (B, T*D)
        )  # -> reshape to (B, T, D)                                     # (B, T, D)

        # out-gate, input: condition (B, T, D), reshape to (B, T*D)
        self.out_gate = nn.Sequential(
            nn.Linear(hidden_dim, c_emb),  # (B, D)
            nn.Tanh(),  # (B, D)
        )

        self.last_layer = last_layer
        if not self.last_layer:
            output_dim = int(
                next_condition_dim
                if next_condition_dim is not None
                else max(1, self.prompt_dim // 2)
            )
            self.prompt_trans = nn.Sequential(
                nn.Linear(self.prompt_dim, output_dim), nn.GELU()
            )

    def forward(self, x: Tensor, skip: Tensor, condition: Tensor):
        """
        x: (B, 512, h, w)
        skip: (B, C, h, w)
        condition: (B, T, D)
        """
        B, _C, _, _ = skip.shape
        # Condition Gate
        f_value = self.filter_gate(skip)  # (B, C, H, W) to (B, T*D)
        f_value = f_value.contiguous().view(
            B, self.prompt_len, self.prompt_dim
        )  # (B, T, D)
        f_value = F.softmax(f_value, dim=-1)  # (B, T, D)

        i_value = self.info_gate(skip)  # (B, C, H, W) to (B, T*D)
        i_value = i_value.contiguous().view(
            B, self.prompt_len, self.prompt_dim
        )  # (B, T, D)
        i_value = F.softmax(i_value, dim=-1)  # (B, T, D)

        c_value = self.content_trans(skip)  # (B, C, H, W) to (B, T*D)
        c_value = c_value.contiguous().view(
            B, self.prompt_len, self.prompt_dim
        )  # (B, T, D)

        update_condition = (f_value * condition) + (i_value * c_value)  # (B, T, D)
        condition_weight = update_condition.contiguous().view(
            B, self.prompt_len * self.prompt_dim
        )  # (B, T*D)
        o_value = (
            self.out_gate(condition_weight).unsqueeze(-1).unsqueeze(-1)
        )  # (B, D, 1, 1)
        # selective condition feature
        hidden_skip = self.t_gate1(skip)  # (B, D, H, W)
        hidden_skip = o_value * hidden_skip  # (B, D, H, W)
        hidden_skip = self.t_gate2(hidden_skip)  # (B, C, H, W)
        skip = skip + hidden_skip  # (B, C, H, W)

        # mixing
        x = x + self.conv_out(torch.cat([x, skip], dim=1))  # (B, C, H, W)

        # output condition
        new_condition = None
        if not self.last_layer:
            new_condition = self.prompt_trans(update_condition)  # (B, T, D//2)

        return x, new_condition
