import torch
import torch.nn.functional as F
from torch import nn

from .nafnet_arch import LayerNorm2d, NAFBlock


class SCAM(nn.Module):
    """
    Stereo Cross Attention Module (SCAM)
    """

    def __init__(self, c):
        super().__init__()
        self.scale = c**-0.5

        self.norm_l = LayerNorm2d(c)
        self.norm_r = LayerNorm2d(c)
        self.l_proj1 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.r_proj1 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

        self.l_proj2 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.r_proj2 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)

    def forward(self, x_l, x_r):
        Q_l = self.l_proj1(self.norm_l(x_l)).permute(0, 2, 3, 1)  # B, H, W, c
        Q_r_T = self.r_proj1(self.norm_r(x_r)).permute(
            0, 2, 1, 3
        )  # B, H, c, W (transposed)

        V_l = self.l_proj2(x_l).permute(0, 2, 3, 1)  # B, H, W, c
        V_r = self.r_proj2(x_r).permute(0, 2, 3, 1)  # B, H, W, c

        # (B, H, W, c) x (B, H, c, W) -> (B, H, W, W)
        attention = torch.matmul(Q_l, Q_r_T) * self.scale

        F_r2l = torch.matmul(torch.softmax(attention, dim=-1), V_r)  # B, H, W, c
        F_l2r = torch.matmul(
            torch.softmax(attention.permute(0, 1, 3, 2), dim=-1), V_l
        )  # B, H, W, c

        # scale
        F_r2l = F_r2l.permute(0, 3, 1, 2) * self.beta
        F_l2r = F_l2r.permute(0, 3, 1, 2) * self.gamma
        return x_l + F_r2l, x_r + F_l2r


class StagePromptPool(nn.Module):
    """Query-key prompt retrieval for blind degradation adaptation."""

    def __init__(
        self,
        sample_dim: int,
        skip_dim: int,
        pool_size: int = 24,
        topk: int = 4,
        key_dim: int | None = None,
        route_names: list[str] | None = None,
        router_size: int | None = None,
        task_names: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.pool_size = pool_size
        self.topk = topk
        self.key_dim = key_dim or min(256, max(64, skip_dim))
        query_dim = sample_dim + (skip_dim * 3)
        hidden_dim = max(self.key_dim, skip_dim * 2)

        self.query_proj = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.key_dim),
        )
        self.keys = nn.Parameter(torch.empty(pool_size, self.key_dim))
        self.prompts = nn.Parameter(torch.empty(pool_size, skip_dim))

        route_names = route_names or task_names or []
        self.route_names = list(route_names)
        self.router_size = max(len(self.route_names), router_size or 0)
        if self.router_size > 0:
            self.router = nn.Sequential(
                nn.Linear(query_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.router_size),
            )
            self.route_key_bias = nn.Parameter(
                torch.empty(self.router_size, self.key_dim)
            )
            self.route_prompt_bias = nn.Parameter(
                torch.empty(self.router_size, skip_dim)
            )
        else:
            self.router = None
            self.register_parameter("route_key_bias", None)
            self.register_parameter("route_prompt_bias", None)

        nn.init.normal_(self.keys, std=0.02)
        nn.init.normal_(self.prompts, std=0.02)
        if self.router_size > 0:
            nn.init.normal_(self.route_key_bias, std=0.02)
            nn.init.normal_(self.route_prompt_bias, std=0.02)

    def forward(
        self,
        sample: torch.Tensor,
        raw_1: torch.Tensor,
        raw_2: torch.Tensor,
    ) -> torch.Tensor:
        query_stats = torch.cat(
            [
                sample.mean(dim=(-2, -1)),
                raw_1.mean(dim=(-2, -1)),
                raw_2.mean(dim=(-2, -1)),
                (raw_1 - raw_2).abs().mean(dim=(-2, -1)),
            ],
            dim=1,
        )
        query = self.query_proj(query_stats)

        route_prompt = 0.0
        if self.router is not None:
            router_logits = self.router(query_stats)
            self.router_logits = router_logits
            router_probs = router_logits.softmax(dim=-1)
            query = query + router_probs @ self.route_key_bias
            route_prompt = router_probs @ self.route_prompt_bias

        query = F.normalize(query, dim=-1)
        keys = F.normalize(self.keys, dim=-1)
        sim = query @ keys.t()

        topk = min(self.topk, self.pool_size)
        scores, indices = sim.topk(topk, dim=-1)
        weights = scores.softmax(dim=-1)
        selected_prompts = self.prompts[indices]
        prompt = torch.sum(selected_prompts * weights.unsqueeze(-1), dim=1)
        if self.router is not None:
            prompt = prompt + route_prompt
        return prompt


class PromptAwareCrossModalAdapter(nn.Module):
    """Use the decoder sample as query and dual skip features as memory."""

    def __init__(self, sample_dim: int, skip_dim: int) -> None:
        super().__init__()
        self.sample_in = nn.Conv2d(sample_dim, skip_dim, kernel_size=1, bias=False)
        self.q_conv = nn.Conv2d(skip_dim, skip_dim, kernel_size=1, bias=False)
        self.k_conv_vi = nn.Conv2d(skip_dim, skip_dim, kernel_size=1, bias=False)
        self.v_conv_vi = nn.Conv2d(skip_dim, skip_dim, kernel_size=1, bias=False)
        self.k_conv_ir = nn.Conv2d(skip_dim, skip_dim, kernel_size=1, bias=False)
        self.v_conv_ir = nn.Conv2d(skip_dim, skip_dim, kernel_size=1, bias=False)

        self.prompt_q = nn.Linear(skip_dim, skip_dim)
        self.prompt_vi = nn.Linear(skip_dim, skip_dim)
        self.prompt_ir = nn.Linear(skip_dim, skip_dim)

        self.temperature = nn.Parameter(torch.ones(1, 1, 1))
        self.gate_conv = nn.Sequential(
            nn.Conv2d(skip_dim * 3, skip_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.out_vi = nn.Conv2d(skip_dim, skip_dim, kernel_size=1, bias=True)
        self.out_ir = nn.Conv2d(skip_dim, skip_dim, kernel_size=1, bias=True)

        nn.init.constant_(self.gate_conv[0].bias, -3.0)
        nn.init.xavier_uniform_(self.gate_conv[0].weight)
        nn.init.zeros_(self.out_vi.weight)
        nn.init.zeros_(self.out_vi.bias)
        nn.init.zeros_(self.out_ir.weight)
        nn.init.zeros_(self.out_ir.bias)

    def forward(
        self,
        sample: torch.Tensor,
        vi: torch.Tensor,
        ir: torch.Tensor,
        prompt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, _, height, width = vi.shape
        sample_local = self.sample_in(sample)

        prompt_q = self.prompt_q(prompt).unsqueeze(-1).unsqueeze(-1)
        prompt_vi = self.prompt_vi(prompt).unsqueeze(-1).unsqueeze(-1)
        prompt_ir = self.prompt_ir(prompt).unsqueeze(-1).unsqueeze(-1)

        q = self.q_conv(sample_local + prompt_q).view(bsz, -1, height * width)
        vi_ctx = vi + prompt_vi
        ir_ctx = ir + prompt_ir
        k_vi = self.k_conv_vi(vi_ctx).view(bsz, -1, height * width)
        v_vi = self.v_conv_vi(vi_ctx).view(bsz, -1, height * width)
        k_ir = self.k_conv_ir(ir_ctx).view(bsz, -1, height * width)
        v_ir = self.v_conv_ir(ir_ctx).view(bsz, -1, height * width)

        k_joint = torch.cat([k_vi, k_ir], dim=1)
        v_joint = torch.cat([v_vi, v_ir], dim=1)

        q = F.normalize(q, dim=-1)
        k_joint = F.normalize(k_joint, dim=-1)
        attn = (q @ k_joint.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        delta = (attn @ v_joint).view(bsz, -1, height, width)
        prompt_map = prompt.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, height, width)
        delta = (
            self.gate_conv(torch.cat([sample_local, delta, prompt_map], dim=1)) * delta
        )
        return self.out_vi(delta), self.out_ir(delta)


class NAFBlockSR(nn.Module):
    """Prompt-aware restoration block with internal soft routing."""

    def __init__(
        self,
        c: int,
        sample_dim: int = 512,
        drop_out_rate: float = 0.0,
        prompt_pool_size: int = 24,
        prompt_topk: int = 4,
        prompt_key_dim: int | None = None,
        prompt_router_size: int | None = None,
        route_names: list[str] | None = None,
        task_names: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.blk = NAFBlock(c, drop_out_rate=drop_out_rate)
        self.prompt_pool = StagePromptPool(
            sample_dim=sample_dim,
            skip_dim=c,
            pool_size=prompt_pool_size,
            topk=prompt_topk,
            key_dim=prompt_key_dim,
            route_names=route_names,
            router_size=prompt_router_size,
            task_names=task_names,
        )
        self.prompt_film = nn.Sequential(
            nn.Linear(c, c * 2),
            nn.GELU(),
            nn.Linear(c * 2, c * 4),
        )
        self.prompt_attn = PromptAwareCrossModalAdapter(
            sample_dim=sample_dim,
            skip_dim=c,
        )
        self.fusion = SCAM(c)

        nn.init.zeros_(self.prompt_film[-1].weight)
        nn.init.zeros_(self.prompt_film[-1].bias)

    def forward(self, inp):
        (x1, x2), sample = inp
        raw_1, raw_2 = x1, x2
        x1 = self.blk(x1)
        x2 = self.blk(x2)

        prompt = self.prompt_pool(sample, raw_1, raw_2)
        gamma1, beta1, gamma2, beta2 = self.prompt_film(prompt).chunk(4, dim=-1)
        gamma1 = 0.1 * torch.tanh(gamma1).unsqueeze(-1).unsqueeze(-1)
        beta1 = 0.1 * torch.tanh(beta1).unsqueeze(-1).unsqueeze(-1)
        gamma2 = 0.1 * torch.tanh(gamma2).unsqueeze(-1).unsqueeze(-1)
        beta2 = 0.1 * torch.tanh(beta2).unsqueeze(-1).unsqueeze(-1)
        x1 = x1 * (1 + gamma1) + beta1
        x2 = x2 * (1 + gamma2) + beta2

        delta_1, delta_2 = self.prompt_attn(sample, x1, x2, prompt)
        x1 = x1 + delta_1
        x2 = x2 + delta_2
        feat1, feat2 = self.fusion(x1, x2)
        return feat1, feat2
