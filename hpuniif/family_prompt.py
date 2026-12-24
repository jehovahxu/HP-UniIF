from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

DEFAULT_FAMILY_NAMES = ("vi_ir", "multi_exposure", "multi_focus")


class FeatureGuidedPromptStage(nn.Module):
    def __init__(
        self,
        channels: int,
        prompt_dim: int,
        hidden_dim: int,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.residual_scale = float(residual_scale)
        self.feature_proj = nn.Sequential(
            nn.Linear(channels, prompt_dim),
            nn.LayerNorm(prompt_dim),
            nn.SiLU(),
        )
        self.prompt_refine = nn.Sequential(
            nn.Linear(prompt_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, prompt_dim),
        )
        self.modulation = nn.Sequential(
            nn.LayerNorm(prompt_dim),
            nn.Linear(prompt_dim, channels * 3),
        )

    def forward(
        self,
        feature: Tensor,
        prompt: Tensor,
        stage_token: Tensor,
    ) -> tuple[Tensor, Tensor]:
        pooled = F.adaptive_avg_pool2d(feature, output_size=1).flatten(1)
        pooled = self.feature_proj(pooled)
        prompt_input = torch.cat([prompt + stage_token, pooled], dim=1)
        prompt = prompt + self.prompt_refine(prompt_input)

        gamma, beta, gate = self.modulation(prompt).chunk(3, dim=1)
        gamma = self.residual_scale * torch.tanh(gamma).view(-1, self.channels, 1, 1)
        beta = self.residual_scale * torch.tanh(beta).view(-1, self.channels, 1, 1)
        gate = torch.sigmoid(gate).view(-1, self.channels, 1, 1)
        feature = feature + gate * (gamma * feature + beta)
        return feature, prompt


class FamilyPromptController(nn.Module):
    def __init__(
        self,
        family_names: Sequence[str] = DEFAULT_FAMILY_NAMES,
        prompt_dim: int = 128,
        hidden_dim: int = 256,
        latent_channels: int = 4,
        decoder_channels: Sequence[int] = (512, 512, 512),
        output_channels: int = 3,
        latent_scale: float = 0.1,
        decoder_scale: float = 0.1,
        output_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.family_names = tuple(family_names)
        self.family_to_idx = {
            family_name: idx for idx, family_name in enumerate(self.family_names)
        }
        self.prompt_dim = int(prompt_dim)
        self.family_bank = nn.Embedding(len(self.family_names), self.prompt_dim)
        nn.init.normal_(self.family_bank.weight, mean=0.0, std=0.02)

        stage_specs = {
            "latent": (int(latent_channels), float(latent_scale)),
            "decoder_0": (int(decoder_channels[0]), float(decoder_scale)),
            "decoder_1": (int(decoder_channels[1]), float(decoder_scale)),
            "decoder_2": (int(decoder_channels[2]), float(decoder_scale)),
            "output": (int(output_channels), float(output_scale)),
        }
        self.stage_tokens = nn.ParameterDict(
            {
                stage_name: nn.Parameter(torch.zeros(1, self.prompt_dim))
                for stage_name in stage_specs
            }
        )
        self.stages = nn.ModuleDict(
            {
                stage_name: FeatureGuidedPromptStage(
                    channels=channels,
                    prompt_dim=self.prompt_dim,
                    hidden_dim=hidden_dim,
                    residual_scale=scale,
                )
                for stage_name, (channels, scale) in stage_specs.items()
            }
        )

    def init_prompt(self, family, batch_size: int, device: torch.device) -> Tensor:
        indices = torch.full(
            (batch_size,), self.family_to_idx[family], device=device, dtype=torch.long
        )
        return self.family_bank(indices)

    def modulate(
        self,
        stage_name: str,
        feature: Tensor,
        prompt: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if stage_name not in self.stages:
            raise KeyError(f"Unknown prompt stage: {stage_name}")
        stage_token = self.stage_tokens[stage_name].expand(prompt.size(0), -1)
        return self.stages[stage_name](feature, prompt, stage_token)
