from __future__ import annotations

import torch
from diffusers import AutoencoderKL
from torch import nn

from .family_prompt import FamilyPromptController
from .restore import NAFBlockSR
from .taskeditor import TaskFeatureAdapter


def my_vae_encoder_fwd(self, sample):
    sample = self.conv_in(sample)
    self.res_samples = []
    for down_block in self.down_blocks[:-1]:
        sample = down_block(sample)
        self.res_samples.append(sample)
    sample = self.down_blocks[-1](sample.detach())
    sample = self.mid_block(sample)
    sample = self.conv_norm_out(sample)
    sample = self.conv_act(sample)
    sample = self.conv_out(sample)
    return sample


def my_vae_decoder_fwd(self, sample, latent_embeds=None):
    sample = self.conv_in(sample)
    upscale_dtype = next(iter(self.up_blocks.parameters())).dtype
    sample = self.mid_block(sample, latent_embeds)
    sample = sample.to(upscale_dtype)

    prompt_module = getattr(self, "family_prompt_module", None)
    prompt_state = getattr(self, "prompt_state", None)
    task_condition = getattr(self, "task_condition", None)
    condition_time = [task_condition] if task_condition is not None else []

    for idx, up_block in enumerate(self.up_blocks[:-1]):
        res_sample_1 = self.res_samples_1[-idx - 1]
        res_sample_2 = self.res_samples_2[-idx - 1]
        if self.enable_re:
            restore_block = self.restore[-idx - 1]
            res_sample_1, res_sample_2 = restore_block(
                ([res_sample_1, res_sample_2], sample)
            )
        res_sample = self.fuse[idx](torch.cat([res_sample_1, res_sample_2], dim=1))
        if prompt_module is not None and prompt_state is not None:
            guidance = sample
            if guidance.shape[-2:] != res_sample.shape[-2:]:
                guidance = torch.nn.functional.interpolate(
                    guidance,
                    size=res_sample.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            res_sample, prompt_state = prompt_module.modulate(
                f"decoder_{idx}",
                res_sample + guidance,
                prompt_state,
            )

        if condition_time and len(getattr(self, "task_editors", [])) > idx:
            sample, next_condition = self.task_editors[idx](
                sample,
                res_sample,
                condition_time[-1],
            )
            if next_condition is not None:
                condition_time.append(next_condition)
        else:
            sample = sample + res_sample
        sample = up_block(sample, latent_embeds)

    sample = self.up_blocks[-1](sample, latent_embeds)
    if latent_embeds is None:
        sample = self.conv_norm_out(sample)
    else:
        sample = self.conv_norm_out(sample, latent_embeds)
    sample = self.conv_act(sample)
    sample = self.conv_out(sample)

    if prompt_module is not None and prompt_state is not None:
        sample, prompt_state = prompt_module.modulate("output", sample, prompt_state)

    self.prompt_state = prompt_state
    return sample


class SkipConnectedAutoEncoder(nn.Module):
    def __init__(self, vae: AutoencoderKL, routes, application):
        super().__init__()
        self.vae = vae
        self.vae.encoder.forward = my_vae_encoder_fwd.__get__(
            self.vae.encoder,
            self.vae.encoder.__class__,
        )
        self.vae.decoder.forward = my_vae_decoder_fwd.__get__(
            self.vae.decoder,
            self.vae.decoder.__class__,
        )

        self.vae.fuse = nn.ModuleList([nn.Conv2d(8, 4, 3, 1, 1)])
        self.vae.decoder.fuse = nn.ModuleList(
            [
                nn.Conv2d(1024, 512, 3, 1, 1),
                nn.Conv2d(512, 512, 3, 1, 1),
                nn.Conv2d(256, 512, 3, 1, 1),
            ]
        )

        self.family_prompt = FamilyPromptController()
        self.default_downstream_task = application
        self.vae.decoder.family_prompt_module = self.family_prompt
        self.vae.decoder.restore = nn.ModuleList(
            nn.Sequential(NAFBlockSR(c, route_names=routes)) for c in (128, 256, 512)
        )
        if application:
            self.vae.decoder.task_prompts = nn.ParameterDict(
                {application: nn.Parameter(torch.zeros(1, 512))}
            )
            self.vae.decoder.task_editors = nn.ModuleList(
                [
                    TaskFeatureAdapter(
                        512,
                        512,
                        prompt_len=1,
                        condition_dim=512,
                        next_condition_dim=256,
                    ),
                    TaskFeatureAdapter(
                        512,
                        512,
                        prompt_len=1,
                        condition_dim=256,
                        next_condition_dim=128,
                    ),
                    TaskFeatureAdapter(
                        512,
                        512,
                        prompt_len=1,
                        condition_dim=128,
                        last_layer=True,
                    ),
                ]
            )
        else:
            self.vae.decoder.task_prompts = nn.ParameterDict({})
            self.vae.decoder.task_editors = nn.ModuleList([])

    def encode(self, images, family):
        first, second = (image * 2 - 1 for image in images)
        left = self.vae.encode(first).latent_dist.sample()
        left_skips = self.vae.encoder.res_samples
        right = self.vae.encode(second).latent_dist.sample()
        right_skips = self.vae.encoder.res_samples
        latent = self.vae.fuse[0](torch.cat([left, right], dim=1))
        prompt = self.family_prompt.init_prompt(family, latent.size(0), latent.device)
        latent, prompt = self.family_prompt.modulate("latent", latent, prompt)
        return latent * self.vae.config.scaling_factor, left_skips, right_skips, prompt

    def decode(self, latent, left, right, prompt, enable_re):
        decoder = self.vae.decoder
        decoder.res_samples_1, decoder.res_samples_2 = left, right
        decoder.enable_re = enable_re
        decoder.prompt_state = prompt
        decoder.task_condition = None
        if self.default_downstream_task:
            task_prompt = decoder.task_prompts[self.default_downstream_task]
            decoder.task_condition = task_prompt.expand(len(latent), -1, -1)
        output = self.vae.decode(latent / self.vae.config.scaling_factor).sample
        decoder.res_samples_1 = decoder.res_samples_2 = self.vae.encoder.res_samples = (
            None
        )
        return (output + 1) / 2
