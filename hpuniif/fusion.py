"""Training and Stage 3 inference for HP-UniIF."""

import os

import torch
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from torch import nn

from .autoencoder import SkipConnectedAutoEncoder
from .base_model import ControlledUNet
from .controller import Controller, stablesr_config


class HPUniIF(nn.Module):
    def __init__(self, routes, application):
        super().__init__()
        source = os.getenv("SD_TURBO_DIR", "stabilityai/sd-turbo")
        vae = AutoencoderKL.from_pretrained(source, subfolder="vae")
        self.ae = SkipConnectedAutoEncoder(vae, routes, application)
        self.restore = bool(routes)
        if self.restore:
            unet = UNet2DConditionModel.from_pretrained(source, subfolder="unet")
            self.controller = Controller(**stablesr_config)
            self.base_model = ControlledUNet(unet)
            self.ddpm = DDPMScheduler.from_pretrained(source, subfolder="scheduler")
            self.scheduler = DDIMScheduler.from_pretrained(
                source, subfolder="scheduler"
            )
            self.scheduler.set_timesteps(1)

    def training_forward(self, images, clean, family):
        # The clean latent is only a target. Decoder losses update restoration
        # or application layers without a second gradient path to the controller.
        with torch.no_grad():
            target = self.ae.encode(clean, family)[0]
        z, left, right, prompt = self.ae.encode(images, family)
        if self.restore:
            steps = torch.tensor([249, 499, 749, 999, 999, 999], device=z.device)
            t = steps[torch.randint(len(steps), (len(z),), device=z.device)]
            noisy = self.ddpm.add_noise(target, torch.randn_like(target), t)
            eps = self.base_model(noisy, self.controller(z, t), t)
            alpha = self.ddpm.alphas_cumprod.to(z.device)[t, None, None, None]
            z = (noisy - (1 - alpha).sqrt() * eps) / alpha.sqrt()
        out = self.ae.decode(
            z.detach() if self.restore else z, left, right, prompt, self.restore
        )
        return out, z, target

    def forward(self, images):
        z, left, right, prompt = self.ae.encode(images, family="vi_ir")
        t = self.scheduler.timesteps[:1].to(z.device)
        noisy = self.ddpm.add_noise(z, torch.randn_like(z), t)
        noise = self.base_model(noisy, self.controller(z, t), t)
        z = self.scheduler.step(noise, t[0], noisy).prev_sample
        return self.ae.decode(z, left, right, prompt, enable_re=True)
