"""Fusion loss shared by the three training stages."""

import torch
from torch.nn import functional as F


def gray(x):
    return (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(
        1, keepdim=True
    )


def ssim_loss(x, y):
    # Separable implementation of the original 48 x 48 Gaussian window.
    axis = torch.arange(48, device=x.device, dtype=x.dtype) - 24
    kernel = (-axis.square() / (2 * 1.5**2)).softmax(0)

    def average(image):
        b, c, h, w = image.shape
        image = image.reshape(b * c, 1, h, w)
        image = F.conv2d(image, kernel.view(1, 1, 1, -1))
        return F.conv2d(image, kernel.view(1, 1, -1, 1))

    u, v = average(x), average(y)
    cov = average(x * y) - u * v
    var = average(x * x + y * y) - u * u - v * v
    return (
        1
        - (
            ((2 * u * v + 0.01**2) * (2 * cov + 0.03**2))
            / ((u * u + v * v + 0.01**2) * (var + 0.03**2))
        ).mean()
    )


def detail(a, b, out):
    k = a.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel = torch.stack([k, k.T])[:, None]

    def gradient(x):
        return F.conv2d(F.pad(gray(x), (1,) * 4, mode="replicate"), sobel).abs()

    return 2 * F.l1_loss(gradient(out), torch.maximum(gradient(a), gradient(b)))


def chroma(x):
    r, g, blue = x.unbind(1)
    return torch.stack(
        [
            -0.168736 * r - 0.331264 * g + 0.5 * blue,
            0.5 * r - 0.418688 * g - 0.081312 * blue,
        ],
        dim=1,
    )


def visible_infrared(a, b, out):
    target = torch.where(b.mean(1, True) > a.mean(1, True), b, a)
    consistency = (F.l1_loss(gray(a), gray(out)) + F.l1_loss(gray(b), gray(out))) / 2
    return (
        ssim_loss(a, out)
        + ssim_loss(gray(b), gray(out))
        + 4 * F.l1_loss(out, target)
        + consistency
        + 24 * F.l1_loss(chroma(a), chroma(out))
        + 10 * detail(a, b, out)
    )


def focus_loss(a, b, out):
    def blur(x):
        return F.avg_pool2d(F.pad(x, (2,) * 4, mode="replicate"), 5, 1)

    def laplace(x):
        k = x.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
        return F.conv2d(F.pad(gray(x), (1,) * 4, mode="replicate"), k[None, None])

    u, v = laplace(a), laplace(b)
    select = torch.sigmoid(20 * (blur(u.abs()) - blur(v.abs())))
    focus = F.l1_loss(laplace(out), select * u + (1 - select) * v)
    color = F.l1_loss(blur(chroma(out)), blur((chroma(a) + chroma(b)) / 2))
    return (
        8 * detail(a, b, out)
        + 4 * focus
        + 2 * color
        + 0.125 * (ssim_loss(a, out) + ssim_loss(b, out))
    )


def exposure_loss(a, b, out):
    # Single-scale MEF-SSIM with local and global luminance weighting.
    def weight(x):
        return torch.exp(-((x - 0.5) ** 2) / 0.08)

    u, v = gray(a), gray(b)
    target = (weight(u) * u + weight(v) * v) / (weight(u) + weight(v) + 1e-6)
    axis = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    g = (-axis.square() / (2 * (11 / 6) ** 2)).softmax(0)
    kernel = torch.outer(g, g).expand(1, 3, 11, 11) / 3

    def mean(x):
        return F.conv2d(x, kernel, padding=5)

    refs = torch.cat([a, b])
    mu, x = mean(refs), mean(out)
    var = mean(refs**2) - mu**2
    cov = mean(refs * out) - mu * x
    cs = (2 * cov + 0.03**2) / (mean(out**2) - x**2 + var + 0.03**2)
    score = cs.gather(0, var.argmax(0, keepdim=True)).mean()
    w = weight(mu) * weight(mu.mean((-2, -1), keepdim=True))
    y = (mu * w).sum(0) / w.sum(0)
    luminance = ((2 * x * y + 0.01**2) / (x * x + y * y + 0.01**2)).mean()
    return (
        3 * detail(a, b, out)
        + 3 * F.l1_loss(gray(out), target)
        + 2 * (1 - luminance * score)
    )


FUSION_LOSS = {
    "vi_ir": visible_infrared,
    "multi_focus": focus_loss,
    "multi_exposure": exposure_loss,
}
