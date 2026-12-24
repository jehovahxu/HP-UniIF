"""Single-source corruptions adapted from https://github.com/bethgelab/imagecorruptions."""

import math

import cv2
import numpy as np
from scipy.ndimage import zoom as scizoom
from skimage.filters import gaussian


def plasma_fractal(mapsize=256, wibbledecay=3):
    """
    Generate a heightmap using diamond-square algorithm.
    Return square 2d array, side length 'mapsize', of floats in range 0-255.
    'mapsize' must be a power of two.
    """
    assert mapsize & mapsize - 1 == 0
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100

    def wibbledmean(array):
        return array / 4 + wibble * np.random.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        """For each square of points stepsize apart,
        calculate middle value as mean of points + wibble"""
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[
            stepsize // 2 : mapsize : stepsize, stepsize // 2 : mapsize : stepsize
        ] = wibbledmean(squareaccum)

    def filldiamonds():
        """For each diamond of points stepsize apart,
        calculate middle value as mean of points + wibble"""
        mapsize = maparray.shape[0]
        drgrid = maparray[
            stepsize // 2 : mapsize : stepsize, stepsize // 2 : mapsize : stepsize
        ]
        ulgrid = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        ldrsum = drgrid + np.roll(drgrid, 1, axis=0)
        lulsum = ulgrid + np.roll(ulgrid, -1, axis=1)
        ltsum = ldrsum + lulsum
        maparray[0:mapsize:stepsize, stepsize // 2 : mapsize : stepsize] = wibbledmean(
            ltsum
        )
        tdrsum = drgrid + np.roll(drgrid, 1, axis=1)
        tulsum = ulgrid + np.roll(ulgrid, -1, axis=0)
        ttsum = tdrsum + tulsum
        maparray[stepsize // 2 : mapsize : stepsize, 0:mapsize:stepsize] = wibbledmean(
            ttsum
        )

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


def clipped_zoom(img, zoom_factor):
    ch0 = int(np.ceil(img.shape[0] / float(zoom_factor)))
    top0 = (img.shape[0] - ch0) // 2
    ch1 = int(np.ceil(img.shape[1] / float(zoom_factor)))
    top1 = (img.shape[1] - ch1) // 2
    img = scizoom(
        img[top0 : top0 + ch0, top1 : top1 + ch1],
        (zoom_factor, zoom_factor, 1),
        order=1,
    )
    return img


def getOptimalKernelWidth1D(radius, sigma):
    return radius * 2 + 1


def gauss_function(x, mean, sigma):
    return np.exp(-((x - mean) ** 2) / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)


def getMotionBlurKernel(width, sigma):
    k = gauss_function(np.arange(width), 0, sigma)
    Z = np.sum(k)
    return k / Z


def shift(image, dx, dy):
    if dx < 0:
        shifted = np.roll(image, shift=image.shape[1] + dx, axis=1)
        shifted[:, dx:] = shifted[:, dx - 1 : dx]
    elif dx > 0:
        shifted = np.roll(image, shift=dx, axis=1)
        shifted[:, :dx] = shifted[:, dx : dx + 1]
    else:
        shifted = image
    if dy < 0:
        shifted = np.roll(shifted, shift=image.shape[0] + dy, axis=0)
        shifted[dy:, :] = shifted[dy - 1 : dy, :]
    elif dy > 0:
        shifted = np.roll(shifted, shift=dy, axis=0)
        shifted[:dy, :] = shifted[dy : dy + 1, :]
    return shifted


def _motion_blur(x, radius, sigma, angle):
    width = getOptimalKernelWidth1D(radius, sigma)
    kernel = getMotionBlurKernel(width, sigma)
    point = (width * np.sin(np.deg2rad(angle)), width * np.cos(np.deg2rad(angle)))
    hypot = math.hypot(point[0], point[1])
    blurred = np.zeros_like(x, dtype=np.float32)
    for i in range(width):
        dy = -math.ceil(i * point[0] / hypot - 0.5)
        dx = -math.ceil(i * point[1] / hypot - 0.5)
        if np.abs(dy) >= x.shape[0] or np.abs(dx) >= x.shape[1]:
            break
        shifted = shift(x, dx, dy)
        blurred = blurred + kernel[i] * shifted
    return blurred


def _to_float01(x):
    x = np.array(x, dtype=np.float32)
    return x / 255.0


def gaussian_noise(x, severity=1):
    c = [0.08, 0.12, 0.18, 0.26, 0.38][severity - 1]
    x = _to_float01(x)
    return np.clip(x + np.random.normal(size=x.shape, scale=c), 0, 1) * 255


def low_exposure(x, severity=1):
    gain = [0.84, 0.72, 0.58, 0.46, 0.34][severity - 1]
    gamma = [1.05, 1.15, 1.25, 1.4, 1.55][severity - 1]
    x = _to_float01(x)
    return np.clip(np.clip(x * gain, 0, 1) ** gamma, 0, 1) * 255


def high_exposure(x, severity=1):
    gain = [1.08, 1.18, 1.32, 1.48, 1.66][severity - 1]
    bias = [0.0, 0.01, 0.02, 0.035, 0.05][severity - 1]
    x = _to_float01(x)
    return np.clip(x * gain + bias, 0, 1) * 255


def gaussian_blur(x, severity=1):
    c = [1, 2, 3, 4, 6][severity - 1]
    x = gaussian(_to_float01(x), sigma=c)
    return np.clip(x, 0, 1) * 255


def motion_blur(x, severity=1):
    shape = np.array(x).shape
    c = [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)][severity - 1]
    x = np.array(x)
    angle = np.random.uniform(-45, 45)
    x = _motion_blur(x, radius=c[0], sigma=c[1], angle=angle)
    if len(x.shape) < 3 or x.shape[2] < 3:
        gray = np.clip(np.array(x).transpose((0, 1)), 0, 255)
        if len(shape) >= 3 or shape[2] >= 3:
            return np.stack([gray, gray, gray], axis=2)
        else:
            return gray
    else:
        return np.clip(x, 0, 255)


def next_power_of_2(x):
    return 1 if x == 0 else 2 ** (x - 1).bit_length()


def fog(x, severity=1):
    c = [(1.5, 2), (2.0, 2), (2.5, 1.7), (2.5, 1.5), (3.0, 1.4)][severity - 1]
    shape = np.array(x).shape
    max_side = np.max(shape)
    map_size = next_power_of_2(int(max_side))
    x = np.array(x) / 255.0
    max_val = x.max()
    x_shape = np.array(x).shape
    if len(x_shape) < 3 or x_shape[2] < 3:
        x += (
            c[0]
            * plasma_fractal(mapsize=map_size, wibbledecay=c[1])[: shape[0], : shape[1]]
        )
    else:
        x += (
            c[0]
            * plasma_fractal(mapsize=map_size, wibbledecay=c[1])[
                : shape[0], : shape[1]
            ][..., np.newaxis]
        )
    return np.clip(x * max_val / (max_val + c[0]), 0, 1) * 255


def haze(x, severity=1):
    return fog(x, severity=severity)


def snow(x, severity=1):
    c = [
        (0.1, 0.3, 3, 0.5, 10, 4, 0.8),
        (0.2, 0.3, 2, 0.5, 12, 4, 0.7),
        (0.55, 0.3, 4, 0.9, 12, 8, 0.7),
        (0.55, 0.3, 4.5, 0.85, 12, 8, 0.65),
        (0.55, 0.3, 2.5, 0.85, 12, 12, 0.55),
    ][severity - 1]
    x = np.array(x, dtype=np.float32) / 255.0
    snow_layer = np.random.normal(size=x.shape[:2], loc=c[0], scale=c[1])
    snow_layer = clipped_zoom(snow_layer[..., np.newaxis], c[2])
    snow_layer[snow_layer < c[3]] = 0
    snow_layer = np.clip(snow_layer.squeeze(), 0, 1)
    snow_layer = _motion_blur(
        snow_layer, radius=c[4], sigma=c[5], angle=np.random.uniform(-135, -45)
    )
    snow_layer = np.round(snow_layer * 255).astype(np.uint8) / 255.0
    snow_layer = snow_layer[..., np.newaxis]
    snow_layer = snow_layer[: x.shape[0], : x.shape[1], :]
    bright = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)[..., None] * 1.5 + 0.5
    x = c[6] * x + (1 - c[6]) * np.maximum(x, bright)
    x[: snow_layer.shape[0], : snow_layer.shape[1]] += snow_layer + np.rot90(
        snow_layer, 2
    )
    return np.clip(x, 0, 1) * 255


def contrast(x, severity=1):
    c = [0.4, 0.3, 0.2, 0.1, 0.05][severity - 1]
    x = np.array(x) / 255.0
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.clip((x - means) * c + means, 0, 1) * 255


def low_contrast(x, severity=1):
    return contrast(x, severity=severity)


def downsample(x, severity=1):
    scale_ranges = [(0.75, 0.9), (0.6, 0.8), (0.45, 0.7), (0.3, 0.55), (0.2, 0.4)][
        severity - 1
    ]
    image = np.asarray(x, dtype=np.uint8)
    height, width = image.shape[:2]
    scale = np.random.uniform(*scale_ranges)
    target_height = max(1, round(height * scale))
    target_width = max(1, round(width * scale))
    down = cv2.resize(
        image, (target_width, target_height), interpolation=cv2.INTER_AREA
    )
    up = cv2.resize(down, (width, height), interpolation=cv2.INTER_LINEAR)
    return up


def rain(x, severity=1):
    return rain_streak(np.asarray(x, dtype=np.uint8), severity=severity)


def nonuniformity(x, severity=1):
    image = _to_float01(x)
    height, width = image.shape[:2]
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32).reshape(height, 1)
    x_axis = np.linspace(-1.0, 1.0, width, dtype=np.float32).reshape(1, width)
    strength = [0.06, 0.1, 0.14, 0.18, 0.24][severity - 1]
    sigma = [0.9, 0.75, 0.62, 0.5, 0.4][severity - 1]
    center_y = np.random.uniform(-0.35, 0.35)
    center_x = np.random.uniform(-0.35, 0.35)
    field = np.exp(
        -((x_axis - center_x) ** 2 + (y - center_y) ** 2) / (2.0 * sigma * sigma)
    ).astype(np.float32)
    field = 1.0 - strength * field
    stripe_amp = [0.0, 0.01, 0.015, 0.02, 0.03][severity - 1]
    stripe_freq = 4 + severity
    stripe_phase = np.linspace(0.0, np.pi * stripe_freq, height, dtype=np.float32)
    stripes = 1.0 + stripe_amp * np.sin(stripe_phase).reshape(height, 1)
    fixed_noise = np.random.normal(
        loc=0.0,
        scale=[0.004, 0.007, 0.01, 0.013, 0.018][severity - 1],
        size=image.shape,
    ).astype(np.float32)
    degraded = image * field[..., None] * stripes[..., None] + fixed_noise
    return np.clip(degraded, 0, 1) * 255


def _get_noise(img, value):
    noise = np.random.uniform(0, 256, img.shape[:2]).astype(np.float32)
    threshold = value * 0.01
    noise[noise < 256.0 - threshold] = 0
    kernel = np.array([[0, 0.1, 0], [0.1, 8, 0.1], [0, 0.1, 0]], dtype=np.float32)
    return cv2.filter2D(noise, -1, kernel)


def _rain_blur(noise, length, angle, width):
    transform = cv2.getRotationMatrix2D(
        (length / 2.0, length / 2.0), angle - 45, 1 - length / 100.0
    )
    diagonal = np.diag(np.ones(length, dtype=np.float32))
    kernel = cv2.warpAffine(diagonal, transform, (length, length))
    kernel = cv2.GaussianBlur(kernel, (width, width), 0)
    blurred = cv2.filter2D(noise, -1, kernel)
    blurred = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
    return blurred.astype(np.uint8)


def _alpha_rain(rain, img, beta):
    rain = rain.astype(np.float32)[..., None]
    result = img.astype(np.float32).copy()
    blend = (255.0 - rain) / 255.0
    result[:, :, 0] = result[:, :, 0] * blend[:, :, 0] + beta * rain[:, :, 0]
    result[:, :, 1] = result[:, :, 1] * blend[:, :, 0] + beta * rain[:, :, 0]
    result[:, :, 2] = result[:, :, 2] * blend[:, :, 0] + beta * rain[:, :, 0]
    return np.clip(result, 0, 255).astype(np.uint8)


def rain_streak(x, severity=1):
    """Render synthetic rain streaks on an RGB uint8 image."""
    noise_value = [10, 14, 18, 24, 30][severity - 1]
    rain_length = [12, 18, 24, 32, 40][severity - 1]
    rain_width = [1, 3, 3, 5, 5][severity - 1]
    beta = [0.6, 0.7, 0.8, 0.9, 1.0][severity - 1]
    x = np.asarray(x, dtype=np.uint8)
    angle = np.random.uniform(-10.0, 40.0)
    noise = _get_noise(x, value=noise_value)
    rain = _rain_blur(noise, length=rain_length, angle=angle, width=rain_width)
    return _alpha_rain(rain, x, beta=beta)
