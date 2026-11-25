"""Independent VPH/Wan adaptation. No model parameter optimization."""
import torch


def rgb_to_lab(rgb):
    v = rgb.movedim(-3, -1)
    linear = torch.where(v > .04045, ((v + .055) / 1.055).clamp_min(0).pow(2.4), v / 12.92)
    matrix = v.new_tensor([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
    xyz = linear @ matrix.T / v.new_tensor([.95047, 1., 1.08883])
    f = torch.where(xyz > (6 / 29) ** 3, xyz.clamp_min(1e-12).pow(1 / 3), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return torch.stack((116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])), -1).movedim(-1, -3)


def lab_to_rgb(lab):
    v = lab.movedim(-3, -1)
    fy = (v[..., 0] + 16) / 116
    f = torch.stack((fy + v[..., 1]/500, fy, fy-v[..., 2]/200), -1)
    xyz = torch.where(f > 6/29, f.pow(3), 3*(6/29)**2*(f-4/29)) * v.new_tensor([.95047, 1., 1.08883])
    matrix = v.new_tensor([[3.2404542, -1.5371385, -.4985314], [-.9692660, 1.8760108, .0415560], [.0556434, -.2040259, 1.0572252]])
    linear = xyz @ matrix.T
    rgb = torch.where(linear > .0031308, 1.055*linear.clamp_min(1e-12).pow(1/2.4)-.055, 12.92*linear)
    return rgb.movedim(-1, -3)


def budget_like(x):
    return x.new_tensor([5., 20., 20.]).view(3, 1, 1)


@torch.no_grad()
def project_lab(candidate, clean):
    """Box projection followed by per-pixel radial gamut backtracking.

    This is our explicit optimizer adaptation: the author's external LAB PGD
    implementation is not shipped with the public repository.
    """
    delta = (candidate-clean).clamp(-budget_like(clean), budget_like(clean))
    # Numerical LAB roundtrip can place clean boundary pixels ~1e-6 outside RGB.
    for _ in range(24):
        rgb = lab_to_rgb(clean + delta)
        bad = ((rgb < -2e-6) | (rgb > 1+2e-6)).any(dim=-3, keepdim=True)
        if not bad.any():
            break
        delta = torch.where(bad, delta*.5, delta)
    out = clean + delta
    actual = rgb_to_lab(lab_to_rgb(out).clamp(0, 1))
    if ((actual-clean).abs() > budget_like(clean)+.002).any():
        raise RuntimeError('LAB budget violated after RGB validity projection')
    return out


@torch.no_grad()
def momentum_update(lab, grad, clean, momentum, alpha=.025, decay=.9):
    if not torch.isfinite(grad).all() or grad.abs().max() == 0:
        raise RuntimeError('Nonfinite or zero input gradient')
    momentum = decay*momentum + grad / grad.abs().mean().clamp_min(1e-20)
    lab = project_lab(lab-alpha*budget_like(lab)*momentum.sign(), clean)
    return lab, momentum


def conditional_flow(latent, noise, time):
    """Wan TI2V conditioning: first latent frame is clean, its tokens have t=0."""
    if latent.shape != noise.shape or latent.ndim != 4:
        raise ValueError('Expected matching C,F,H,W tensors')
    _, frames, h, w = latent.shape
    if h % 2 or w % 2:
        raise ValueError('Wan patch grid must be even')
    noisy = (1-time)*latent + time*noise
    noisy = torch.cat((latent[:, :1], noisy[:, 1:]), 1)
    times = torch.ones(frames*h*w//4, device=latent.device, dtype=torch.float32)*time*1000
    times[:h*w//4] = 0
    return noisy, times.unsqueeze(0)


def noise_and_time(latent, seed, update):
    rng = torch.Generator(device=latent.device).manual_seed(seed+update)
    time = torch.rand((), generator=rng, device=latent.device)
    noise = torch.randn(latent.shape, generator=rng, device=latent.device, dtype=latent.dtype)
    return noise, time
