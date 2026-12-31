"""Draw K independent ResShift samples (x4) for a list of images. CPU or GPU.

Requires a clone of https://github.com/zsyOAOA/ResShift and its released weights.
Writes one float16 array (K, 3, H, W) in [0, 255] per image.
"""
import argparse, os, sys, time, zlib
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twingsd.operators import Degradation
from experiments.common import read_hr

def build(root, model_ckpt, vq_ckpt, device):
    root = str(Path(root).resolve())
    import timm.layers                                    # timm >= 1.0 moved models.layers
    sys.modules.setdefault('timm.models.layers', timm.layers)
    here = [p for p in sys.path]
    sys.path.insert(0, root)
    from omegaconf import OmegaConf
    from models.unet import UNetModelSwin
    from models.script_util import create_gaussian_diffusion
    from ldm.models.autoencoder import VQModelTorch
    sys.path[:] = here
    cfg = OmegaConf.load(f'{root}/configs/bicx4_swinunet_lpips.yaml')
    net = UNetModelSwin(**OmegaConf.to_container(cfg.model.params))
    vq = VQModelTorch(**OmegaConf.to_container(cfg.autoencoder.params))
    diff = create_gaussian_diffusion(**OmegaConf.to_container(cfg.diffusion.params))
    for m, ck in ((net, model_ckpt), (vq, vq_ckpt)):
        st = torch.load(ck, map_location='cpu', weights_only=True)
        st = st.get('state_dict', st)
        st = {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in st.items()}
        miss = m.load_state_dict(st, strict=False)
        bad = [k for k in miss.missing_keys if 'relative_position' not in k and 'attn_mask' not in k]
        if bad or miss.unexpected_keys:
            raise RuntimeError(f'{ck}: missing {bad[:4]} unexpected {miss.unexpected_keys[:4]}')
        m.to(device).eval()
    return net, vq, diff

@torch.no_grad()
def sample(net, vq, diff, y, k, seed, device, amp=True):
    """k independent samples for y (3, h, w) in [0, 255], h and w multiples of 64; returns (k, 3, 4h, 4w)."""
    q = torch.as_tensor(y/127.5 - 1, dtype=torch.float32, device=device)[None].repeat(k, 1, 1, 1)
    torch.manual_seed(int(seed) % 2**63)
    dt = torch.bfloat16 if device == 'cpu' else torch.float16
    with torch.autocast(device.split(':')[0], dtype=dt, enabled=amp):
        x = diff.p_sample_loop(y=q, model=net, first_stage_model=vq, noise=None, clip_denoised=False,
                               model_kwargs={'lq': q}, progress=False)
    return (x.float().clamp(-1, 1).cpu().numpy() + 1)*127.5

def seed_of(base, *names):
    return base + 1000*zlib.crc32('|'.join(names).encode())

def save(dst, x):
    if not np.isfinite(x).all():
        raise FloatingPointError(f'{dst}: non-finite values; run again with --no-amp')
    np.save(str(dst) + '.tmp.npy', x.astype(np.float16)); os.replace(str(dst) + '.tmp.npy', dst)

def full(files, a, H, models):
    for i, f in enumerate(files):
        dst = Path(a.out)/(Path(f).stem + '.npy')
        if dst.exists():
            continue
        t = time.time()
        y = H.degrade(read_hr(f, 4), quantize=True)
        save(dst, sample(*models, y, a.k, seed_of(a.seed, Path(f).stem), a.device, not a.no_amp))
        print(f'{i} {Path(f).stem} {time.time() - t:.1f}s', flush=True)

def reduced(files, a, H, models):
    """Wald reduced-resolution protocol: the LR image plays the truth and H(LR) the measurement. No HR image is
    used beyond simulating the LR input. Four 16x16 inputs, mirrored by 8 pixels, share one 64x64 canvas."""
    for i in range(0, len(files), 4):
        part = files[i:i + 4]
        dst = [Path(a.out)/(Path(f).stem + '.npy') for f in part]
        if all(d.exists() for d in dst):
            continue
        t = time.time(); canvas = np.zeros((3, 64, 64)); m = 16
        for j in range(4):
            y2 = H.degrade(H.degrade(read_hr(part[j % len(part)], 4), quantize=True), quantize=True)
            r, c = 32*(j//2), 32*(j % 2)
            canvas[:, r:r + 32, c:c + 32] = np.pad(y2, ((0, 0), (8, 8), (8, 8)), mode='symmetric')
        x = sample(*models, canvas, a.k, seed_of(a.seed, 'reduced', *[Path(f).stem for f in part]), a.device, not a.no_amp)
        for j, d in enumerate(dst):
            r, c = 128*(j//2) + 32, 128*(j % 2) + 32
            save(d, x[:, :, r:r + 4*m, c:c + 4*m])
        print(f'reduced {i} {time.time() - t:.1f}s', flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list', required=True, help='text file, one HR image path per line')
    p.add_argument('--resshift', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--vq', required=True)
    p.add_argument('--out', required=True); p.add_argument('--k', type=int, default=4); p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--start', type=int, default=0); p.add_argument('--stop', type=int)
    p.add_argument('--reduced', action='store_true'); p.add_argument('--no-amp', action='store_true')
    a = p.parse_args()
    models = build(a.resshift, a.ckpt, a.vq, a.device)
    os.makedirs(a.out, exist_ok=True)
    files = [l.strip() for l in open(a.list) if l.strip()][a.start:a.stop]
    (reduced if a.reduced else full)(files, a, Degradation(4), models)

if __name__ == '__main__':
    main()
