"""Distortion-oriented estimate with the released SwinIR classical-SR x4 model (DF2K)."""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twingsd.operators import Degradation
from experiments.common import read_hr

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a in ('--list', '--swinir', '--ckpt', '--out'): p.add_argument(a, required=True)
    p.add_argument('--start', type=int, default=0); p.add_argument('--stop', type=int)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    import timm.layers; sys.modules.setdefault('timm.models.layers', timm.layers)
    sys.path.insert(0, a.swinir)
    from models.network_swinir import SwinIR
    net = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1., depths=[6]*6, embed_dim=180,
                 num_heads=[6]*6, mlp_ratio=2, upsampler='pixelshuffle', resi_connection='1conv')
    st = torch.load(a.ckpt, map_location='cpu', weights_only=True); net.load_state_dict(st.get('params', st), strict=True)
    net.to(a.device).eval(); H = Degradation(4); os.makedirs(a.out, exist_ok=True)
    for f in [l.strip() for l in open(a.list) if l.strip()][a.start:a.stop]:
        dst = Path(a.out)/(Path(f).stem + '.npy')
        if dst.exists(): continue
        y = H.degrade(read_hr(f, 4), quantize=True)
        with torch.no_grad():
            x = net(torch.as_tensor(y/255, dtype=torch.float32, device=a.device)[None])[0].cpu().numpy()
        np.save(dst, (x.clip(0, 1)*255).astype(np.float16))

if __name__ == '__main__':
    main()
