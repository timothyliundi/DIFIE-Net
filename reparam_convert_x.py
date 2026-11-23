"""
Merge a trained DIFIEUnfoldX checkpoint that used rep: true into the deployable model (same yml with
rep: false), and check that both give the same output.

Usage (from the repo root, one line):
  python reparam_convert_x.py --yml options/train/<the DIFIEUnfoldX yml>.yml
      --ckpt experiments/<name>/models/net_g_latest.pth  --out experiments/<name>/models/net_g_latest_deploy.pth
Load the output with the same network_g settings and rep: false.
"""
import argparse

import torch
import yaml

import basicsr.archs  # noqa: F401  (registers the archs)
from basicsr.utils.registry import ARCH_REGISTRY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    with open(a.yml, 'r', encoding='utf-8') as f:
        kw = dict(yaml.safe_load(f)['network_g'])
    arch = kw.pop('type')
    assert arch == 'DIFIEUnfoldX' and kw.get('rep', False), 'needs a DIFIEUnfoldX yml with rep: true'
    net = ARCH_REGISTRY.get(arch)(**kw)
    sd = torch.load(a.ckpt, map_location='cpu')
    for k in ('params_ema', 'params'):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
            break
    net.load_state_dict(sd, strict=True)
    net.eval()
    n_train = sum(p.numel() for p in net.parameters())
    x = torch.rand(1, 3, 400, 600) * 0.2
    with torch.no_grad():
        y0 = net(x)
        net.reparameterize()
        plain = ARCH_REGISTRY.get(arch)(**dict(kw, rep=False)).eval()
        plain.load_state_dict(net.state_dict(), strict=True)
        y1 = plain(x)
    print(f'params: training {n_train:,} -> deployed {sum(p.numel() for p in plain.parameters()):,}')
    print(f'max |rep - merged| on a 400x600 image: {(y0 - y1).abs().max().item():.2e} (should be < 1e-4)')
    torch.save({'params': plain.state_dict()}, a.out)
    print(f'saved {a.out}  (load with the same network_g and rep: false)')


if __name__ == '__main__':
    main()
