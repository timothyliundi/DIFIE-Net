"""
Merge a trained checkpoint of any DIFIE arch that has a `rep: true` option (DIFIEUnfoldX, DIFIEUnfoldLR)
into the deployable model (same network_g with rep: false), and check that both give the same output.

Usage (from the repo root, one line):
  python reparam_convert_generic.py --yml options/train/<yml with rep: true>.yml
      --ckpt experiments/<name>/models/net_g_<iter>.pth  --out experiments/<name>/models/net_g_<iter>_deploy.pth
Evaluate the output with eval_llie.py --deploy.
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
    assert kw.get('rep', False), 'needs a yml with rep: true'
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
    print(f'{arch} params: training {n_train:,} -> deployed {sum(p.numel() for p in plain.parameters()):,}')
    print(f'max |rep - merged| on a 400x600 image: {(y0 - y1).abs().max().item():.2e} (should be < 1e-4)')
    torch.save({'params': plain.state_dict()}, a.out)
    print(f'saved {a.out}  (evaluate with eval_llie.py --deploy)')


if __name__ == '__main__':
    main()
