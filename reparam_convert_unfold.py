"""
Merge a trained DIFIEUnfoldRep checkpoint into a plain Unfold K2 checkpoint (19,477 params) and
check that both give the same output.

Usage (from the repo root, one line):
  python reparam_convert_unfold.py --yml options/train/train_DIFIEUnfoldRep_MultinexProtocol_LOLv1_c19_K2B2_rep.yml
      --ckpt experiments/DIFIEUnfoldRep_c19_K2B2_rep_MultinexProtocol_LOLv1/models/net_g_latest.pth
      --out  experiments/DIFIEUnfoldRep_c19_K2B2_rep_MultinexProtocol_LOLv1/models/net_g_latest_deploy.pth

The output file loads into type DIFIEUnfold with the same base_channels / num_stages / blocks_per_stage
(e.g. in benchmark_efficiency.py or for testing).
"""
import argparse

import torch
import yaml

import basicsr.archs  # noqa: F401  (registers the archs)
from basicsr.archs.difie_unfold_arch import DIFIEUnfold
from basicsr.utils.registry import ARCH_REGISTRY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    with open(a.yml, 'r', encoding='utf-8') as f:
        kw = dict(yaml.safe_load(f)['network_g'])
    assert kw.pop('type') == 'DIFIEUnfoldRep', 'this yml is not a DIFIEUnfoldRep model'
    net = ARCH_REGISTRY.get('DIFIEUnfoldRep')(**kw)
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
        plain = DIFIEUnfold(**kw).eval()
        plain.load_state_dict(net.state_dict(), strict=True)
        y1 = plain(x)
    n_dep = sum(p.numel() for p in plain.parameters())
    print(f'params: training {n_train:,} -> deployed {n_dep:,}')
    print(f'max |rep - merged| on a 400x600 image: {(y0 - y1).abs().max().item():.2e} (should be < 1e-4)')
    torch.save({'params': plain.state_dict()}, a.out)
    print(f'saved {a.out}  (load with type: DIFIEUnfold)')


if __name__ == '__main__':
    main()
