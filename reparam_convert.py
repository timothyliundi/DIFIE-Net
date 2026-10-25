"""
Merge the training-time re-parameterisation branches of a DIFIE-Net v3 checkpoint
into a plain deployable model (same parameters as rep_branches=False).

Usage (from the repo root):
  python reparam_convert.py --yml options/train/train_DIFIENetV3_LOLv2_Real_C_MSE_Perc_Rep_seed42.yml ^
      --ckpt experiments/DIFIENetV3_c22_b4_s1_150k_LOLv2_Real_C_MSE_Perc_Rep_seed42/models/net_g_latest.pth ^
      --out  experiments/DIFIENetV3_c22_b4_s1_150k_LOLv2_Real_C_MSE_Perc_Rep_seed42/models/net_g_deploy.pth

Then evaluate the deployed file with rep_branches switched off:
  python diagnose_error.py --yml <same yml> --opts "rep_branches=False" --ckpt <out> --lq ... --gt ...
"""
import argparse

import torch
import yaml

from basicsr.utils.registry import ARCH_REGISTRY
import basicsr.archs  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--key', default='params_ema')
    a = ap.parse_args()

    with open(a.yml, 'r', encoding='utf-8') as f:
        kw = dict(yaml.safe_load(f)['network_g'])
    arch = kw.pop('type')
    assert kw.get('rep_branches', False), 'this yml does not use rep_branches'

    net = ARCH_REGISTRY.get(arch)(**kw)
    sd = torch.load(a.ckpt, map_location='cpu')
    net.load_state_dict(sd.get(a.key, sd.get('params', sd)), strict=True)
    net.eval()
    n_train = sum(p.numel() for p in net.parameters())

    x = torch.rand(1, 3, 400, 600) * 0.2
    with torch.no_grad():
        y_before = net(x)
        net.reparameterize()
        y_after = net(x)

    kw_plain = dict(kw, rep_branches=False)
    plain = ARCH_REGISTRY.get(arch)(**kw_plain)
    plain.load_state_dict(net.state_dict(), strict=True)
    plain.eval()
    with torch.no_grad():
        y_plain = plain(x)
    n_dep = sum(p.numel() for p in plain.parameters())

    err = max((y_before - y_after).abs().max().item(), (y_before - y_plain).abs().max().item())
    print(f'training params {n_train:,} -> deployed params {n_dep:,}')
    print(f'max output difference after merging: {err:.2e}  (should be ~1e-6 or smaller)')
    sd_out = plain.state_dict()
    torch.save({'params': sd_out, 'params_ema': sd_out}, a.out)
    print(f'saved {a.out}')


if __name__ == '__main__':
    main()
