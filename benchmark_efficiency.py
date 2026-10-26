"""
Efficiency benchmark for LLIE models, all measured in ONE environment so the numbers are comparable.

For every --yml it builds network_g exactly as training does (ARCH_REGISTRY), then measures:
  1. parameters
  2. FLOPs / MACs for one H x W image (default 400 x 600, the LOL size)
       counted with torch.utils.flop_counter (conv / linear / matmul only;
       element-wise ops such as gates and activations are not counted - same for every model)
  3. GPU inference latency + peak memory at H x W (fp32, and bf16 if --amp bf16)
  4. CPU inference latency at H x W with ONE thread (rough stand-in for a phone CPU core)
  5. Training step time: forward + backward + Adam step, batch 8, 256x256 crops,
       plain MSE loss for every model (so the loss choice does not affect the comparison)
  6. Optional ONNX export (--onnx out_dir) for testing on an Android phone

Run from the repo root (so basicsr/archs/* are registered), e.g. (Windows, one line):
  python benchmark_efficiency.py --yml options/train/train_DIFIENetV3_LOLv2_Real_C_MSE_Perc.yml
      --yml options/train/train_DIFIENetV3_LOLv2_Real_C_MSE_Perc.yml --opts "inv_scale=4" --label DIFIE-quarter
      --yml options/train/train_MultinexOfficial_MultinexProtocol_LOLv2_Real.yml
      --amp bf16 --onnx onnx_out

--opts and --label apply to the --yml given just before them.
Close other GPU programs (and stop training runs) first, or the timings will be wrong.
Results are printed as a table and saved to results/efficiency.csv.
"""
import argparse
import csv
import os
import time

import torch
import torch.nn.functional as F
import yaml
from torch.utils.flop_counter import FlopCounterMode

from basicsr.utils.registry import ARCH_REGISTRY
import basicsr.archs  # noqa: F401  (registers every *_arch.py)


# ----------------------------------------------------------------------------- helpers
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', action='append', required=True, help='training yml (repeatable)')
    ap.add_argument('--opts', action='append', default=None,
                    help='overrides for the previous --yml, e.g. "inv_scale=4,base_channels=20"')
    ap.add_argument('--label', action='append', default=None, help='name for the previous --yml')
    ap.add_argument('--h', type=int, default=400)
    ap.add_argument('--w', type=int, default=600)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--patch', type=int, default=256)
    ap.add_argument('--amp', default='none', choices=['none', 'bf16'],
                    help='also time bf16 inference and use bf16 in the training step')
    ap.add_argument('--gpu_runs', type=int, default=100)
    ap.add_argument('--cpu_runs', type=int, default=5)
    ap.add_argument('--cpu_threads', type=int, default=1)
    ap.add_argument('--train_steps', type=int, default=100)
    ap.add_argument('--skip_cpu', action='store_true')
    ap.add_argument('--skip_train', action='store_true')
    ap.add_argument('--onnx', default=None, help='folder for ONNX exports (fixed H x W input)')
    ap.add_argument('--out', default='results/efficiency.csv')
    return ap


def pair_options(argv_list):
    """Attach each --opts / --label to the --yml that comes before it."""
    jobs, cur = [], None
    it = iter(argv_list)
    for tok in it:
        if tok == '--yml':
            cur = {'yml': next(it), 'opts': '', 'label': None}
            jobs.append(cur)
        elif tok == '--opts' and cur is not None:
            cur['opts'] = next(it)
        elif tok == '--label' and cur is not None:
            cur['label'] = next(it)
    return jobs


def build_net(yml, opts):
    with open(yml, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    kw = dict(cfg['network_g'])
    for item in [s for s in opts.split(',') if s.strip()]:
        k, v = item.split('=', 1)
        kw[k.strip()] = yaml.safe_load(v.strip())
    arch = kw.pop('type')
    return ARCH_REGISTRY.get(arch)(**kw), arch, cfg.get('name', os.path.basename(yml))


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


@torch.no_grad()
def time_inference(net, x, runs, dev, bf16=False, warmup=10):
    ctx = torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=bf16 and dev.type == 'cuda')
    with ctx:
        for _ in range(warmup):
            net(x)
        sync(dev)
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        t = []
        for _ in range(runs):
            t0 = time.perf_counter()
            net(x)
            sync(dev)
            t.append(time.perf_counter() - t0)
    t.sort()
    med = t[len(t) // 2] * 1000
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == 'cuda' else float('nan')
    return med, mem


def time_train_step(net, dev, batch, patch, steps, bf16, warmup=10):
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    lq = torch.rand(batch, 3, patch, patch, device=dev) * 0.3
    gt = torch.rand(batch, 3, patch, patch, device=dev)
    use_amp = bf16 and dev.type == 'cuda'

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            out = net(lq)
        loss = F.mse_loss(out.float(), gt)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()
    sync(dev)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    sync(dev)
    sec = (time.perf_counter() - t0) / steps
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == 'cuda' else float('nan')
    net.eval()
    return sec, mem


def count_flops(net, h, w):
    x = torch.rand(1, 3, h, w) * 0.3
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(x)
    return fc.get_total_flops()


# ----------------------------------------------------------------------------- main
def main():
    import sys
    ap = parse_args()
    args = ap.parse_args()
    jobs = pair_options(sys.argv[1:])
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    bf16 = args.amp == 'bf16'
    gpu_name = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'none'
    print(f'device: {gpu_name} | torch {torch.__version__} | image {args.h}x{args.w} | '
          f'train batch {args.batch} x {args.patch}^2 | amp {args.amp}\n')

    rows = []
    for job in jobs:
        net, arch, name = build_net(job['yml'], job['opts'])
        label = job['label'] or name
        net.eval()
        print(f'== {label}  ({arch} {job["opts"]})')
        r = {'model': label, 'arch': arch, 'opts': job['opts']}

        r['params'] = sum(p.numel() for p in net.parameters())
        print(f'   params            {r["params"]:,}')

        try:
            flops = count_flops(net.cpu(), args.h, args.w)
            r['GFLOPs'] = round(flops / 1e9, 2)
            r['GMACs'] = round(flops / 2e9, 2)
            print(f'   FLOPs @{args.h}x{args.w}  {r["GFLOPs"]} G  ({r["GMACs"]} GMACs)')
        except Exception as e:  # noqa: BLE001
            r['GFLOPs'] = r['GMACs'] = 'error'
            print(f'   FLOPs failed: {e}')

        if dev.type == 'cuda':
            net = net.to(dev)
            x = torch.rand(1, 3, args.h, args.w, device=dev) * 0.3
            r['gpu_ms_fp32'], r['gpu_mem_MB'] = time_inference(net, x, args.gpu_runs, dev)
            print(f'   GPU fp32          {r["gpu_ms_fp32"]:.2f} ms  (peak {r["gpu_mem_MB"]:.0f} MB)')
            if bf16:
                r['gpu_ms_bf16'], _ = time_inference(net, x, args.gpu_runs, dev, bf16=True)
                print(f'   GPU bf16          {r["gpu_ms_bf16"]:.2f} ms')

        if not args.skip_cpu:
            n_thr = torch.get_num_threads()
            torch.set_num_threads(args.cpu_threads)
            cpu = torch.device('cpu')
            xc = torch.rand(1, 3, args.h, args.w) * 0.3
            r['cpu_ms'], _ = time_inference(net.cpu(), xc, args.cpu_runs, cpu, warmup=2)
            torch.set_num_threads(n_thr)
            print(f'   CPU {args.cpu_threads} thread(s)   {r["cpu_ms"]:.0f} ms')

        if not args.skip_train:
            net = net.to(dev)
            sec, mem = time_train_step(net, dev, args.batch, args.patch, args.train_steps, bf16)
            r['train_s_per_iter'] = round(sec, 4)
            r['train_h_150k'] = round(sec * 150000 / 3600, 2)
            r['train_mem_MB'] = round(mem, 0)
            print(f'   train step        {sec * 1000:.1f} ms/iter  -> {r["train_h_150k"]} h per 150K iters '
                  f'(model compute only, no data loading/validation)  peak {mem:.0f} MB')

        if args.onnx:
            os.makedirs(args.onnx, exist_ok=True)
            path = os.path.join(args.onnx, f'{label}.onnx')
            try:
                torch.onnx.export(net.cpu().eval(), torch.rand(1, 3, args.h, args.w) * 0.3, path,
                                  input_names=['input'], output_names=['output'], opset_version=17,
                                  dynamo=False)
                r['onnx'] = path
                print(f'   ONNX saved        {path}')
            except Exception as e:  # noqa: BLE001
                r['onnx'] = 'error'
                print(f'   ONNX export failed: {e}')

        rows.append(r)
        del net
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        print()

    # summary
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    show = [k for k in ['model', 'params', 'GMACs', 'gpu_ms_fp32', 'gpu_ms_bf16', 'cpu_ms',
                        'train_s_per_iter', 'train_h_150k'] if k in keys]
    print(' | '.join(show))
    for r in rows:
        print(' | '.join(f'{r.get(k):.2f}' if isinstance(r.get(k), float) else str(r.get(k, '')) for k in show))
    print(f'\nsaved {args.out}  (device: {gpu_name})')


if __name__ == '__main__':
    main()
