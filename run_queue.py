"""
Training queue: wait until a running training job has finished, then train the given ymls
one after another (only one job on the GPU at a time).

A BasicSR run is finished when it has written  experiments/<name>/models/net_g_latest.pth
(saved once, at the very end of training). <name> is the `name:` field of that run's yml.

Usage (from the repo root, in a SECOND terminal with the same conda env), one line:
  python run_queue.py --wait-yml options/train/<currently_running>.yml
                      options/train/<next_1>.yml options/train/<next_2>.yml ...

Without --wait-yml the queue starts immediately. Each job runs as
  python basicsr/train.py -opt <yml> --auto_resume
If a job crashes (e.g. the Windows "CUDA error: unknown error"), it is resumed automatically,
up to --retries times, before the queue moves on. Everything is also written to queue_log.txt.
"""
import argparse
import datetime
import glob
import os
import re
import subprocess
import sys
import time

import yaml


def exp_name(yml):
    with open(yml, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)['name']


def finished(yml):
    return os.path.isfile(os.path.join('experiments', exp_name(yml), 'models', 'net_g_latest.pth'))


def progress(yml):
    """One status line from the newest training log of that run: iteration, ETA, last and best PSNR."""
    logs = glob.glob(os.path.join('experiments', exp_name(yml), 'train_*.log'))
    if not logs:
        return 'no log file yet'
    try:
        with open(max(logs, key=os.path.getmtime), 'r', encoding='utf-8', errors='ignore') as f:
            t = f.read()[-20000:]
    except OSError:
        return 'log not readable yet'
    it = re.findall(r'iter:\s*([\d,]+), lr.*?eta: ([\d:]+)', t)
    ps = re.findall(r'# psnr: (\S+)\s+Best: (\S+) @ (\d+) iter', t)
    total = re.findall(r'iters: (\d+)', t)
    msg = []
    if it:
        msg.append(f'iter {it[-1][0]}' + (f' / {int(total[-1]):,}' if total else '') + f' | eta {it[-1][1]}')
    if ps:
        msg.append(f'last PSNR {float(ps[-1][0]):.2f} | best {float(ps[-1][1]):.2f} @ {int(ps[-1][2]):,}')
    return ' | '.join(msg) if msg else 'starting ...'


def log(msg):
    line = f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
    print(line, flush=True)
    with open('queue_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ymls', nargs='+', help='ymls to train, in order')
    ap.add_argument('--wait-yml', default=None, help='yml of the run that is training now')
    ap.add_argument('--poll', type=int, default=30, help='seconds between checks / status lines')
    ap.add_argument('--retries', type=int, default=2, help='automatic resumes after a crash')
    a = ap.parse_args()

    for y in a.ymls + ([a.wait_yml] if a.wait_yml else []):
        if not os.path.isfile(y):
            sys.exit(f'yml not found: {y}')

    if a.wait_yml:
        log(f'waiting for "{exp_name(a.wait_yml)}" to finish (status every {a.poll} s) ...')
        while not finished(a.wait_yml):
            print(f'[{datetime.datetime.now():%H:%M:%S}] running: {progress(a.wait_yml)}', flush=True)
            time.sleep(a.poll)
        log('current run finished')
        time.sleep(30)                       # let the old process release the GPU

    for y in a.ymls:
        if finished(y):
            log(f'skip {y}: already finished')
            continue
        for attempt in range(a.retries + 1):
            log(f'start {y}' + (f' (resume attempt {attempt})' if attempt else ''))
            code = subprocess.call([sys.executable, 'basicsr/train.py', '-opt', y, '--auto_resume'])
            if code == 0 and finished(y):
                log(f'done  {y}')
                break
            log(f'{y} stopped with exit code {code}')
            time.sleep(60)
        else:
            log(f'giving up on {y} after {a.retries} resumes; moving on')
    log('queue empty')


if __name__ == '__main__':
    main()
