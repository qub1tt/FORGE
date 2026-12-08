"""
test_without_er.py – Evaluation for V3: PPO + TS + reward×b, no ER. Parallel.

Metrics:
  ASR = N_evade / N_total

Usage:
    python test_without_er.py --model_path lgbm.txt --samples_dir ./splits/test --ckpt_episode 1000
    python test_without_er.py --model_path lgbm.txt --samples_dir ./splits/test --ckpt_episode 1000 --workers 4
"""

# Make the repository root importable when this script is run from a subfolder.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))


import os
import hashlib
import argparse
import ctypes
import multiprocessing as mp
from multiprocessing import Lock, Value

from ppo import PPOAgent
from env_multiclass import MulticlassEnv

parser = argparse.ArgumentParser(description='FORGE V3 Testing (no ER)')
parser.add_argument('--max_steps',    type=int, default=50)
parser.add_argument('--ckpt_dir',     type=str, default='./checkpoints/without_er/')
parser.add_argument('--ckpt_episode', type=int, required=True)
parser.add_argument('--model_path',   type=str, required=True)
parser.add_argument('--samples_dir',  type=str, required=True)
parser.add_argument('--evaded_dir',   type=str, default='./data/evaded/without_er')
parser.add_argument('--workers',      type=int, default=mp.cpu_count())
args = parser.parse_args()

LOG_PATH = 'test_results_without_er.txt'

SKIP_SET = {
    "5118efed31fe03898f70f13c466346ddcec588cd8009626840d7891977596aec",
    "e89607817465dce92b4dd6cd1a0f29fad739f7194845f78dad9e30b332ed1b15",
    "b937e91777a20070ac3ca5d413b46e82df5808d78b7a1098f43e239140ff96da",
    "e27b38c1718e6cbc9be5231e7b16cabf5177dda996ed60361dbee77684363fc5",
}

_env    = None
_agent  = None
_lock   = None
_done_c = None


def init_worker(lock, done_c, samples_dir, model_path, ckpt_dir, ckpt_episode,
                max_steps, evaded_dir):
    global _env, _agent, _lock, _done_c
    _lock   = lock
    _done_c = done_c

    _env = MulticlassEnv(
        sha256list=[],
        samples_dir=samples_dir,
        model_path=model_path,
        maxturns=max_steps,
        random_sample=False,
        output_path=evaded_dir,
        use_cuckoo=False,
        use_ts=True,           # TS enabled
    )
    _agent = PPOAgent(
        state_dim  = _env.state_dim,
        action_dim = _env.action_dim,
        ckpt_dir   = ckpt_dir,
    )
    _agent.load_models(ckpt_episode)


def run_sample(sha256_target):
    _env.available_sha256 = [sha256_target]
    state = _env.reset()
    done  = False
    info  = {}

    for _ in range(args.max_steps):
        action = _agent.choose_action_deterministic(state)
        state, _, done, info = _env.step(action)
        if done:
            break

    evaded  = info.get('evaded', False)
    drop    = info.get('confidence_drop', 0.0)
    orig    = info.get('original_class', '?')
    pred    = info.get('current_class', '?')
    actions = info.get('history', {}).get('actions', [])
    sha     = _env.sha256

    if not evaded and _env.bytez:
        class_dir = os.path.join(args.evaded_dir, f'class_{orig}')
        os.makedirs(class_dir, exist_ok=True)
        new_sha = hashlib.sha256(_env.bytez).hexdigest()
        save_path = os.path.join(class_dir, new_sha)
        if not os.path.exists(save_path):
            with open(save_path, 'wb') as f:
                f.write(_env.bytez)

    line = (f'{sha} | evaded={evaded} orig={orig} pred={pred} '
            f'drop={drop:.3f} | {actions}\n')

    with _lock:
        with open(LOG_PATH, 'a') as f:
            f.write(line)
        with _done_c.get_lock():
            _done_c.value += 1
        done_now = _done_c.value

    print(f'[{done_now}] orig={orig} pred={pred} | evaded={evaded} drop={drop:.3f} | '
          f'actions=[{", ".join(actions)}]')

    return evaded


def test():
    sha256list = os.listdir(args.samples_dir)
    total = len(sha256list)
    print(f'Test samples: {total} files in {args.samples_dir}')
    if total == 0:
        print('No test samples found. Exiting.')
        return

    done_set  = set()
    successes = 0
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('|')
                if len(parts) < 2:
                    continue
                done_set.add(parts[0].strip())
                if 'evaded=True' in line:
                    successes += 1
        print(f'Resumed: {len(done_set)} done (evaded={successes})')

    remaining = [s for s in sha256list if s not in done_set and s not in SKIP_SET]
    print(f'Remaining: {len(remaining)} | Workers: {args.workers}\n')

    lock   = Lock()
    done_c = Value(ctypes.c_int, len(done_set))

    with mp.Pool(
        processes=args.workers,
        initializer=init_worker,
        initargs=(lock, done_c,
                  args.samples_dir, args.model_path, args.ckpt_dir, args.ckpt_episode,
                  args.max_steps, args.evaded_dir),
    ) as pool:
        results = pool.map(run_sample, remaining)

    successes += sum(results)
    ASR = successes / total * 100
    print(f'\n{"="*50}')
    print(f'  ASR: {ASR:.2f}%  ({successes}/{total})')
    print(f'{"="*50}')
    print('────── Test finished (V3: without ER) ──────')


if __name__ == '__main__':
    test()
