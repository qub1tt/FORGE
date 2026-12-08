"""
test.py – FORGE Evaluation (ASR + B-ASR).

Metrics:
  ASR   = N_evade / N_total
  B-ASR = N_{evade ∩ b >= threshold} / N_total

Usage:
    python test.py --model_path model.txt --samples_dir ./splits/test --ckpt_episode 1100
    python test.py --use_cuckoo --model_path model.txt --samples_dir ./splits/test --ckpt_episode 1100
"""

import os
import argparse

from ppo import PPOAgent
from env_multiclass import MulticlassEnv

parser = argparse.ArgumentParser(description='FORGE Testing')
parser.add_argument('--max_steps',          type=int,   default=50)
parser.add_argument('--ckpt_dir',           type=str,   default='./checkpoints/FORGE/')
parser.add_argument('--ckpt_episode',       type=int,   required=True)
parser.add_argument('--model_path',         type=str,   required=True)
parser.add_argument('--samples_dir',        type=str,   required=True)
parser.add_argument('--evaded_dir',         type=str,   default='./data/evaded/test')
parser.add_argument('--use_cuckoo',         action='store_true')
parser.add_argument('--cuckoo_config',      type=str,   default=None)
args = parser.parse_args()


def test():
    sha256list = os.listdir(args.samples_dir)
    total = len(sha256list)
    print(f'Test samples: {total} files in {args.samples_dir}')
    if total == 0:
        print('No test samples found. Exiting.')
        return

    env = MulticlassEnv(
        sha256list=sha256list,
        samples_dir=args.samples_dir,
        model_path=args.model_path,
        maxturns=args.max_steps,
        random_sample=False,
        output_path=args.evaded_dir,
        use_cuckoo=args.use_cuckoo,
        cuckoo_config=args.cuckoo_config,
    )

    agent = PPOAgent(
        state_dim  = env.state_dim,
        action_dim = env.action_dim,
        ckpt_dir   = args.ckpt_dir,
    )
    agent.load_models(args.ckpt_episode)

    arms_path = os.path.join(args.ckpt_dir, f'arms_{args.ckpt_episode}.pkl')
    env.load_arms(arms_path)

    log_path = 'test_results.txt'

    # ── Resume: load samples that were already run ──────────────────── #
    done_set = set()
    successes = 0

    if os.path.exists(log_path):
        with open(log_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('|')
                if len(parts) < 2:
                    continue
                sha = parts[0].strip()
                done_set.add(sha)
                if 'evaded=True' in line:
                    successes += 1
        print(f'Resumed: {len(done_set)} samples already done (evaded={successes})')

    skip_set = {
        # manually skip corrupted or problematic samples
    }

    remaining = [s for s in sha256list if s not in done_set and s not in skip_set]
    print(f'Remaining: {len(remaining)} samples')

    log_file = open(log_path, 'a')

    for i, sha256_target in enumerate(remaining):
        env.available_sha256 = [sha256_target]
        state = env.reset()
        done = False
        info = {}

        for _ in range(args.max_steps):
            action = agent.choose_action_deterministic(state)
            state, _, done, info = env.step(action)
            if done:
                break

        evaded     = info.get('evaded', False)
        drop       = info.get('confidence_drop', 0.0)
        orig       = info.get('original_class', '?')
        pred       = info.get('current_class', '?')
        actions    = info.get('history', {}).get('actions', [])
        evade_path = info.get('history', {}).get('evade_path', '')

        if evaded:
            successes += 1

        processed = len(done_set) + i + 1
        log_file.write(
            f'{env.sha256} | evaded={evaded} orig={orig} pred={pred} '
            f'drop={drop:.3f} evade_path={evade_path} | {actions}\n'
        )
        log_file.flush()

        print(
            f'[{processed:4d}/{total}] '
            f'orig={orig} pred={pred} | '
            f'evaded={evaded} drop={drop:.3f} | '
            f'actions=[{", ".join(actions)}]'
        )

        if processed % 100 == 0:
            print(f'  >>> ASR={successes/processed*100:.1f}%')

    log_file.close()

    ASR = successes / total * 100
    print(f'\n{"="*50}')
    print(f'  ASR: {ASR:.2f}%  ({successes}/{total})')
    print(f'{"="*50}')
    print('────── Test finished ──────')


if __name__ == '__main__':
    test()
