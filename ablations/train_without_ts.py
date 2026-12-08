"""
train_without_ts.py – Ablation: PPO + ER + behavior reward, NO Thompson Sampling.

Behavior score b: 5 original + 5 modified runs submitted to the Cuckoo hosts.

Usage:
    python train_without_ts.py --model_path lgbm.txt --samples_dir ./splits/train --use_cuckoo
Resumes automatically if --ckpt_dir contains a checkpoint.
"""

# Make the repository root importable when this script is run from a subfolder.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))


import os
import re
import argparse
import numpy as np

from ppo import PPOAgent, Memory
from env_multiclass import MulticlassEnv
from utils import plot_learning_curve

parser = argparse.ArgumentParser(description='Ablation: PPO + ER + reward×b, no TS')
parser.add_argument('--max_episodes',    type=int,   default=1000)
parser.add_argument('--max_steps',       type=int,   default=50)
parser.add_argument('--gamma',           type=float, default=0.99)
parser.add_argument('--lambda_gae',      type=float, default=0.95)
parser.add_argument('--lr',              type=float, default=1e-3)
parser.add_argument('--K_epochs',        type=int,   default=4)
parser.add_argument('--vf_coef',         type=float, default=0.5)
parser.add_argument('--buffer_capacity', type=int,   default=512)
parser.add_argument('--replay_mu',       type=float, default=0.5)
parser.add_argument('--ckpt_dir',        type=str,   default='./checkpoints/without_ts/')
parser.add_argument('--save_every',      type=int,   default=100)
parser.add_argument('--model_path',      type=str,   required=True)
parser.add_argument('--samples_dir',     type=str,   required=True)
parser.add_argument('--use_cuckoo',      action='store_true', help='Use real Cuckoo Sandbox')
parser.add_argument('--cuckoo_config',   type=str,   default='configs/cuckoo.yaml')
args = parser.parse_args()

LOG_FILE    = 'training_log_without_ts.txt'
REWARD_PATH = './output_images/reward_without_ts.png'


# ── Helpers ───────────────────────────────────────────────────────────── #
def find_latest_checkpoint(ckpt_dir):
    if not os.path.isdir(ckpt_dir):
        return 0
    episodes = [
        int(m.group(1))
        for f in os.listdir(ckpt_dir)
        if (m := re.match(r'policy_(\d+)\.pth', f))
    ]
    return max(episodes) if episodes else 0


def load_past_rewards(log_file):
    rewards = []
    if os.path.exists(log_file):
        with open(log_file) as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    try:
                        rewards.append(float(parts[1]))
                    except ValueError:
                        pass
    return rewards


# ── Training loop ─────────────────────────────────────────────────────── #
def train():
    sha256list = list(os.listdir(args.samples_dir))
    print(f'Samples: {len(sha256list)}')

    env = MulticlassEnv(
        sha256list=sha256list,
        samples_dir=args.samples_dir,
        model_path=args.model_path,
        maxturns=args.max_steps,
        random_sample=True,
        output_path='./data/evaded/without_ts',
        use_cuckoo=args.use_cuckoo,
        cuckoo_config=args.cuckoo_config,
        use_ts=False,
    )

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs('output_images', exist_ok=True)

    agent = PPOAgent(
        state_dim       = env.state_dim,
        action_dim      = env.action_dim,
        n_latent_var    = 256,
        lr              = args.lr,
        gamma           = args.gamma,
        lambda_gae      = args.lambda_gae,
        K_epochs        = args.K_epochs,
        vf_coef         = args.vf_coef,
        ckpt_dir        = args.ckpt_dir,
        buffer_capacity = args.buffer_capacity,
        replay_mu       = args.replay_mu,
    )

    start_episode = find_latest_checkpoint(args.ckpt_dir)
    if start_episode > 0:
        agent.load_models(start_episode)
        print(f'Resumed from episode {start_episode}')

    total_rewards = load_past_rewards(LOG_FILE)[:start_episode]
    memory = Memory()
    timestep_count = 0
    pending_ep_infos = []

    for episode in range(start_episode + 1, args.max_episodes + 1):
        state = env.reset()
        memory_start_idx = len(memory.states)
        total_reward = 0.0
        done = False
        info = {}

        for _ in range(args.max_steps):
            action, logprob, value = agent.choose_action(state)
            next_state, r_e, done, info = env.step(action)

            memory.states.append(state)
            memory.actions.append(action)
            memory.logprobs.append(logprob)
            memory.rewards.append(r_e)
            memory.dones.append(float(done))
            memory.values.append(value)
            total_reward += r_e
            timestep_count += 1
            state = next_state
            if done:
                break

        pending_ep_infos.append({
            'evaded':          info.get('evaded', False),
            'behavior_score':  info.get('behavior_score', 0.0),
            'confidence_drop': info.get('confidence_drop', 0.0),
            'slice':           (memory_start_idx, len(memory.states)),
        })

        total_rewards.append(total_reward)
        avg_reward = np.mean(total_rewards[-50:])
        ep_evaded = info.get('evaded', False)
        ep_b = f" b={info.get('behavior_score',0):.3f}" if ep_evaded else ""
        print(f'EP:{episode:4d} | Reward:{total_reward:8.4f} | Avg:{avg_reward:8.4f} | '
              f'evaded={ep_evaded}{ep_b} drop={info.get("confidence_drop",0):.3f}')

        if timestep_count >= 64 and len(memory.states) >= 2:
            agent.update(memory, pending_ep_infos)
            memory.clear()
            pending_ep_infos.clear()
            timestep_count = 0

        if episode % args.save_every == 0:
            agent.save_models(episode)

        plot_learning_curve(list(range(1, len(total_rewards)+1)), total_rewards,
                            'PPO without TS Reward', 'Reward', REWARD_PATH)

        with open(LOG_FILE, 'a') as f:
            f.write(f'{episode},{total_reward:.6f},{avg_reward:.6f}\n')

    if len(memory.states) >= 2 and pending_ep_infos:
        agent.update(memory, pending_ep_infos)
    print('────── Train finished (PPO + ER, no TS) ──────')


if __name__ == '__main__':
    train()
