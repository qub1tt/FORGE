"""
train.py – FORGE Training Loop.

Hyperparameters:
  max_episodes = 1100        max_steps = 50 (T)
  gamma = 0.99               lambda_gae = 0.95
  lr: 3e-4→1e-5 (linear_decay_lr, first 1e4 steps; the lr=1e-3 arg only affects the first step)
  K_epochs = 4               eps_clip: 0.2→0.1, entropy coef: 1e-2→1e-5 (linear, first 1e4 steps)
  vf_coef = 0.5
  buffer_capacity = 512      replay_mu = 0.5
  lambda_decay = 0.9         update_timestep = 64

Reward:
  r[t] = p_before - p_current   (dense, per-step)
  r[T] = 10 * b  if evaded

Priority:
  p(τ) = 0.7·behavior_score + 0.3·(p_initial - p_final)

Usage:
    python train.py --model_path model.txt --samples_dir ./splits/train
    python train.py --use_cuckoo --model_path model.txt --samples_dir ./splits/train
"""

import os
import argparse
import numpy as np

from ppo import PPOAgent, Memory
from env_multiclass import MulticlassEnv
from actions.action import ALL_ACTIONS
from utils import create_directory, plot_learning_curve

# ─────────────────────────────────────────────────────────────────────── #
#  Arguments                                                               #
# ─────────────────────────────────────────────────────────────────────── #
parser = argparse.ArgumentParser(description='FORGE Training')
parser.add_argument('--max_episodes',    type=int,   default=1100)
parser.add_argument('--max_steps',       type=int,   default=50,      help='T – max steps per episode')
parser.add_argument('--gamma',           type=float, default=0.99)
parser.add_argument('--lambda_gae',      type=float, default=0.95)
parser.add_argument('--lr',              type=float, default=1e-3)
parser.add_argument('--K_epochs',        type=int,   default=4)
parser.add_argument('--vf_coef',         type=float, default=0.5)
# guided replay hyperparameters
parser.add_argument('--buffer_capacity', type=int,   default=512,  help='Experience buffer capacity')
parser.add_argument('--replay_mu',       type=float, default=0.5,  help='μ – Poisson mean for replay count k')
parser.add_argument('--lambda_decay',    type=float, default=0.9,  help='λ_decay – age-based priority decay')
# Infrastructure
parser.add_argument('--resume_episode',  type=int,   default=0,       help='Resume from episode (load checkpoint)')
parser.add_argument('--evaded_dir',      type=str,   default='./data/evaded/multiclass')
parser.add_argument('--ckpt_dir',        type=str,   default='./checkpoints/FORGE/')
parser.add_argument('--reward_path',     type=str,   default='./output_images/reward_forge.png')
parser.add_argument('--model_path',      type=str,   required=True,   help='Path to LightGBM model (.txt)')
parser.add_argument('--samples_dir',     type=str,   required=True,   help='Directory of PE samples (train)')
parser.add_argument('--use_cuckoo',      action='store_true',         help='Use real Cuckoo Sandbox')
parser.add_argument('--cuckoo_config',   type=str,   default=None)
args = parser.parse_args()


# ─────────────────────────────────────────────────────────────────────── #
#  Train                                                                   #
# ─────────────────────────────────────────────────────────────────────── #

def train():
    # ── List samples (skip already evaded) ────────────────────────── #
    all_samples = set(os.listdir(args.samples_dir))
    evaded_set = set()
    if os.path.isdir(args.evaded_dir):
        for cls_dir in os.listdir(args.evaded_dir):
            cls_path = os.path.join(args.evaded_dir, cls_dir)
            if os.path.isdir(cls_path):
                evaded_set.update(os.listdir(cls_path))
    sha256list = list(all_samples - evaded_set)

    print(f'Samples: {len(sha256list)} total (evaded={len(evaded_set)})')

    # ── Environment ───────────────────────────────────────────────── #
    env = MulticlassEnv(
        sha256list=sha256list,
        samples_dir=args.samples_dir,
        model_path=args.model_path,
        maxturns=args.max_steps,
        random_sample=True,
        use_cuckoo=args.use_cuckoo,
        cuckoo_config=args.cuckoo_config,
    )

    # ── Agent (PPO + guided replay) ────────────────────────────────── #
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
        lambda_decay    = args.lambda_decay,
    )

    # ── Resume checkpoint ─────────────────────────────────────────── #
    start_episode = 1
    if args.resume_episode > 0:
        agent.load_models(args.resume_episode)
        env.load_arms(os.path.join(args.ckpt_dir, f'arms_{args.resume_episode}.pkl'))
        start_episode = args.resume_episode + 1
        print(f'Resumed from episode {args.resume_episode}')

    memory = Memory()

    # ── Directories ───────────────────────────────────────────────── #
    create_directory(args.ckpt_dir, [])
    os.makedirs('output_images', exist_ok=True)

    # ── Tracking ──────────────────────────────────────────────────── #
    total_rewards = []
    avg_rewards   = []

    if args.resume_episode > 0 and os.path.exists('training_log.txt'):
        with open('training_log.txt', 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 3:
                    try:
                        total_rewards.append(float(parts[1]))
                        avg_rewards.append(float(parts[2]))
                    except (ValueError, IndexError):
                        pass
        print(f'Loaded {len(total_rewards)} episodes from training_log.txt')

    # ── Cross-episode accumulation (ICMPPO style) ─────────────────── #
    timestep_count  = 0       # steps since last update
    pending_ep_infos = []     # episode_infos waiting to be passed to update()

    for episode in range(start_episode, args.max_episodes + 1):
        state = env.reset()
        memory_start_idx = len(memory.states)   # slice start for this episode
        total_reward = 0.0
        done = False
        info = {}

        # ── ROLLOUT ───────────────────────────────────────────────── #
        episode_actions = []
        for _ in range(args.max_steps):
            # 1. Choose action via old policy
            action, logprob, value = agent.choose_action(state)

            # 2. Step environment
            next_state, r_e, done, info = env.step(action)

            episode_actions.append(ALL_ACTIONS[action])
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

        # ── Record episode info with its memory slice ──────────────── #
        # slice (start, end) indexes into the accumulated memory batch.
        pending_ep_infos.append({
            'evaded':           info.get('evaded', False),
            'behavior_score':   info.get('behavior_score', 0.0),
            'confidence_drop':  info.get('confidence_drop', 0.0),
            'slice':            (memory_start_idx, len(memory.states)),
        })

        # ── Logging ───────────────────────────────────────────────── #
        total_rewards.append(total_reward)
        avg_reward = np.mean(total_rewards[-50:])
        avg_rewards.append(avg_reward)

        ep_evaded = info.get('evaded', False)
        ep_orig   = info.get('original_class', '?')
        ep_pred   = info.get('current_class', '?')
        ep_drop   = info.get('confidence_drop', 0.0)
        ep_b      = f" b={info.get('behavior_score', 0):.3f}" if ep_evaded else ""
        buf_size  = len(agent.exp_buffer)

        print(
            f'EP:{episode:4d} | '
            f'Reward:{total_reward:8.4f} | '
            f'Avg:{avg_reward:8.4f} | '
            f'orig={ep_orig} pred={ep_pred} | '
            f'evaded={ep_evaded}{ep_b} drop={ep_drop:.3f} | '
            f'buf={buf_size} | '
            f'actions=[{", ".join(episode_actions)}]'
        )

        # ── guided replay + PPO update every 64 steps ───────────────────────── #
        if timestep_count >= 64 and len(memory.states) >= 2:
            agent.update(memory, pending_ep_infos)
            memory.clear()
            pending_ep_infos.clear()
            timestep_count = 0

        # ── Plot ──────────────────────────────────────────────────── #
        episodes_list = list(range(1, len(total_rewards) + 1))
        plot_learning_curve(episodes_list, total_rewards,
                            'FORGE Reward', 'Reward', args.reward_path)

        # ── Save checkpoints ──────────────────────────────────────── #
        if episode % 100 == 0:
            agent.save_models(episode)
            env.save_arms(os.path.join(args.ckpt_dir, f'arms_{episode}.pkl'))

        # ── Log to file ───────────────────────────────────────────── #
        with open('training_log.txt', 'a') as f:
            f.write(f'{episode},{total_reward:.6f},{avg_reward:.6f}\n')

    # ── Final update for any remaining steps ──────────────────────── #
    if len(memory.states) >= 2 and pending_ep_infos:
        agent.update(memory, pending_ep_infos)

    print('────── Train finished ──────')


if __name__ == '__main__':
    train()
