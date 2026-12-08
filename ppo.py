"""
ppo.py – FORGE agent (PPO + guided experience replay).

Reward:
  r[t] = p_before - p_current   (dense, per-step confidence drop)
  r[T] = 10 * b  if evaded      (terminal task signal)

guided replay:
  Priority: p(τ) = 0.7·behavior_score + 0.3·(p_initial - p_final)
  Sampling: prefix-sum proportional
  Age decay: p(τ) ← p(τ)·λ_decay on each replay
"""

import os
import pickle
import random
import numpy as np
import torch as T
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

device = T.device("cuda:0" if T.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════ #
#  Linear decay utilities                                                  #
# ═══════════════════════════════════════════════════════════════════════ #
def linear_decay_lr(optimizer, n_step, max_step=10000, max_lr=3e-4, min_lr=1e-5):
    if n_step >= max_step:
        optimizer.param_groups[0]['lr'] = min_lr
    else:
        optimizer.param_groups[0]['lr'] = (min_lr - max_lr) / max_step * n_step + max_lr

def linear_decay_beta(n_step, max_step=10000, max_b=1e-2, min_b=1e-5):
    if n_step >= max_step:
        return min_b
    return (min_b - max_b) / max_step * n_step + max_b

def linear_decay_eps(n_step, max_step=10000, max_e=0.2, min_e=0.1):
    if n_step >= max_step:
        return min_e
    return (min_e - max_e) / max_step * n_step + max_e


# ═══════════════════════════════════════════════════════════════════════ #
#  Trajectory Memory (on-policy rollout buffer)                            #
# ═══════════════════════════════════════════════════════════════════════ #
class Memory:
    def __init__(self):
        self.states   = []
        self.actions  = []
        self.logprobs = []
        self.rewards  = []
        self.dones    = []
        self.values   = []

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()


# ═══════════════════════════════════════════════════════════════════════ #
#  guided replay Experience Buffer                                                #
# ═══════════════════════════════════════════════════════════════════════ #
class ExperienceBuffer:
    def __init__(self, capacity: int = 512):
        self.capacity = capacity
        self.buffer: list[dict] = []

    def add(self, trajectory: dict, priority: float) -> int:
        trajectory = dict(trajectory)
        trajectory['priority'] = max(priority, 1e-6)

        if len(self.buffer) < self.capacity:
            self.buffer.append(trajectory)
            return len(self.buffer) - 1
        else:
            min_idx = int(np.argmin([t['priority'] for t in self.buffer]))
            if priority <= self.buffer[min_idx]['priority']:
                return -1
            self.buffer[min_idx] = trajectory
            return min_idx

    def sample(self, k: int) -> list[dict]:
        if k <= 0 or not self.buffer:
            return []

        k = min(k, len(self.buffer))
        priorities = np.array([t['priority'] for t in self.buffer], dtype=np.float64)
        total = priorities.sum()
        if total <= 0:
            indices = random.sample(range(len(self.buffer)), k)
            return [(idx, self.buffer[idx]) for idx in indices]

        prefix = np.cumsum(priorities)
        selected = []
        used_idx = set()
        attempts = 0
        while len(selected) < k and attempts < k * 10:
            z = random.uniform(0.0, total)
            idx = int(np.searchsorted(prefix, z, side='left'))
            idx = min(idx, len(self.buffer) - 1)
            if idx not in used_idx:
                used_idx.add(idx)
                selected.append((idx, self.buffer[idx]))
            attempts += 1

        return selected

    def decay_priority(self, buffer_idx: int, lambda_decay: float = 0.9):
        self.buffer[buffer_idx]['priority'] *= lambda_decay
        self.buffer[buffer_idx]['priority'] = max(
            self.buffer[buffer_idx]['priority'], 1e-6
        )

    def __len__(self):
        return len(self.buffer)


# ═══════════════════════════════════════════════════════════════════════ #
#  ActorCritic Network                                                     #
# ═══════════════════════════════════════════════════════════════════════ #
class ActorCriticNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, n_latent_var=256):
        super().__init__()

        def init_ortho(m, gain=np.sqrt(2)):
            nn.init.orthogonal_(m.weight, gain=gain)
            nn.init.constant_(m.bias, 0)
            return m

        self.body = nn.Sequential(
            init_ortho(nn.Linear(state_dim, n_latent_var)),
            nn.Tanh(),
            init_ortho(nn.Linear(n_latent_var, n_latent_var)),
            nn.Tanh(),
        )
        self.actor_head  = init_ortho(nn.Linear(n_latent_var, action_dim), gain=0.01)
        self.critic_head = init_ortho(nn.Linear(n_latent_var, 1), gain=1.0)
        self.to(device)

    def forward(self, state):
        x     = self.body(state)
        probs = F.softmax(self.actor_head(x), dim=-1).clamp(min=1e-8)
        value = self.critic_head(x)
        return probs, value

    def get_action(self, state):
        state_t = T.tensor(state, dtype=T.float).unsqueeze(0).to(device)
        with T.no_grad():
            probs, value = self.forward(state_t)
        dist   = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()

    def evaluate(self, states, actions):
        probs, values = self.forward(states)
        dist      = Categorical(probs)
        logprobs  = dist.log_prob(actions)
        entropy   = dist.entropy()
        return logprobs, values.squeeze(-1), entropy

    def get_value(self, states_np: np.ndarray) -> np.ndarray:
        states_t = T.tensor(states_np, dtype=T.float).to(device)
        with T.no_grad():
            _, values = self.forward(states_t)
        return values.squeeze(-1).cpu().numpy()

    def save_checkpoint(self, path):
        T.save(self.state_dict(), path)

    def load_checkpoint(self, path):
        self.load_state_dict(T.load(path, map_location=device))


# ═══════════════════════════════════════════════════════════════════════ #
#  PPO Agent with guided replay                                                   #
# ═══════════════════════════════════════════════════════════════════════ #
class PPOAgent:
    def __init__(
        self,
        state_dim       = 2568,
        action_dim      = 15,
        n_latent_var    = 256,
        lr              = 1e-3,
        betas           = (0.9, 0.999),
        gamma           = 0.99,
        lambda_gae      = 0.95,
        K_epochs        = 4,
        vf_coef         = 0.5,
        ckpt_dir        = './checkpoints/FORGE/',
        buffer_capacity = 512,
        replay_mu       = 0.5,
        lambda_decay    = 0.9,
    ):
        self.gamma        = gamma
        self.lambda_gae   = lambda_gae
        self.K_epochs     = K_epochs
        self.vf_coef      = vf_coef
        self.timestep     = 0
        self.ckpt_dir     = ckpt_dir
        self.replay_mu    = replay_mu
        self.lambda_decay = lambda_decay

        self.policy     = ActorCriticNetwork(state_dim, action_dim, n_latent_var)
        self.policy_old = ActorCriticNetwork(state_dim, action_dim, n_latent_var)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer_policy = optim.Adam(self.policy.parameters(), lr=lr, betas=betas)
        self.exp_buffer       = ExperienceBuffer(capacity=buffer_capacity)

    # ─── Action selection ──────────────────────────────────────────── #
    def choose_action(self, state):
        return self.policy_old.get_action(state)

    def choose_action_deterministic(self, state):
        state_t = T.tensor(state, dtype=T.float).unsqueeze(0).to(device)
        with T.no_grad():
            probs, _ = self.policy.forward(state_t)
        return T.argmax(probs, dim=-1).item()

    # ─── GAE ───────────────────────────────────────────────────────── #
    def _compute_gae(self, rewards, values, dones):
        advantages = []
        gae        = 0.0
        next_val   = 0.0

        for t in reversed(range(len(rewards))):
            mask     = 1.0 - dones[t]
            delta    = rewards[t] + self.gamma * next_val * mask - values[t]
            gae      = delta + self.gamma * self.lambda_gae * mask * gae
            advantages.insert(0, gae)
            next_val = values[t]

        advantages_t = T.tensor(advantages, dtype=T.float).to(device)
        returns_t    = advantages_t + T.tensor(values, dtype=T.float).to(device)
        return advantages_t, returns_t

    # ─── Trajectory priority ───────────────────────────────────────── #
    def _compute_priority(self, behavior_score: float, confidence_drop: float) -> float:
        """p(τ) = 0.7·behavior_score + 0.3·(p_initial - p_final)"""
        return 0.7 * float(behavior_score) + 0.3 * max(float(confidence_drop), 0.0)

    # ─── Main update (guided replay + PPO, cross-episode) ─────────────────── #
    def update(self, memory: Memory, episode_infos: list):
        N_batch = len(memory.states)
        if N_batch < 2:
            return

        self.timestep += N_batch

        states_np     = np.array(memory.states,   dtype=np.float32)
        actions_list  = list(memory.actions)
        logprobs_list = list(memory.logprobs)
        rewards_list  = list(memory.rewards)
        dones_list    = list(memory.dones)

        # ── Insert each episode into guided replay ───────────────────────── #
        new_buf_indices = set()
        for ep_info in episode_infos:
            s, e  = ep_info['slice']
            p_tau = self._compute_priority(
                ep_info['behavior_score'],
                ep_info['confidence_drop'],
            )
            traj = {
                'states':   states_np[s:e],
                'actions':  actions_list[s:e],
                'logprobs': logprobs_list[s:e],
                'rewards':  rewards_list[s:e],
                'dones':    dones_list[s:e],
            }
            buf_idx = self.exp_buffer.add(traj, p_tau)
            if buf_idx >= 0:
                new_buf_indices.add(buf_idx)

        # ── Sample replayed trajectories ───────────────────────────── #
        k = int(np.random.poisson(self.replay_mu))
        replayed_with_idx = [
            (buf_idx, traj_r)
            for buf_idx, traj_r in self.exp_buffer.sample(k)
            if buf_idx not in new_buf_indices
        ]

        # ── GAE on current batch ───────────────────────────────────── #
        V_batch                = self.policy.get_value(states_np).tolist()
        adv_batch, ret_batch   = self._compute_gae(rewards_list, V_batch, dones_list)

        adv_list = [adv_batch]
        ret_list = [ret_batch]
        s_all    = [states_np]
        a_all    = [actions_list]
        lp_all   = [logprobs_list]
        d_all    = [dones_list]

        # ── GAE on replayed trajectories ───────────────────────────── #
        for buf_idx, traj_rep in replayed_with_idx:
            s_rep            = traj_rep['states']
            V_rep            = self.policy.get_value(s_rep).tolist()
            adv_rep, ret_rep = self._compute_gae(
                traj_rep['rewards'], V_rep, traj_rep['dones']
            )
            adv_list.append(adv_rep)
            ret_list.append(ret_rep)
            s_all.append(s_rep)
            a_all.append(traj_rep['actions'])
            lp_all.append(traj_rep['logprobs'])
            d_all.append(traj_rep['dones'])
            self.exp_buffer.decay_priority(buf_idx, self.lambda_decay)

        # ── Concat and normalise advantages ───────────────────────── #
        advantages_cat = T.cat(adv_list, dim=0)
        returns_cat    = T.cat(ret_list, dim=0)
        advantages_cat = (advantages_cat - advantages_cat.mean()) / \
                         (advantages_cat.std() + 1e-8)

        states_all_np = np.vstack(s_all)
        actions_flat  = [a  for sub in a_all  for a  in sub]
        lp_old_flat   = [lp for sub in lp_all for lp in sub]
        dones_flat    = [d  for sub in d_all  for d  in sub]

        states_all_t  = T.tensor(states_all_np, dtype=T.float).to(device)
        actions_all_t = T.tensor(actions_flat,  dtype=T.long).to(device)
        lp_old_all_t  = T.tensor(lp_old_flat,   dtype=T.float).to(device)

        N              = states_all_t.shape[0]
        ppo_batch_size = 32

        # ── PPO K-epoch mini-batch ─────────────────────────────────── #
        for _ in range(self.K_epochs):
            perm = np.random.permutation(N)
            for start in range(0, N, ppo_batch_size):
                idx       = perm[start : start + ppo_batch_size]
                b_states  = states_all_t[idx]
                b_actions = actions_all_t[idx]
                b_adv     = advantages_cat[idx]
                b_ret     = returns_cat[idx]
                b_lp_old  = lp_old_all_t[idx]

                logprobs, values, entropy = self.policy.evaluate(b_states, b_actions)
                ratios = T.exp(logprobs - b_lp_old.detach())

                decay_epsilon = linear_decay_eps(self.timestep)
                decay_beta    = linear_decay_beta(self.timestep)

                surr1 = ratios * b_adv
                surr2 = T.clamp(ratios, 1 - decay_epsilon,
                                1 + decay_epsilon) * b_adv

                clip_loss = -T.min(surr1, surr2).mean()
                vf_loss   = F.mse_loss(values, b_ret.detach())
                ent_loss  = -(decay_beta * entropy).mean()

                loss = clip_loss + self.vf_coef * vf_loss + ent_loss

                self.optimizer_policy.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer_policy.step()
                linear_decay_lr(self.optimizer_policy, self.timestep)

        self.policy_old.load_state_dict(self.policy.state_dict())

    # ─── Save / Load ───────────────────────────────────────────────── #
    def save_models(self, episode):
        self.policy.save_checkpoint(
            os.path.join(self.ckpt_dir, f'policy_{episode}.pth'))

        buffer_path = os.path.join(self.ckpt_dir, f'replay_buffer_{episode}.pkl')
        with open(buffer_path, 'wb') as f:
            pickle.dump({'buffer': self.exp_buffer, 'timestep': self.timestep}, f)

        print(f'Saved models and buffer at episode {episode}')

    def load_models(self, episode):
        self.policy.load_checkpoint(
            os.path.join(self.ckpt_dir, f'policy_{episode}.pth'))
        self.policy_old.load_state_dict(self.policy.state_dict())

        buffer_path = os.path.join(self.ckpt_dir, f'replay_buffer_{episode}.pkl')
        if not os.path.exists(buffer_path):   # checkpoints written before the file was renamed
            buffer_path = os.path.join(self.ckpt_dir, f'baper_buffer_{episode}.pkl')
        if os.path.exists(buffer_path):
            with open(buffer_path, 'rb') as f:
                data = pickle.load(f)
            if isinstance(data, dict):
                self.exp_buffer = data['buffer']
                self.timestep   = data.get('timestep', 0)
            else:
                self.exp_buffer = data
            print(f'Loaded models and buffer '
                  f'(size: {len(self.exp_buffer)}, timestep={self.timestep}) '
                  f'from episode {episode}')
        else:
            print(f'Loaded models from episode {episode} (no buffer file, starting fresh)')
