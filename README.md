# FORGE

Code for *FORGE: Functionality-aware Reinforcement Learning with Guided Experience Replay for Malware Evasion*.

FORGE is a PPO agent that modifies Windows PE malware to change the prediction of a 20-class
malware category classifier. A sandbox-based behavior score `b` enters the reward and the
priority of a trajectory replay buffer, and a Thompson-sampling bandit picks the sub-variant of
each modification.

> This repository contains code that modifies live malware. Run it only inside an isolated
> analysis environment.

## Layout

```
train.py, test.py          train / test the full method
ppo.py                     actor-critic network, PPO update, guided experience replay buffer
env_multiclass.py          environment: detector queries, reward, Beta bandit over sub-variants
behavior_checker.py        behavior score b (5 + 5 Cuckoo runs, Jensen-Shannon distance, CLES)
EMBER_features.py          EMBER feature extractor (2,568-dimensional state)
actions/                   the 15 PE modifications and their resources (benign files, strings, UPX)
ablations/                 PPO base, Without ER, Without TS (train and test scripts)
configs/                   example Cuckoo configuration
```

## Setup

```
pip install -r requirements.txt
cp configs/cuckoo.example.yaml configs/cuckoo.yaml    # then edit hosts and tokens
```

You also need

* a LightGBM multiclass model saved as text (`--model_path`), trained on EMBER feature vectors;
* a directory of raw PE samples for training and one for testing (`--samples_dir`), one file per
  sample, named by its SHA-256;
* Cuckoo Sandbox instances reachable over their REST API, for the behavior score.

Benign content inserted by the modifications is read from `actions/trusted_benign/` and
`actions/good_strings/`. The UPX modifications call `actions/upx` (Linux) and need a UPX binary
at that path or on `PATH`; `actions/upx.exe` is the Windows build.

All scripts are run from the repository root.

## Pretrained models

The frozen final models used for the paper are attached to the
[v1.0 release](https://github.com/qub1tt/FORGE/releases/tag/v1.0):

* `lgbm.txt` — the target 20-class LightGBM classifier (native text), pass as `--model_path`;
* `checkpoints.zip` — the FORGE and ablation policy checkpoints, replay buffers and bandit
  posteriors. Unzip into `./checkpoints/` and point `--ckpt_episode` at the episode you want.

```
curl -L -o lgbm.txt        https://github.com/qub1tt/FORGE/releases/download/v1.0/lgbm.txt
curl -L -o checkpoints.zip https://github.com/qub1tt/FORGE/releases/download/v1.0/checkpoints.zip
unzip checkpoints.zip
```

No malware samples are distributed; bring your own PE dataset for `--samples_dir`.

## Training and testing

```
# FORGE
python train.py --model_path lgbm.txt --samples_dir ./splits/agents --use_cuckoo --cuckoo_config configs/cuckoo.yaml
python test.py  --model_path lgbm.txt --samples_dir ./splits/test --ckpt_episode 1100

# Ablations
python ablations/train_ablation_base.py --model_path lgbm.txt --samples_dir ./splits/agents --use_cuckoo
python ablations/train_without_er.py    --model_path lgbm.txt --samples_dir ./splits/agents --use_cuckoo
python ablations/train_without_ts.py    --model_path lgbm.txt --samples_dir ./splits/agents --use_cuckoo
python ablations/test_ablation_base.py  --model_path lgbm.txt --samples_dir ./splits/test --ckpt_episode <N>
```

Without `--use_cuckoo` the environment uses a mock checker that returns `b = 1`, which is
useful for a dry run but is not the method of the paper.

Checkpoints go to `./checkpoints/<variant>/` every 100 episodes (policy, replay buffer, bandit
posteriors). Testing writes one line per sample to `test_results*.txt`:

```
<sha256> | evaded=True orig=2 pred=10 drop=0.327 evade_path=... | ['add_section_strings', ...]
```

At test time the policy takes the most probable modification at each step, and the bandit
posteriors loaded from the checkpoint keep being updated.

## Hyperparameters

Defaults in the code match the paper: 1,100 training episodes, budget 50, update every 64
steps, 4 epochs, mini-batch 32, discount 0.99, GAE 0.95, clip 0.2 -> 0.1, learning rate
3e-4 -> 1e-5 and entropy coefficient 1e-2 -> 1e-5 (all three decayed linearly over the first
10,000 steps), value-loss coefficient 0.5, gradient clipping 0.5, two hidden layers of 256 units
with Tanh, replay buffer of 512 trajectories, priority `0.7 b + 0.3 max(dp, 0)`, Poisson replay
rate 0.5, priority decay 0.9, priority floor 1e-6, bandit dead zone 1e-3.
