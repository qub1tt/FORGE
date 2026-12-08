"""
env_multiclass.py – Multiclass Malware Evasion Environment cho FORGE.

  - 15 actions, Beta Thompson Sampling sub-variant selection (like PSP-Mal)
  - 2568-dim state from EMBER_features.py
  - Policy reward: p_before - p_after (intermediate/timeout), 10·b (evasion)
  - self.arms: {action_name: BernoulliExperiment} — persist across ALL episodes
  - Arm update (PSP-Mal): every step, reward = max(sign(step_reward), 0),
    skipping steps with |reward| <= 0.001
  - Not registered through gym.make – instantiated directly
"""

import hashlib
import os
import pickle
import random
import logging
import warnings
from collections import OrderedDict

warnings.filterwarnings("ignore", message=".*Can't read the padding.*")
warnings.filterwarnings("ignore", module="pefile")

import numpy as np
import pefile
pefile.fast_load = True

from EMBER_features import PEFeatureExtractor
from actions.action import modify_sample, ALL_ACTIONS
from behavior_checker import MockBehaviorChecker, CuckooBehaviorChecker
from thompson_sampling.bernoulli import BernoulliExperiment
from actions.action import COMMON_SECTION_NAMES, COMMON_IMPORTS

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────── #
#  Constants                                                               #
# ─────────────────────────────────────────────────────────────────────── #
ACTION_LOOKUP = {i: act for i, act in enumerate(ALL_ACTIONS)}
NUM_ACTIONS = len(ALL_ACTIONS)     # 15
STATE_DIM = 2568


# ─────────────────────────────────────────────────────────────────────── #
#  Multiclass Model Wrapper                                                #
# ─────────────────────────────────────────────────────────────────────── #
class MulticlassModel:
    """Wrapper cho LightGBM multiclass detector (20 classes)."""

    def __init__(self, model_path: str, num_classes: int = 20):
        import lightgbm as lgb
        self.model = lgb.Booster(model_file=model_path)
        self.num_classes = num_classes
        self.extractor = PEFeatureExtractor()

    def extract(self, bytez: bytes) -> np.ndarray:
        return np.array(self.extractor.feature_vector(bytez), dtype=np.float32)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        proba = self.model.predict([features])
        return proba[0]

    def predict_class(self, features: np.ndarray) -> int:
        return int(np.argmax(self.predict_proba(features)))


# ─────────────────────────────────────────────────────────────────────── #
#  Environment                                                             #
# ─────────────────────────────────────────────────────────────────────── #
class MulticlassEnv:
    """
    Gym-like environment cho FORGE multiclass evasion.

    Parameters
    ----------
    sha256list      : list[str]
    samples_dir     : str
    model_path      : str
    class_labels    : dict | None
    maxturns        : int
    random_sample   : bool
    output_path     : str
    use_cuckoo      : bool
    cuckoo_config   : str | None
    """

    def __init__(
        self,
        sha256list: list,
        samples_dir: str,
        model_path: str,
        class_labels: dict = None,
        maxturns: int = 50,
        random_sample: bool = True,
        output_path: str = 'data/evaded/multiclass',
        use_cuckoo: bool = False,
        cuckoo_config: str = None,
        use_ts: bool = True,
    ):
        self.use_ts = use_ts
        self.available_sha256 = sha256list
        self.samples_dir = samples_dir
        self.class_labels = class_labels
        self.maxturns = maxturns
        self.random_sample = random_sample
        self.sample_iteration_index = 0

        if output_path is not None:
            os.makedirs(output_path, exist_ok=True)
        self.output_path = output_path

        self.model = MulticlassModel(model_path)

        if use_cuckoo:
            self.behavior_checker = CuckooBehaviorChecker(config_path=cuckoo_config)
        else:
            self.behavior_checker = MockBehaviorChecker(default_score=1.0)

        self.action_dim = NUM_ACTIONS
        self.state_dim = STATE_DIM

        # ── Beta Thompson Sampling arms (PSP-Mal pattern) ──────────── #
        # BernoulliExperiment per action, shared across ALL episodes.
        # choose_arm() picks sub-variant; add_rewards() updates every step.
        self.arms = {
            'modify_machine_type':            BernoulliExperiment(arms=4),
            'remove_debug':                   BernoulliExperiment(arms=1),
            'modify_optional_header':         BernoulliExperiment(arms=6),
            'modify_timestamp':               BernoulliExperiment(arms=5),
            'rename_section':                 BernoulliExperiment(arms=len(COMMON_SECTION_NAMES)),
            'break_optional_header_checksum': BernoulliExperiment(arms=1),
            'add_imports':                    BernoulliExperiment(arms=len(COMMON_IMPORTS)),
            'append_benign_data_overlay':     BernoulliExperiment(arms=50),
            'add_section_benign_data':        BernoulliExperiment(arms=50),
            'add_bytes_to_section_cave':      BernoulliExperiment(arms=50),
            'append_benign_binary_overlay':   BernoulliExperiment(arms=50),
            'pert_rich_header':               BernoulliExperiment(arms=12),
            'add_section_strings':            BernoulliExperiment(arms=50),
            'upx_pack':                       BernoulliExperiment(arms=1),
            'upx_unpack':                     BernoulliExperiment(arms=1),
        }

        self.history = OrderedDict()

        self.sha256 = None
        self.bytez = None
        self.bytez_original = None
        self.turns = 0
        self.original_class = None
        self.initial_features = None
        self.initial_confidence = None
        self.current_features = None
        self.current_proba = None

    # ──────────────────────────────────────────────────────────────── #
    #  Reset                                                            #
    # ──────────────────────────────────────────────────────────────── #
    def reset(self):
        """Returns: state np.ndarray (2568,)"""
        self.turns = 0

        while True:
            if self.random_sample:
                self.sha256 = random.choice(self.available_sha256)
            else:
                self.sha256 = self.available_sha256[
                    self.sample_iteration_index % len(self.available_sha256)
                ]
                self.sample_iteration_index += 1

            filepath = os.path.join(self.samples_dir, self.sha256)
            try:
                with open(filepath, 'rb') as f:
                    self.bytez = f.read()
                self.bytez_original = self.bytez
                self.initial_features = self.model.extract(self.bytez)
                self.current_features = self.initial_features.copy()
                self.current_proba = self.model.predict_proba(self.current_features)
                break
            except Exception as e:
                logger.warning(f"Skip corrupted sample {self.sha256}: {e}")
                continue

        if self.class_labels and self.sha256 in self.class_labels:
            self.original_class = int(self.class_labels[self.sha256])
        else:
            self.original_class = int(np.argmax(self.current_proba))

        self.initial_confidence = float(self.current_proba[self.original_class])

        self.history[self.sha256] = {
            'actions': [],
            'misclassified': False,
            'original_class': self.original_class,
            'current_class': self.original_class,
        }

        print(
            f"Sample: {self.sha256} | "
            f"Class: {self.original_class} | "
            f"Conf: {self.initial_confidence:.4f}"
        )

        return self.current_features

    # ──────────────────────────────────────────────────────────────── #
    #  Step                                                              #
    # ──────────────────────────────────────────────────────────────── #
    def step(self, action_idx: int):
        """
        Returns: (next_state, reward, done, info)
        """
        self.turns += 1
        action_name = ACTION_LOOKUP[action_idx]
        self.history[self.sha256]['actions'].append(action_name)

        # ── Confidence BEFORE action (dense policy reward) ───────────── #
        p_before = float(self.current_proba[self.original_class])

        # ── Apply PE modification with Beta TS arm (PSP-Mal pattern) ── #
        # arm selects sub-variant via Thompson sampling;
        # arm_idx returned so we can update bandit after observing reward.
        arm = self.arms[action_name] if self.use_ts else None
        self.bytez, arm_idx = modify_sample(self.bytez, action_name, arm=arm)

        self.current_features = self.model.extract(self.bytez)
        self.current_proba = self.model.predict_proba(self.current_features)

        current_class = int(np.argmax(self.current_proba))
        current_confidence = float(self.current_proba[self.original_class])

        evaded = (current_class != self.original_class)

        behavior_score = 0.0

        step_reward = float(p_before - current_confidence)

        if evaded:
            behavior_score = self.behavior_checker.check(
                self.bytez_original, self.bytez
            )
            reward = 10.0 * behavior_score
            done = True
            if self.output_path is not None:
                self._save_evaded_file()

        elif self.turns >= self.maxturns:
            reward = step_reward
            done = True

        else:
            reward = step_reward
            done = False

        # ── Update Beta TS arm (PSP-Mal pattern) ─────────────────────── #
        # As in PSP multiclass_gym.py: arm reward = 1 if the step reward > 0
        # (confidence drops or evasion), 0 if < 0; steps that barely
        # change anything (|reward| <= 0.001) are skipped.
        if self.use_ts and isinstance(arm_idx, int) and abs(reward) > 0.001:
            arm_info = [{"label": f"option{arm_idx + 1}",
                         "reward": max(np.sign(reward), 0)}]
            self.arms[action_name].add_rewards(arm_info)

        self.history[self.sha256]['current_class'] = current_class
        if done:
            self.history[self.sha256]['misclassified'] = evaded
            self.history[self.sha256]['reward'] = reward

        info = {
            'evaded': evaded,
            'behavior_score': behavior_score,
            'original_class': self.original_class,
            'current_class': current_class,
            'confidence': current_confidence,
            'confidence_drop': self.initial_confidence - current_confidence,
            'history': self.history[self.sha256],
        }

        return self.current_features, reward, done, info

    # ──────────────────────────────────────────────────────────────── #
    #  Helpers                                                          #
    # ──────────────────────────────────────────────────────────────── #
    def _save_evaded_file(self):
        m = hashlib.sha256()
        m.update(self.bytez)
        sha256_new = m.hexdigest()

        class_dir = os.path.join(self.output_path, f"class_{self.original_class}")
        os.makedirs(class_dir, exist_ok=True)
        evade_path = os.path.join(class_dir, sha256_new)

        with open(evade_path, 'wb') as f:
            f.write(self.bytez)

        try:
            pefile.PE(evade_path)
            self.history[self.sha256]['evade_path'] = evade_path
        except Exception:
            print("  pefile parse fail – evaded file may be corrupt")
            self.history[self.sha256]['misclassified'] = False

    # ──────────────────────────────────────────────────────────────── #
    #  Beta TS arm persistence                                          #
    # ──────────────────────────────────────────────────────────────── #
    def save_arms(self, path: str):
        """
        Save all of self.arms (dict of BernoulliExperiment) to a pickle file.
        Called together with agent.save_models() every 100 episodes.
        """
        with open(path, 'wb') as f:
            pickle.dump(self.arms, f)
        print(f'Saved arms → {path}')

    def load_arms(self, path: str):
        """
        Reload self.arms from a pickle file when resuming training.
        If the file does not exist, keep self.arms as is (fresh initialization).
        """
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.arms = pickle.load(f)
            print(f'Loaded arms ← {path}')
        else:
            print(f'Arms file not found ({path}), starting fresh.')
