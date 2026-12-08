"""
behavior_checker.py – Behavior preservation checker cho FORGE.

Two modes:
  1. MockBehaviorChecker  – returns b = 1.0 (default, for quick dev/test)
  2. CuckooBehaviorChecker – real multi-VM Cuckoo Sandbox

Behavior score  b ∈ [0, 1]:
  b = 1.0 → behavior fully preserved
  b = 0.0 → behavior destroyed
"""

import os
import time
import json
import logging
import tempfile
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────── #
#  Mock Behavior Checker (used when Cuckoo is not available)              #
# ─────────────────────────────────────────────────────────────────────── #
class MockBehaviorChecker:
    """
    Placeholder cho Cuckoo Sandbox.
    Always returns default_score (by default b = 1.0 = behavior preserved).
    """

    def __init__(self, default_score: float = 1.0):
        self.default_score = default_score

    def check(self, original_bytez: bytes, modified_bytez: bytes) -> float:
        return self.default_score


# ─────────────────────────────────────────────────────────────────────── #
#  Cuckoo Sandbox Interface (multi-VM, parallel)                          #
# ─────────────────────────────────────────────────────────────────────── #
class CuckooSandboxInterface:
    """
    Interface to several Cuckoo Sandbox hosts.
    Each VM receives one task → 10 VMs = 5 original + 5 modified runs in parallel.
    """

    def __init__(self, cuckoo_hosts: List[str], api_tokens: Dict[str, str]):
        try:
            import requests as _req
            self._requests = _req
        except ImportError:
            raise ImportError("`requests` is required: pip install requests")

        self.hosts = cuckoo_hosts
        self.api_tokens = api_tokens
        self.logger = logging.getLogger(__name__)

    def _get_token(self, host: str) -> str:
        return self.api_tokens.get(host, self.api_tokens.get("default", ""))

    def _submit(self, fname: str, host: str) -> Dict[str, Any]:
        """Submit a sample to one Cuckoo host, single attempt."""
        url = f"http://{host}/tasks/create/file"
        token = self._get_token(host)

        try:
            with open(fname, "rb") as f:
                content = f.read()
            basename = os.path.basename(fname)
        except Exception as e:
            self.logger.error(f"Cannot read {fname}: {e}")
            return {}

        try:
            header = {"Authorization": f"Bearer {token}"}
            files = {"file": (basename, content)}
            r = self._requests.post(url, data={"timeout": "60"},
                                    files=files, headers=header, timeout=60)
            if r.status_code == 200:
                return r.json()
            else:
                self.logger.warning(f"{host} returned {r.status_code}")
                return {}
        except Exception as e:
            self.logger.error(f"Submit to {host} failed: {e}")
            return {}

    def _wait_and_get_report(self, fname_host: str) -> Dict[str, Any]:
        """Submit → wait → download the report from one host."""
        fname, host = fname_host.split("||")
        token = self._get_token(host)

        resp = self._submit(fname, host)
        if not resp or "task_id" not in resp:
            return {"error": "submission_failed", "host": host}

        taskid = resp["task_id"]
        start = time.time()

        # Poll status (at most 20 minutes)
        while True:
            if time.time() - start > 1200:
                return {"error": "timeout", "host": host}
            try:
                header = {"Authorization": f"Bearer {token}"}
                r = self._requests.get(f"http://{host}/tasks/view/{taskid}",
                                       headers=header, timeout=10)
                if r.status_code == 200:
                    st = r.json().get("task", {}).get("status", "")
                    if st == "reported":
                        break
                    if "fail" in st.lower() or "error" in st.lower():
                        return {"error": "analysis_failed", "host": host}
            except Exception:
                pass
            time.sleep(10)

        # Download report
        try:
            header = {"Authorization": f"Bearer {token}", "Connection": "close"}
            r = self._requests.get(f"http://{host}/tasks/report/{taskid}",
                                   headers=header, timeout=120, stream=True)
            if r.status_code != 200:
                return {"error": "report_failed", "host": host}

            report = r.json()

            # Check for execution errors
            if "debug" in report and "errors" in report["debug"]:
                errors = report["debug"]["errors"]
                if any("Unable to execute" in str(e) for e in errors):
                    return {"error": "execution_failed", "host": host}

            return report
        except Exception as e:
            return {"error": f"report_download_failed: {e}", "host": host}

    def analyze_both_parallel(
        self, original_file: str, modified_file: str,
        num_orig_runs: int = 5, num_mod_runs: int = 5,
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Run original + modified in parallel on several VMs.
        If a VM has a connection error → fall back to vm1, no retry.
        """
        from multiprocessing.pool import ThreadPool

        vm1 = self.hosts[-1]
        other_vms = self.hosts[:-1]

        def run_with_fallback(fname, host):
            """Run on host; if it fails, fall back to vm1."""
            report = self._wait_and_get_report(fname + "||" + host)
            if "error" in report and host != vm1:
                self.logger.warning(f"{host} failed – fallback to vm1")
                report = self._wait_and_get_report(fname + "||" + vm1)
            return report

        orig_tasks = [(original_file, other_vms[i % len(other_vms)]) for i in range(num_orig_runs)]
        mod_tasks  = [(modified_file,  other_vms[(num_orig_runs + i) % len(other_vms)]) for i in range(num_mod_runs - 1)]
        mod_tasks.append((modified_file, vm1))

        def wrapper(idx_arg):
            idx, (fname, host) = idx_arg
            time.sleep(idx * 1.0)
            return run_with_fallback(fname, host)

        all_tasks = orig_tasks + mod_tasks
        with ThreadPool(processes=len(all_tasks)) as pool:
            reports = pool.map(wrapper, list(enumerate(all_tasks)))

        orig_reports = reports[:num_orig_runs]
        mod_reports  = reports[num_orig_runs:]
        return orig_reports, mod_reports


# ─────────────────────────────────────────────────────────────────────── #
#  API Stats Comparator (Jensen-Shannon + CLES)                           #
# ─────────────────────────────────────────────────────────────────────── #
class APIStatsComparator:
    """Compare the API call distributions of original and modified."""

    def __init__(self, orig_api_counts: List[Dict[str, int]],
                 mod_api_counts: List[Dict[str, int]]):
        """
        orig_api_counts: list of {api_name: call_count}, one per run
        mod_api_counts : same for the modified sample
        """
        self.orig_counts = orig_api_counts
        self.mod_counts = mod_api_counts

        # API universe
        all_apis = set()
        for d in orig_api_counts + mod_api_counts:
            all_apis.update(d.keys())
        self.all_apis = sorted(all_apis)

        self.orig_vecs = self._to_vectors(orig_api_counts)
        self.mod_vecs = self._to_vectors(mod_api_counts)

    def _to_vectors(self, counts_list):
        vecs = []
        for counts in counts_list:
            vec = np.array([counts.get(api, 0) for api in self.all_apis], dtype=float)
            vecs.append(vec)
        return vecs

    @staticmethod
    def _jsd(a, b):
        """Jensen-Shannon distance between two vectors (normalized first)."""
        from scipy.spatial.distance import jensenshannon
        sa, sb = a.sum(), b.sum()
        if sa == 0 and sb == 0:
            return 0.0
        if sa == 0 or sb == 0:
            return 1.0
        return jensenshannon(a / sa, b / sb)

    def _pairwise_jsd(self, vecs):
        import itertools
        return [self._jsd(a, b) for a, b in itertools.combinations(vecs, 2)]

    def _cross_jsd(self, vecs1, vecs2):
        return [self._jsd(a, b) for a in vecs1 for b in vecs2]

    @staticmethod
    def _cles(within_vals, between_vals):
        """Common Language Effect Size: P(between > within)."""
        within_vals = np.asarray(within_vals)
        between_vals = np.asarray(between_vals)
        gt = sum(np.sum(a > within_vals) for a in between_vals)
        eq = sum(np.sum(a == within_vals) for a in between_vals)
        total = len(within_vals) * len(between_vals)
        if total == 0:
            return 0.5
        return (gt + 0.5 * eq) / total

    def compute_similarity(self) -> float:
        """
        Return the similarity score in [0, 1].
        1.0 = identical behavior, 0.0 = completely different.
        """
        if not self.orig_vecs or not self.mod_vecs:
            return 0.0

        within_orig = self._pairwise_jsd(self.orig_vecs)
        within_mod = self._pairwise_jsd(self.mod_vecs)
        within_all = within_orig + within_mod

        between = self._cross_jsd(self.orig_vecs, self.mod_vecs)

        if not within_all or not between:
            return 0.0

        cles = self._cles(np.array(within_all), np.array(between))
        similarity = 1.0 - 2.0 * abs(cles - 0.5)
        return float(similarity)


# ─────────────────────────────────────────────────────────────────────── #
#  Cuckoo Behavior Checker (full pipeline)                                #
# ─────────────────────────────────────────────────────────────────────── #
class CuckooBehaviorChecker:
    """
    Full behavior checker using Cuckoo Sandbox.
    Pipeline: submit → analyze → extract API stats → JSD + CLES → similarity score.
    """

    def __init__(self, config_path: str = None):
        """
        Args:
            config_path: path to a YAML config with cuckoo_hosts and api_tokens.
                         If None, configs/cuckoo.yaml is used.
        """
        try:
            import yaml
        except ImportError:
            raise ImportError("`pyyaml` is required: pip install pyyaml")

        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "configs", "cuckoo.yaml"
            )

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config not found: {config_path}")

        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f).get("behavior_checker", {})

        hosts = cfg.get("cuckoo_hosts", [])
        tokens = cfg.get("cuckoo_api_tokens", {})

        if not hosts:
            raise ValueError("No cuckoo_hosts in config")

        self.cuckoo = CuckooSandboxInterface(hosts, tokens)

    def _extract_api_counts(self, report: Dict) -> Dict[str, int]:
        """Extract API call counts from one Cuckoo report."""
        behavior = report.get("behavior", {})
        apistats = behavior.get("apistats", {})

        merged = {}
        for pid_stats in apistats.values():
            if isinstance(pid_stats, dict):
                for api, count in pid_stats.items():
                    merged[api] = merged.get(api, 0) + count
        return merged

    def check(self, original_bytez: bytes, modified_bytez: bytes) -> float:
        """
        Run the Cuckoo analysis for original and modified (5 runs each).
        Return the behavior score b in [0, 1].
        """
        orig_fd, orig_path = tempfile.mkstemp(suffix=".exe", prefix="bc_orig_")
        mod_fd,  mod_path  = tempfile.mkstemp(suffix=".exe", prefix="bc_mod_")
        os.write(orig_fd, original_bytez); os.close(orig_fd)
        os.write(mod_fd,  modified_bytez); os.close(mod_fd)
        try:
            orig_reports, mod_reports = self.cuckoo.analyze_both_parallel(
                orig_path, mod_path
            )

            # Drop failed runs
            orig_valid = [r for r in orig_reports if "error" not in r]
            mod_valid = [r for r in mod_reports if "error" not in r]

            if not orig_valid:
                logger.warning("No valid original reports – assuming preserved")
                return 1.0

            if not mod_valid:
                logger.warning("No valid modified reports – behavior broken")
                return 0.0

            # Extract API stats
            orig_api = [self._extract_api_counts(r) for r in orig_valid]
            mod_api = [self._extract_api_counts(r) for r in mod_valid]

            # If the original makes no API calls → skip, assume preserved
            if all(len(d) == 0 for d in orig_api):
                return 1.0

            comparator = APIStatsComparator(orig_api, mod_api)
            similarity = comparator.compute_similarity()
            return similarity

        except Exception as e:
            logger.error(f"Behavior check failed: {e}")
            return 0.0

        finally:
            for p in [orig_path, mod_path]:
                if os.path.exists(p):
                    os.remove(p)
