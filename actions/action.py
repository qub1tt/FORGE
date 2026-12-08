"""
PE Actions for FORGE — Thompson-sampling sub-variant selection.

15 actions:
  - 10 taken from PSP-Mal
  - 5 added: append_benign_binary_overlay, pert_rich_header, add_section_strings, upx_pack, upx_unpack

Each action method takes `arm` (a bandit or None):
  - If arm is a bandit → it picks the sub-variant
  - If arm is None     → random (backward-compatible)

Returns (bytez, arm_idx: int), like PSP-Mal returns (bytez, "optionN"),
so the env can update the bandit with arm_idx after each step.
"""

import array
import json
import os
import random
import re
import string
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from os import listdir
from os.path import isfile, join

import lief
import pefile

module_path = os.path.split(os.path.abspath(sys.modules[__name__].__file__))[0]

# ─── Data files ─────────────────────────────────────────────────────── #

COMMON_SECTION_NAMES = (
    open(os.path.join(module_path, "section_names.txt"))
    .read().rstrip().split("\n")
)

ALL_SECTION_NAMES = (
    open(os.path.join(module_path, "all_section_names.txt"))
    .read().rstrip().split("\n")
)

COMMON_IMPORTS = json.load(
    open(os.path.join(module_path, "small_dll_imports.json"))
)

BENIGN_PATH = os.path.join(module_path, "trusted_benign")
GOOD_STRINGS_PATH = os.path.join(module_path, "good_strings")

# ─── Utilities ──────────────────────────────────────────────────────── #

@contextmanager
def temp_file_from_bytes(fbytes):
    """Create temporary file from bytes."""
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(fbytes)
        tmp_path = tmp.name
    try:
        yield tmp_path
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass


def _arm_choice(arm, n: int) -> int:
    """
    Pick sub-variant index.
    - GaussianArmTS / BetaArmTS: arm.sample(n)
    - BernoulliExperiment (PSP-Mal style): arm.choose_arm()
    - None: uniform random (backward-compatible)
    Returns int in [0, n-1].
    """
    if arm is not None and hasattr(arm, 'sample'):
        return arm.sample(n)
    if arm is not None and hasattr(arm, 'choose_arm'):
        result = str(arm.choose_arm())
        digits = ''.join(filter(str.isdigit, result))
        idx = int(digits) - 1 if digits else 0   # option1..optionN → 0..N-1
        return max(0, min(idx, n - 1))
    return random.randint(0, max(n - 1, 0))


# ─── ModifyBinary ───────────────────────────────────────────────────── #

class ModifyBinary:
    def __init__(self, bytez):
        self.bytez = bytez

    # ── helpers ─────────────────────────────────────────────────────── #

    def _binary_to_bytez(self, binary, imports=False):
        builder = lief.PE.Builder(binary)
        builder.build_imports(imports)
        builder.build()
        self.bytez = array.array("B", builder.get_build()).tobytes()
        return self.bytez

    def _get_benign_files(self):
        return sorted([
            join(BENIGN_PATH, f)
            for f in listdir(BENIGN_PATH)
            if (f != ".gitkeep") and isfile(join(BENIGN_PATH, f))
        ])

    def _select_benign_with_text(self, arm=None):
        """
        Pick a benign file that has a .text section, by the bandit or at random.

        Returns (select_file, arm_idx), like PSP-Mal returns (file, choice_arm).
        arm_idx is an int in [0, len(benign_list)-1].
        """
        benign_list = self._get_benign_files()
        if not benign_list:
            return None, 0

        choice = _arm_choice(arm, len(benign_list))
        select_file = benign_list[choice]

        # Verify .text section exists; fallback to random scan if not
        try:
            pe = pefile.PE(select_file)
            has_text = any(b'text' == s.Name[1:5] for s in pe.sections)
            if not has_text:
                random.shuffle(benign_list)
                for f in benign_list:
                    try:
                        pe2 = pefile.PE(f)
                        if any(b'text' == s.Name[1:5] for s in pe2.sections):
                            select_file = f
                            break
                    except Exception:
                        continue
        except Exception:
            pass

        return select_file, choice

    def _select_good_strings(self, arm=None):
        files = sorted([
            join(GOOD_STRINGS_PATH, f)
            for f in listdir(GOOD_STRINGS_PATH)
            if (f != ".gitkeep") and isfile(join(GOOD_STRINGS_PATH, f))
        ])
        choice = _arm_choice(arm, len(files))
        with open(files[choice], encoding="ascii", errors="ignore") as f:
            return f.read(), choice

    def _search_cave(self, name, body, file_offset, vaddr, cave_size=128, _bytes=b"\x00"):
        found_caves = []
        null_count = 0
        size = len(body)
        for offset in range(size):
            byte = body[offset]
            check = False
            if byte in _bytes:
                null_count += 1
            else:
                check = True
            if offset == size - 1:
                check = True
                offset += 1
            if check:
                if null_count >= cave_size:
                    cave_start = file_offset + offset - null_count
                    cave_end = file_offset + offset
                    found_caves.append([cave_start, cave_end, null_count])
                null_count = 0
        return found_caves

    # ═══════════════════════════════════════════════════════════════════ #
    #  10 PSP-Mal actions — same interface as PSP modifier.py but        #
    #  arm is GaussianArmTS instead of BernoulliExperiment.              #
    #  Returns (bytez, arm_idx: int) instead of (bytez, "optionN").      #
    # ═══════════════════════════════════════════════════════════════════ #

    def rename_section(self, arm=None):
        """Rename a random section. Sub-variant = which name to use."""
        binary = lief.PE.parse(list(self.bytez))
        if binary is None:
            return self.bytez, 0
        choice = _arm_choice(arm, len(COMMON_SECTION_NAMES))
        targeted_section = random.choice(binary.sections)
        targeted_section.name = COMMON_SECTION_NAMES[choice][:5]
        self.bytez = self._binary_to_bytez(binary)
        return self.bytez, choice

    def modify_machine_type(self, arm=None):
        """Modify PE machine type. Sub-variant = which machine type."""
        candidate = [
            lief.PE.MACHINE_TYPES.AMD64,
            lief.PE.MACHINE_TYPES.IA64,
            lief.PE.MACHINE_TYPES.ARM64,
            lief.PE.MACHINE_TYPES.POWERPC,
        ]
        binary = lief.PE.parse(list(self.bytez))
        choice = _arm_choice(arm, len(candidate))
        if binary is None:
            return self.bytez, choice
        binary.header.machine = candidate[choice]
        self.bytez = self._binary_to_bytez(binary)
        return self.bytez, choice

    def modify_timestamp(self, arm=None):
        """Modify PE timestamp. Sub-variant = which timestamp value."""
        candidate = [0, 868967292, 993636360, 587902357, 872078556]
        binary = lief.PE.parse(list(self.bytez))
        choice = _arm_choice(arm, len(candidate))
        if binary is None:
            return self.bytez, choice
        binary.header.time_date_stamps = candidate[choice]
        self.bytez = self._binary_to_bytez(binary)
        return self.bytez, choice

    def modify_optional_header(self, arm=None):
        """Modify optional header version fields. Sub-variant = which field."""
        oh_candidates = {
            "major_linker_version": [2, 6, 7, 9, 11, 14],
            "minor_linker_version": [0, 16, 20, 22, 25],
            "major_operating_system_version": [4, 5, 6, 10],
            "minor_operating_system_version": [0, 1, 3],
            "major_image_version": [0, 1, 5, 6, 10],
            "minor_image_version": [0, 1, 3],
        }
        binary = lief.PE.parse(list(self.bytez))
        choice = _arm_choice(arm, len(oh_candidates))
        if binary is None:
            return self.bytez, choice
        key = list(oh_candidates.keys())[choice]
        modified_val = random.choice(oh_candidates[key])
        binary.optional_header.__setattr__(key, modified_val)
        self.bytez = self._binary_to_bytez(binary)
        return self.bytez, choice

    def add_imports(self, arm=None):
        """Add import functions. Sub-variant = which DLL library."""
        binary = lief.PE.parse(list(self.bytez))
        choice = _arm_choice(arm, len(COMMON_IMPORTS))
        if binary is None:
            return self.bytez, choice
        libname = list(COMMON_IMPORTS.keys())[choice]
        funcname = random.choice(list(COMMON_IMPORTS[libname]))
        lowerlibname = libname.lower()

        lib = None
        for im in binary.imports:
            if im.name.lower() == lowerlibname:
                lib = im
                break
        if lib is None:
            lib = binary.add_library(libname)

        names = {e.name for e in lib.entries}
        if funcname not in names:
            lib.add_entry(funcname)

        self.bytez = self._binary_to_bytez(binary, imports=True)
        return self.bytez, choice

    def append_benign_data_overlay(self, arm=None):
        """Append .text content from benign file as overlay.
        Sub-variant = which benign file."""
        select_file, arm_idx = self._select_benign_with_text(arm)
        if select_file is None:
            return self.bytez, 0
        try:
            benign_binary = lief.PE.parse(select_file)
            text_section = benign_binary.get_section(".text")
            if text_section:
                overlay = bytearray(text_section.content)
                self.bytez += overlay
        except Exception:
            pass
        return self.bytez, arm_idx

    def add_section_benign_data(self, arm=None):
        """Add new section with benign .text content.
        Sub-variant = which benign file."""
        select_file, arm_idx = self._select_benign_with_text(arm)
        binary = lief.PE.parse(list(self.bytez))
        if binary is None or select_file is None:
            return self.bytez, arm_idx
        try:
            benign_binary = lief.PE.parse(select_file)
            text_section = benign_binary.get_section(".text")
            if text_section:
                benign_content = text_section.content
                current_names = [s.name for s in binary.sections]
                available_names = list(set(ALL_SECTION_NAMES) - set(current_names))
                if not available_names:
                    available_names = [random.choice(string.ascii_lowercase)]
                section = lief.PE.Section(random.choice(available_names))
                section.content = benign_content
                binary.add_section(section, lief.PE.SECTION_TYPES.DATA)
                self.bytez = self._binary_to_bytez(binary)
        except Exception:
            pass
        return self.bytez, arm_idx

    def add_bytes_to_section_cave(self, arm=None):
        """Fill section caves with benign content.
        Sub-variant = which benign file."""
        caves = []
        binary = lief.PE.parse(list(self.bytez))
        if binary is None:
            return self.bytez, 0
        base_addr = binary.optional_header.imagebase

        for section in binary.sections:
            section_offset = section.pointerto_raw_data
            vaddr = section.virtual_address + base_addr
            body = bytearray(section.content)
            if section.sizeof_raw_data > section.virtual_size:
                body.extend(list(b"\x00" * (section.sizeof_raw_data - section.virtual_size)))
            caves.extend(self._search_cave(section.name, body, section_offset, vaddr))

        if caves:
            random_cave = random.choice(caves)
            select_file, arm_idx = self._select_benign_with_text(arm)
            if select_file is None:
                return self.bytez, 0
            try:
                benign_binary = lief.PE.parse(select_file)
                text_section = benign_binary.get_section(".text")
                if text_section:
                    add_bytes = bytearray(text_section.content)[:random_cave[-1]]
                    # Pad zero bytes if the extracted benign bytes are shorter than the cave length
                    if len(add_bytes) < random_cave[-1]:
                        add_bytes += bytearray(b"\x00" * (random_cave[-1] - len(add_bytes)))
                    self.bytez = (
                        self.bytez[:random_cave[0]]
                        + add_bytes
                        + self.bytez[random_cave[1]:]
                    )
                    return self.bytez, arm_idx
            except Exception:
                pass
        return self.bytez, 0

    def remove_debug(self, arm=None):
        """Remove debug directory. No sub-variant (arm_idx always 0)."""
        binary = lief.PE.parse(list(self.bytez))
        if binary is None:
            return self.bytez, 0
        if binary.has_debug:
            for e in binary.data_directories:
                if e.type == lief.PE.DATA_DIRECTORY.DEBUG:
                    e.rva = 0
                    e.size = 0
                    self.bytez = self._binary_to_bytez(binary)
                    return self.bytez, 0
        return self.bytez, 0

    def break_optional_header_checksum(self, arm=None):
        """Zero out checksum. No sub-variant (arm_idx always 0)."""
        binary = lief.PE.parse(list(self.bytez))
        if binary is None:
            return self.bytez, 0
        binary.optional_header.checksum = 0
        self.bytez = self._binary_to_bytez(binary)
        return self.bytez, 0

    # ═══════════════════════════════════════════════════════════════════ #
    #  5 additional actions                                               #
    # ═══════════════════════════════════════════════════════════════════ #

    def append_benign_binary_overlay(self, arm=None):
        """Append a full benign binary as an overlay to the end of self.bytez.
        Sub-variant = which trusted benign file to append (arm-guided)."""
        benign_list = self._get_benign_files()
        if not benign_list:
            return self.bytez, 0
        choice = _arm_choice(arm, len(benign_list))
        try:
            with open(benign_list[choice], 'rb') as f:
                benign_binary = f.read()
            self.bytez += benign_binary
            return self.bytez, choice
        except Exception:
            return self.bytez, choice

    def pert_rich_header(self, arm=None):
        """Perturb rich header with realistic MSVC entries.
        Sub-variant = which MSVC entry to add."""
        ENTRY_POOL = [
            (0x0001, 0x0000, 1),  # Import0        — placeholder
            (0x009e, 0x7809, 3),  # Masm1000       + VS2008 SP1  
            (0x00aa, 0x766f, 2),  # Utc1600_C      + VS2010 RTM  
            (0x00b3, 0x9d1b, 4),  # Utc1600_POGO   + VS2010 SP1 
            (0x0095, 0x7809, 1),  # Masm900        + VS2008 SP1  
            (0x009a, 0x766f, 2),  # Cvtres1000     + VS2010 RTM  
            (0x0083, 0x520d, 3),  # Utc1500_C      + VS2013 RTM  
            (0x006d, 0x3a98, 1),  # Utc1400_C      + VS2005      
            (0x00a2, 0x9d1b, 2),  # Phx1600_CVTCIL + VS2010 SP1  
            (0x0091, 0x7809, 1),  # Linker900      + VS2008 SP1  
            (0x00bd, 0x59f2, 2),  # Utc1610_CPP    + VS2015 RTM  
            (0x00c0, 0x61b9, 1),  # Utc1610_LTCG   + VS2017 RTM  
        ]
        binary = lief.PE.parse(list(self.bytez))
        choice = _arm_choice(arm, len(ENTRY_POOL))
        if binary is None:
            return self.bytez, choice
        entry_data = ENTRY_POOL[choice]
        entry = lief.PE.RichEntry()
        entry.id = entry_data[0]
        entry.build_id = entry_data[1]
        entry.count = entry_data[2]
        if binary.has_rich_header:
            binary.rich_header.add_entry(entry)
        else:
            rich_header = lief.PE.RichHeader()
            rich_header.add_entry(entry)
            binary.rich_header = rich_header
        self.bytez = self._binary_to_bytez(binary)
        return self.bytez, choice

    def add_section_strings(self, arm=None):
        """Add new section filled with ASCII strings from a benign executable.
        Sub-variant = which good_strings file to use (arm-guided)."""
        good_strings, choice = self._select_good_strings(arm)
        binary = lief.PE.parse(list(self.bytez))
        if binary is None or not good_strings:
            return self.bytez, choice
        try:
            current_section_names = [section.name for section in binary.sections]
            available_section_names = list(
                set(COMMON_SECTION_NAMES) - set(current_section_names)
            )
            if not available_section_names:
                available_section_names = [random.choice(string.ascii_lowercase)]
            section = lief.PE.Section(random.choice(available_section_names))
            section.content = [ord(c) for c in good_strings[:65536]]
            binary.add_section(section, lief.PE.SECTION_TYPES.DATA)
            self.bytez = self._binary_to_bytez(binary)
        except Exception:
            pass
        return self.bytez, choice

    def upx_pack(self, arm=None):
        """UPX packing. No sub-variant."""
        try:
            upx_exe = os.path.join(module_path, "upx")
            if not os.path.exists(upx_exe):
                upx_exe = "upx"
            with temp_file_from_bytes(self.bytez) as tmp_path:
                packed_path = tmp_path + "_packed"
                result = subprocess.run(
                    [upx_exe, "--best", "--force", "-o", packed_path, tmp_path],
                    capture_output=True, timeout=30,
                )
                if result.returncode == 0 and os.path.exists(packed_path):
                    with open(packed_path, "rb") as f:
                        self.bytez = f.read()
                    os.unlink(packed_path)
        except Exception:
            pass
        return self.bytez, 0

    def upx_unpack(self, arm=None):
        """UPX unpacking. No sub-variant."""
        try:
            upx_exe = os.path.join(module_path, "upx")
            if not os.path.exists(upx_exe):
                upx_exe = "upx"
            with temp_file_from_bytes(self.bytez) as tmp_path:
                unpacked_path = tmp_path + "_unpacked"
                result = subprocess.run(
                    [upx_exe, "-d", "--force", "-o", unpacked_path, tmp_path],
                    capture_output=True, timeout=30,
                )
                if result.returncode == 0 and os.path.exists(unpacked_path):
                    with open(unpacked_path, "rb") as f:
                        self.bytez = f.read()
                    os.unlink(unpacked_path)
        except Exception:
            pass
        return self.bytez, 0


# ═══════════════════════════════════════════════════════════════════════ #
#  Public interface                                                      #
# ═══════════════════════════════════════════════════════════════════════ #

def modify_sample(bytez, action, arm=None):
    """
    Modify PE binary using the named action.

    Parameters
    ----------
    bytez  : bytes
    action : str              – key in ACTION_TABLE
    arm    : GaussianArmTS | None
             Passed to the action method.
             GaussianArmTS: uses Thompson sampling to pick sub-variant.
             None: uniform random (backward-compatible).

    Returns
    -------
    (bytez, arm_idx) : (bytes, int)
        arm_idx is the sub-variant index chosen (0-based).
        Caller should pass arm_idx back to arm.update(arm_idx, reward)
        after observing the step reward — identical to PSP's pattern:
            bytez, arm_pull = modifier.modify_sample(bytez, action, arm)
            arm.add_rewards([{"label": arm_pull, "reward": ...}])
    """
    bytez, arm_idx = ModifyBinary(bytez).__getattribute__(action)(arm)
    return bytez, arm_idx


# ─── Action table (15 actions) ──────────────────────────────────────── #

ACTION_TABLE = {
    "modify_machine_type":              "modify_machine_type",
    "remove_debug":                     "remove_debug",
    "modify_optional_header":           "modify_optional_header",
    "modify_timestamp":                 "modify_timestamp",
    "rename_section":                   "rename_section",
    "break_optional_header_checksum":   "break_optional_header_checksum",
    "add_imports":                      "add_imports",
    "append_benign_data_overlay":       "append_benign_data_overlay",
    "add_section_benign_data":          "add_section_benign_data",
    "add_bytes_to_section_cave":        "add_bytes_to_section_cave",
    "append_benign_binary_overlay":     "append_benign_binary_overlay",
    "pert_rich_header":                 "pert_rich_header",
    "add_section_strings":              "add_section_strings",
    "upx_pack":                         "upx_pack",
    "upx_unpack":                       "upx_unpack",
}

ALL_ACTIONS = list(ACTION_TABLE.keys())
NUM_ACTIONS = len(ALL_ACTIONS)    # 15

# Assertion
assert NUM_ACTIONS == 15, f"Expected 15 actions, got {NUM_ACTIONS}"
