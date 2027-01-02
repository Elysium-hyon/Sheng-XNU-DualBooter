#!/usr/bin/env python3
"""Patch a fresh UniXNU-sheng checkout for a macOS storage on a GPT 'unixnu' partition.

Minimal changes:
  * drivers/ShengUfs/RootLayout.h: GPT partition name "userdata" -> "unixnu".
  * board.toml: [userdata] first_lba/last_lba -> the new unixnu partition geometry
    (same arithmetic as UniXNU/scripts/dual_sys/gpt.py split), and data_gib ->
    the selected Data seed size.

The [userdata] section name is intentionally kept so the current UniXNU build
scripts work unchanged; only the partition name used by the XNU driver and the
LBA/capacity values are changed.  Run on a fresh checkout; the script refuses
to guess if the expected upstream layout is missing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

MIB = 1 << 20
GIB = 1 << 30
ROOT_RESERVE_GIB = 20
MIN_PARTITION_GIB = 64
MIN_DATA_GIB = 8


class PatchError(RuntimeError):
    pass


# Upstream says UniXNU-sheng main is a work in progress and builds should use
# a release tag with its companion pins. The package workflow checks out
# latest main of UniXNU-sheng/UniXNU/NativeMetal and cannot be edited from
# this fork (workflow-file permission), so pin the checkouts here, before
# patching, to the v1.1.2 release set. uefi-sheng is already pinned by the
# workflow to the same commit companion-pins.toml names.
PINNED_DEVICE_TAG = "v1.1.2"
PINNED_DEVICE_COMMIT = "d08f67e108e3a123ad42b42c308fbc417da20951"
PINNED_SIBLINGS = {
    "UniXNU": "114d5fa7cfd0a8108a5c40e95dea0fd6c6aa1197",
    "NativeMetal": "2ff51c48d99817a3ae586108388e8a3af4cd219b",
}

# Unmerged upstream NativeMetal perf/stability PRs cherry-picked onto the pin
# for private use. Each entry is (pr_number, expected_head_sha, (commits...)).
# Heads are verified before cherry-picking and any conflict fails the build
# loudly instead of silently dropping the fix.
#   #142 GMEM clear UBWC on-chip by default (+fillrate, hardware verified)
#   #147 TILE6_3 mipmaps / Shared SR tiling / Shared RT UBWC on A740
#   #152 bounded in-memory IR3 shader cache for sandboxed processes
#   #175 order overlapping framebuffer reads in SYSMEM draws on A740
#   #179 stacked series (#174 + #178 + #179): bound CPU write records and break
#        command buffer cycles, YCbCr reentry fix, reclaim BOs/heaps/imports
#   #176 keep cached reads of unrelated resources after a write in metal-plan
#   #184 fall back to writable -fmodules-cache-path on RO PCM cache miss
#   #185 hoist dominating static-offset UBO loads in LICM & CoreImage fixes
#   #177 defer shader writeback waits until CP reader & compute image writes
#   #92  drop colour writes to attachments the render pass leaves nil
NATIVEMETAL_PERF_PRS = (
    (142, "840d6560563cf90d32e596d785f5ca6a8b8cc5b2", ("840d6560563cf90d32e596d785f5ca6a8b8cc5b2",)),
    (147, "5a32cad5fb8706d35358a2aabf78778d5d554142", ("5a32cad5fb8706d35358a2aabf78778d5d554142",)),
    (152, "a8456beef29a1b04f1ed015f06293a5632dea2cb", ("a8456beef29a1b04f1ed015f06293a5632dea2cb",)),
    (175, "1f08f503e9c1686bc53a94c2a0dd35ecce80ccf6", ("1f08f503e9c1686bc53a94c2a0dd35ecce80ccf6",)),
    (
        179,
        "09625084ed6f6bcff5106ce8545378f6ec4f1cb7",
        (
            "f2a7c28091af308a973a1e72e8535afae9efff92",  # #174
            "d47ada9d3f19dcfb97ca75c8d09ac3a94deb6d7b",  # #178
            "812805edc43e76afd62a36a39bc05d776ab5be21",  # #179
        ),
    ),
    (176, "3cc4fe9bc65ad9060793ee757309f7119ab78160", ("3cc4fe9bc65ad9060793ee757309f7119ab78160",)),
    (184, "892233ceb3382e7c69a5bf6d0dc6263c19e4323c", ("892233ceb3382e7c69a5bf6d0dc6263c19e4323c",)),
    (
        185,
        "2006bfdfb3476c6f1c18f751d58be76f567dbdd9",
        (
            "b82af6908130610796e2e59a6d24a3b227954338",
            "2006bfdfb3476c6f1c18f751d58be76f567dbdd9",
        ),
    ),
    (
        177,
        "c9e2271ab3978f0032ff4c56be98ea3aeba1c2a4",
        (
            "5afb40c9c1c432899230f73409e3c46af83cd728",
            "fdb5b433072839bf862b918d2f69838be604d882",
            "5994fc1440ced6ef6bf978f7b3892cf993bbb44b",
            "c9e2271ab3978f0032ff4c56be98ea3aeba1c2a4",
        ),
    ),
    (92, "5ff7950d738d53c35ab16e489c04c2a63545dd02", ("9eaf022f26e0a08c63f8954df9a11f9484ad864f",)),
)

# NativeMetal PR #154 (Mesa 85fda ir3 opts + async no-fsync disk shader cache)
# has one small overlap with PR #152 in NativeAdrenoMetalV2.mm, so apply its
# three non-conflicting files verbatim and splice the async queue block while
# preserving #152's in-memory AIR cache store.
NATIVEMETAL_PR154_HEAD = "8558ee139539c2cf3757bc4460faa2cb015e142a"
NATIVEMETAL_PR154_FILES = (
    "cpp/air-to-nir/src/air_cache.cpp",
    "objc/NativeAdrenoMetalV2/NativeMetalPsoCache.hpp",
    "patches/mesa-85fda-ir3-opt.patch",
)

# NativeMetal PR #182 retries IOSurface imports while an old mapping destroy
# keeps answering NM_V2_DESTROY_PENDING under concurrent submissions, avoiding
# nil plane textures (rc=-10) and GPU-process restarts / window flicker.
NATIVEMETAL_PR182_HEAD = "b90109616777abf9e346545b3e5f8cef5fc998f9"

# Unmerged UniXNU core PRs cherry-picked onto the pinned commit.
#   #480 backport 5 upstream Mesa Turnip LRZ, descriptor, and NULL-check fixes
#   #464 flush cache lines of pages leaving the cacheable type (applied via helper
#        below because #464 was rebased onto a newer series file tail)
#   #465 map uncached DRAM as Normal non-cacheable (applied via helper below
#        because #464 and #465 both append to the same series file tail)
UNIXNU_PRS = (
    (480, "0087de9eaf303f8a5fe8844ff616766703b5700c", ("0087de9eaf303f8a5fe8844ff616766703b5700c",)),
)
UNIXNU_PR464_HEAD = "df456f8ce22fd4f3c25fc20402efd7c50fcfc15f"
UNIXNU_PR465_HEAD = "18e228b6ffb031e159b4ed762e8cf9cfb00345b1"

# Unmerged UniXNU-sheng PRs (code commits only; skip porting.toml-only
# doc commits to avoid needless merge conflicts). Each entry is
# (pr_number, expected_head_sha, (commits...)).
#   #406 keep content moving while cursor updates (replaces #403)
#   #408 complete sheng platform-sleep power stack (16 code commits)
#   #409 publish AppleSmartBatteryPack and bank data for powerd
#   #373 wake display on power key when panel is already dark (2 code commits)
#   #378 bind AppleCredentialManager via kernel symbols (2 code commits)
DEVICE_PRS = (
    (406, "560727df128e62689394291aec23551df0a2065d", ("fce39e4f40de622d16bc044e876254b6214143f3",)),
    (
        408,
        "f2fb2f282437f0b2a0429e8857b07e20892c94a9",
        (
            "932aa307e4bfb7b87a94b36e4eb97bd14a295deb",
            "89877d357339f58294bf185c5938e64f14d0bac7",
            "4ac6650224f27ab7fe44ede221fafd0d5a2cb2a2",
            "71b840579ab037a0ffc5ca9e571dd82ffb047579",
            "56f6ed847a1149478a12023e04961e6ca6ca6dc2",
            "8f9561ad115f7dfe2c3af3dfffb8b53a1589ce06",
            "96a08cf6e3e0f0f804f95ba0f81bfdd1def365f5",
            "00919b89cffa7a6cdc709b3df5a970b8bc4c6a40",
            "bee99683f7f1be127030c95cddb541ac34d0e2d8",
            "69fa78c290fb8e6bf31801d0ab2d31ac16de8f10",
            "d8c19d02c85a86c811964ef93e965d5b6d3ea690",
            "2b6695baa7966d425a00f6317f3b6ed55b48fb6a",
            "f8fdf5a44d9174b8e692217d174948de1b797fa8",
            "662a42c99840ddd32b29eed38df4931d939fc6d9",
            "473f77754d866aa71ec348691910fa98d22e3b08",
            "9fd70caff8a037b4aaf881646ed20ae512028204",
        ),
    ),
    (409, "9ab1f0c2c829762fb9d916805a3fa4db4624e999", ("787e946cbed3d069a59d6dfbb045a721c772afbe",)),
    (
        373,
        "89e07b865f7e87733406043a35e93e52b8b75633",
        (
            "6aeb0ac788c37579869d532e1a7071da96a22b0e",
            "89e07b865f7e87733406043a35e93e52b8b75633",
        ),
    ),
    (
        378,
        "f381d0c81765a6976e0eb7d7d7fc7e79544e1d13",
        (
            "67a3a6a768fe883c5ef6237ee609a13f1dcc3cf9",
            "f381d0c81765a6976e0eb7d7d7fc7e79544e1d13",
        ),
    ),
)

# Companion submodule PRs required by UniXNU-sheng PR #408.
DEVICE_SUBMODULE_PRS = (
    (
        "drivers/Ath12kWifi",
        "Ath12kWifi",
        (
            (
                35,
                "6f50d56d20afcd9be2131b50516474ac4fc042e1",
                (
                    "5f67665ea14306000671aeda4b7103eff4370f3b",
                    "3593e72e4355dec3a7e6e4c55bb9fda062a6bed2",
                    "baa85520d79b7081b37510eea1fa1421626c5f3a",
                    "a65ed09ae2705c76bc327b226566bb407d9b5e12",
                    "6f50d56d20afcd9be2131b50516474ac4fc042e1",
                ),
            ),
        ),
    ),
    (
        "drivers/ShengUfs",
        "ShengUfs",
        (
            (32, "f8c9f3758cbe7a3f85aac1d0f7ff1a312f4c8ca6", ("f8c9f3758cbe7a3f85aac1d0f7ff1a312f4c8ca6",)),
        ),
    ),
)

# Note: Adreno740 PR #35 (release non-pool IOMemoryMap in dropViews) is already
# included in pinned Adreno740 commit 9bf9160.
UNIXNU_SUBMODULE_PRS = (
    (
        "drivers/ArmCpu",
        "ArmCpu",
        (
            (19, "2194370f7eec23847ae079b209cede4ebee54a4b", ("2194370f7eec23847ae079b209cede4ebee54a4b",)),
        ),
    ),
)

# QcomDwc3 PR #9 (USB eUSB2 repeater rail suspend/resume for #408) is based on
# a different parent commit after qcom_dwc3_host_load(), so insert its verbatim
# 55-line block using an exact anchor check.
QCOM_DWC3_PR9_HEAD = "8c427270bb09c2b89963d4041ccb5a8dd177f003"

# NativeTouchID submodule bump past the v1.1.2 gitlink (efd6177d):
# 2ccaa14c adds only docs plus fix/enroll-default-finger-name (first
# enrolled finger shown as "Finger 2"); no daemon logic changes.
PINNED_NATIVETOUCHID_COMMIT = "2ccaa14cfb6d44a9b2bf73d72c54a8c8c0f053bf"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        tail = " | ".join(detail[-3:]) if detail else f"exit {proc.returncode}"
        raise PatchError(f"git -C {repo} {' '.join(args)} failed: {tail}")
    return proc.stdout.strip()


def _record_submodule_gitlinks(
    parent_repo: Path,
    rel_paths: tuple[str, ...],
    message: str,
) -> None:
    """Record updated submodule HEADs in parent_repo's gitlinks so
    UniXNU's `step deps` (`git submodule update --init --recursive`)
    does not roll clean cherry-picked/bumped submodules back to old pins.
    """
    if not rel_paths:
        return
    _git(parent_repo, "add", "--", *rel_paths)
    proc = subprocess.run(
        ["git", "-C", str(parent_repo), "diff", "--cached", "--quiet"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        _git(
            parent_repo,
            "-c", "user.name=dualbooter",
            "-c", "user.email=dualbooter@localhost",
            "commit", "-m", message,
        )
        print(f"recorded submodule gitlinks in {parent_repo.name}: {', '.join(rel_paths)}")


def _pin_checkout(repo: Path, fetch_ref: str, expected_commit: str, label: str) -> None:
    if not (repo / ".git").exists():
        raise PatchError(f"cannot pin {label}: {repo} is not a git checkout")
    # actions/checkout clones are shallow; fetch just the pinned ref.
    _git(repo, "fetch", "--no-recurse-submodules", "--depth", "1", "origin", fetch_ref)
    # -f discards any patch from a previous run so reruns stay idempotent.
    _git(repo, "checkout", "-f", "--detach", "FETCH_HEAD")
    # checkout -f keeps untracked/ignored files from the workflow's initial
    # main checkout; stale lab-patch leftovers there get re-applied by the
    # package build and break compilation (pmap.h redefinition, run #7).
    # Reset and clean so the pinned tree is exactly the pin. Data seed is
    # restored by a later workflow step, so cleaning out/ here is safe.
    _git(repo, "reset", "--hard", "HEAD")
    _git(repo, "clean", "-fdx")
    head = _git(repo, "rev-parse", "HEAD")
    if head != expected_commit:
        raise PatchError(
            f"pinning {label} landed on {head}, expected {expected_commit}"
        )
    if (repo / ".gitmodules").is_file():
        # Submodule working trees still sit at the previous checkout's
        # gitlinks; move them to the pinned tree's gitlinks (e.g. ShengUfs,
        # whose RootLayout.h this script patches).
        _git(repo, "submodule", "update", "--init", "--recursive",
             "--force", "--depth", "1")
        _git(repo, "submodule", "foreach", "--recursive",
             "git reset --hard && git clean -fdx")
    print(f"pinned {label} to {expected_commit}")


def pin_checkouts(device_dir: Path) -> None:
    """Pin device + sibling checkouts to the v1.1.2 release set.

    Only acts in the workflow layout, where UniXNU/ and NativeMetal/ sit
    beside the device checkout. Local or unit-test runs without those
    siblings are left untouched.
    """
    parent = device_dir.parent
    siblings = {name: parent / name for name in PINNED_SIBLINGS}
    if not all(path.is_dir() for path in siblings.values()):
        return
    _pin_checkout(
        device_dir,
        f"refs/tags/{PINNED_DEVICE_TAG}",
        PINNED_DEVICE_COMMIT,
        f"UniXNU-sheng {PINNED_DEVICE_TAG}",
    )
    _bump_nativetouchid(device_dir)
    for name, commit in PINNED_SIBLINGS.items():
        _pin_checkout(siblings[name], commit, commit, name)
    _cherry_pick_pr_specs(
        siblings["UniXNU"], UNIXNU_PRS, "UniXNU", PINNED_SIBLINGS["UniXNU"]
    )
    _apply_unixnu_pr464(siblings["UniXNU"])
    _apply_unixnu_pr465(siblings["UniXNU"])
    _cherry_pick_device_prs(device_dir)
    _strip_missing_sleep_sensor_hooks(device_dir)
    _patch_sleep_charging_and_thermal(device_dir)
    _patch_perf_and_power_defaults(device_dir)
    for rel_path, label, specs in DEVICE_SUBMODULE_PRS:
        sub_repo = device_dir / rel_path
        if not (sub_repo / ".git").exists():
            raise PatchError(f"{label} submodule not found at {sub_repo}")
        _cherry_pick_pr_specs(sub_repo, specs, label, f"{label} pinned")
    _record_submodule_gitlinks(
        device_dir,
        ("drivers/NativeTouchID", *(rel_path for rel_path, _, _ in DEVICE_SUBMODULE_PRS)),
        "Record patched device submodule gitlinks",
    )
    _apply_qcom_dwc3_pr9(device_dir / "drivers/QcomDwc3")
    for rel_path, label, specs in UNIXNU_SUBMODULE_PRS:
        sub_repo = siblings["UniXNU"] / rel_path
        if not (sub_repo / ".git").exists():
            raise PatchError(f"{label} submodule not found at {sub_repo}")
        _cherry_pick_pr_specs(sub_repo, specs, label, f"{label} pinned")
    _record_submodule_gitlinks(
        siblings["UniXNU"],
        tuple(rel_path for rel_path, _, _ in UNIXNU_SUBMODULE_PRS),
        "Record patched UniXNU submodule gitlinks",
    )
    _require_fingerprint_ta(device_dir)
    _cherry_pick_nativemetal_perf_prs(siblings["NativeMetal"])


def _bump_nativetouchid(device_dir: Path) -> None:
    """Move drivers/NativeTouchID submodule to the finger-name fix."""
    repo = device_dir / "drivers/NativeTouchID"
    if not (repo / ".git").exists():
        raise PatchError(f"NativeTouchID submodule not found at {repo}")
    _git(repo, "fetch", "--no-recurse-submodules", "--depth", "1", "origin",
         PINNED_NATIVETOUCHID_COMMIT)
    _git(repo, "checkout", "-f", "--detach", "FETCH_HEAD")
    _git(repo, "reset", "--hard", "HEAD")
    _git(repo, "clean", "-fdx")
    head = _git(repo, "rev-parse", "HEAD")
    if head != PINNED_NATIVETOUCHID_COMMIT:
        raise PatchError(
            f"NativeTouchID landed on {head}, expected "
            f"{PINNED_NATIVETOUCHID_COMMIT}"
        )
    print(f"pinned NativeTouchID to {PINNED_NATIVETOUCHID_COMMIT}")


def _cherry_pick_pr_specs(
    repo: Path,
    specs: tuple[tuple[int, str, tuple[str, ...]], ...],
    repo_label: str,
    base_label: str,
) -> None:
    """Cherry-pick verified single- or multi-commit PR specs onto repo."""
    for number, expected_head, commits in specs:
        _git(repo, "fetch", "--no-recurse-submodules", "origin", f"refs/pull/{number}/head")
        fetched = _git(repo, "rev-parse", "FETCH_HEAD")
        if fetched != expected_head:
            raise PatchError(
                f"{repo_label} PR #{number} head is {fetched}, expected "
                f"{expected_head}; upstream PR moved, re-verify before building"
            )
        for commit in commits:
            if commit != expected_head:
                proc = subprocess.run(
                    ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, expected_head],
                    capture_output=True, text=True,
                )
                if proc.returncode != 0:
                    raise PatchError(
                        f"{repo_label} PR #{number} commit {commit} is not an "
                        f"ancestor of {expected_head}"
                    )
            parents = _git(repo, "rev-list", "--parents", "-n", "1", commit).split()
            if len(parents) != 2:
                raise PatchError(
                    f"{repo_label} PR #{number} commit {commit} has "
                    f"{len(parents) - 1} parents; expected a single non-merge commit"
                )
            try:
                _git(repo, "-c", "user.name=dualbooter", "-c",
                     "user.email=dualbooter@localhost", "cherry-pick", commit)
            except PatchError:
                subprocess.run(["git", "-C", str(repo), "cherry-pick", "--abort"],
                               capture_output=True, text=True)
                raise PatchError(
                    f"cherry-picking {repo_label} PR #{number} ({commit}) onto "
                    f"{base_label} conflicted; refusing to build without it"
                )
        print(
            f"cherry-picked {repo_label} PR #{number} "
            f"({len(commits)} commit(s), head {expected_head})"
        )


def _cherry_pick_device_prs(repo: Path) -> None:
    """Cherry-pick unmerged UniXNU-sheng PRs onto the v1.1.2 pin."""
    _cherry_pick_pr_specs(repo, DEVICE_PRS, "UniXNU-sheng", PINNED_DEVICE_COMMIT)


def _strip_missing_sleep_sensor_hooks(device_dir: Path) -> None:
    """Drop PR #408's unresolved weak_import calls to ALS/orient quiesce hooks.

    Commit 7c0c78a drops obsolete armcpu_core_midr (required) but also calls
    sheng_als_sleep_quiesce / sheng_orient_sleep_quiesce, which are not defined
    in v1.1.2 + PR #408 and fail static arm64e.kernel linking.
    """
    path = device_dir / "package/ShengSleep.cpp"
    if not path.is_file():
        raise PatchError(f"ShengSleep.cpp not found at {path}")
    text = path.read_text()
    removals = (
        (
            'extern "C" void sheng_als_sleep_quiesce(int sleeping) __attribute__((weak_import));         // ShengAls.c\n'
            'extern "C" void sheng_orient_sleep_quiesce(int sleeping) __attribute__((weak_import));      // ShengOrient.c\n',
            1,
            "sensor sleep quiesce declarations",
        ),
        (
            "        if (sheng_als_sleep_quiesce) sheng_als_sleep_quiesce(1);\n"
            "        if (sheng_orient_sleep_quiesce) sheng_orient_sleep_quiesce(1);\n",
            1,
            "sensor sleep quiesce suspend calls",
        ),
        (
            "        if (sheng_orient_sleep_quiesce) sheng_orient_sleep_quiesce(0);\n"
            "        if (sheng_als_sleep_quiesce) sheng_als_sleep_quiesce(0);\n",
            2,
            "sensor sleep quiesce resume calls",
        ),
    )
    for block, expected_count, label in removals:
        count = text.count(block)
        if count != expected_count:
            raise PatchError(
                f"ShengSleep.cpp: expected {expected_count} {label}, found {count}"
            )
        text = text.replace(block, "")
    if "sheng_als_sleep_quiesce" in text or "sheng_orient_sleep_quiesce" in text:
        raise PatchError("ShengSleep.cpp: leftover sensor sleep quiesce reference")
    path.write_text(text)
    print("removed undefined ALS/orient sleep quiesce weak_import hooks from ShengSleep.cpp")


def _apply_qcom_dwc3_pr9(repo: Path) -> None:
    """Apply QcomDwc3 PR #9 repeater suspend/resume hooks onto pinned 61dec8a."""
    if not (repo / ".git").exists():
        raise PatchError(f"QcomDwc3 submodule not found at {repo}")
    _git(repo, "fetch", "--no-recurse-submodules", "origin", "refs/pull/9/head")
    fetched = _git(repo, "rev-parse", "FETCH_HEAD")
    if fetched != QCOM_DWC3_PR9_HEAD:
        raise PatchError(
            f"QcomDwc3 PR #9 head is {fetched}, expected {QCOM_DWC3_PR9_HEAD}; "
            "upstream PR moved, re-verify before building"
        )
    path = repo / "QcomDwc3.cpp"
    if not path.is_file():
        raise PatchError(f"QcomDwc3.cpp not found at {path}")
    text = path.read_text()
    if "extern \"C\" void qcom_dwc3_repeater_resume(void)" in text:
        print("QcomDwc3 PR #9 already applied")
        return
    anchor = 'extern "C" void qcom_dwc3_host_load(int result) {native_usb_stats[46] = (uint32_t)result << 16;}\n'
    if text.count(anchor) != 1:
        raise PatchError(
            f"QcomDwc3.cpp: expected qcom_dwc3_host_load anchor once, found {text.count(anchor)}"
        )
    addition = (
        '\n'
        'extern "C" int qcom_pmgr_vrm_vote(const char *name, uint32_t client_id, uint32_t mv, uint8_t mode, int enable, int allow_sleep_drop) __attribute__((weak_import));\n'
        'extern "C" void native_wifi_logf(int level, const char *fmt, ...) __attribute__((weak_import));\n'
        '\n'
        'static bool usbLd15Vote(bool enable) {\n'
        '    if (qcom_pmgr_vrm_vote) {\n'
        '        const int rc = qcom_pmgr_vrm_vote("ldob15", 3u /* SHENG_PMGR_CLIENT_USB */, 1800u, 7u, enable ? 1 : 0, 0);\n'
        '        if (native_wifi_logf) native_wifi_logf(6, "usb: ldob15 vote %d rc=%d", enable ? 1 : 0, rc);\n'
        '        return rc == 0;\n'
        '    }\n'
        '    uint8_t *db = static_cast<uint8_t *>(IOMallocData(kCmdDbSize));\n'
        '    if (!db) return false;\n'
        '    Region dbw = {}, rsc = {};\n'
        '    bool ok = mapRegion(dbw, kCmdDb, kCmdDbSize) && mapRegion(rsc, kRsc, 0x10000);\n'
        '    if (ok) {\n'
        '        for (uint32_t i = 0; i < kCmdDbSize; i += 4) {const uint32_t w = dbw.va[i / 4]; memcpy(db + i, &w, 4);}\n'
        '        QcomRpmhResource res;\n'
        '        if (qcom_cmd_db_find(db, kCmdDbSize, "ldob15", &res)) ok = false;\n'
        '        if (ok) {\n'
        '            const QcomRscLayout layout = qcom_rsc_layout(rsc.va[0]);\n'
        '            AppsSmmuLock guard;\n'
        '            auto send = [&](uint32_t address, uint32_t value) {\n'
        '                QcomRpmhWrite writes[16];\n'
        '                const unsigned n = qcom_rpmh_active_request(&layout, kOwnedTcs, &address, &value, 1, writes, 16);\n'
        '                for (unsigned i = 0; i < n; ++i) rsc.va[(0xd00 + writes[i].offset) / 4] = writes[i].value;\n'
        '                IOSleep(2);\n'
        '                const unsigned m = qcom_rpmh_finish(&layout, kOwnedTcs, writes, 16);\n'
        '                for (unsigned i = 0; i < m; ++i) rsc.va[(0xd00 + writes[i].offset) / 4] = writes[i].value;\n'
        '            };\n'
        '            if (enable) {\n'
        '                send(res.address + 8, 7);\n'
        '                send(res.address, 1800);\n'
        '            }\n'
        '            send(res.address + 4, enable ? 1u : 0u);\n'
        '        }\n'
        '    }\n'
        '    if (dbw.map) dbw.map->release();\n'
        '    if (rsc.map) rsc.map->release();\n'
        '    IOFreeData(db, kCmdDbSize);\n'
        '    return ok;\n'
        '}\n'
        '\n'
        'extern "C" void qcom_dwc3_repeater_suspend(void) {\n'
        '    if (!gGcc.va || !gPhy.va) return;\n'
        '    (void)usbLd15Vote(false);\n'
        '}\n'
        '\n'
        'extern "C" void qcom_dwc3_repeater_resume(void) {\n'
        '    if (!gGcc.va || !gPhy.va) return;\n'
        '    const bool rail = usbLd15Vote(true);\n'
        '    const bool host = gCoreRole == kRoleHost;\n'
        '    const bool rep = repeater(true, host);\n'
        '    resetAndInitEusb2Phy();\n'
        '    if (native_wifi_logf) native_wifi_logf(6, "usb: cold resume ld15=%d repeater=%d host=%d", rail ? 1 : 0, rep ? 1 : 0, host ? 1 : 0);\n'
        '}\n'
    )
    path.write_text(text.replace(anchor, anchor + addition, 1))
    print(f"applied QcomDwc3 PR #9 ({QCOM_DWC3_PR9_HEAD}) via exact anchor")


def _require_fingerprint_ta(device_dir: Path) -> None:
    """Fail packaging when fingerprint TAs are missing.

    stage-fingerprint-firmware.py only hard-fails when
    UNIXNU_REQUIRE_FINGERPRINT_TA=1, but this patch script runs in an
    earlier workflow step and cannot export env to the packaging step.
    Flip the stage script's default to required (opt out with =0) so a
    build without TAs errors instead of silently shipping broken
    Touch ID enrollment.
    """
    path = device_dir / "scripts/stage-fingerprint-firmware.py"
    if not path.is_file():
        raise PatchError(f"stage-fingerprint-firmware.py not found at {path}")
    text = path.read_text()
    old = "os.environ.get('UNIXNU_REQUIRE_FINGERPRINT_TA') == '1'"
    new = "os.environ.get('UNIXNU_REQUIRE_FINGERPRINT_TA') != '0'"
    if new in text and "# dualbooter: extract fingerprint TAs" in text:
        print("fingerprint TA already hard-required with extraction order fix")
        return
    if new in text:
        pass  # hard-require already flipped; only injection remains
    elif text.count(old) != 1:
        raise PatchError(
            "stage-fingerprint-firmware.py: expected exactly one "
            "UNIXNU_REQUIRE_FINGERPRINT_TA check, found "
            f"{text.count(old)}; upstream changed, re-verify"
        )
    text = text.replace(old, new)
    # Issue #387: build-boot-runtime.py stages fingerprint firmware
    # before the board preflight downloads/extracts it, so on clean CI
    # keymint.mbn is absent at stage time and enrollment fails rc=5.
    # Make the stage script itself run download+extract first when the
    # TAs are missing from the default cache (same commands preflight
    # runs later; both no-op once extracted, archive deleted).
    marker = "# dualbooter: extract fingerprint TAs before staging (#387)"
    if marker not in text:
        anchor = "verified = {}\nmissing = []\n"
        if text.count(anchor) != 1:
            raise PatchError(
                "stage-fingerprint-firmware.py: expected exactly one "
                f"verified/missing anchor, found {text.count(anchor)}; "
                "upstream changed, re-verify"
            )
        inject = (
            marker + "\n"
            "if a.source == root / '.cache/firmware/qcom/sm8550/sheng' and any(\n"
            "        not (a.source / name).is_file() for name in manifest['files']):\n"
            "    import subprocess as _sp, sys as _sys\n"
            "    for _cmd in (['scripts/download-sheng-firmware.py'],\n"
            "                 ['scripts/extract-sheng-firmware.py', '--delete-archive']):\n"
            "        print('fingerprint TAs missing; running', *_cmd, flush=True)\n"
            "        _sp.run([_sys.executable, str(root / _cmd[0]), *_cmd[1:]],\n"
            "                check=True)\n"
        )
        text = text.replace(anchor, inject + anchor)
    path.write_text(text)
    print("fingerprint TA hard-required; extraction runs before staging (#387)")


def _apply_unixnu_pr464(repo: Path) -> None:
    """Apply UniXNU PR #464 (flush lines of uncached pages) without series context conflict."""
    _git(repo, "fetch", "--no-recurse-submodules", "origin", "refs/pull/464/head")
    fetched = _git(repo, "rev-parse", "FETCH_HEAD")
    if fetched != UNIXNU_PR464_HEAD:
        raise PatchError(
            f"UniXNU PR #464 head is {fetched}, expected {UNIXNU_PR464_HEAD}; "
            "upstream PR moved, re-verify before building"
        )
    parents = _git(repo, "rev-list", "--parents", "-n", "1", fetched).split()
    if len(parents) != 2:
        raise PatchError(
            f"UniXNU PR #464 head {fetched} has {len(parents) - 1} parents; "
            "expected a single non-merge commit"
        )
    patch_rel = "patches/xnu-12377/arm64-flush-lines-of-uncached-pages.patch"
    series_rel = "profiles/arch/arm64e/patches/xnu/series"
    patch_path = repo / patch_rel
    series_path = repo / series_rel
    if not series_path.is_file():
        raise PatchError(f"UniXNU series file not found at {series_path}")

    show_proc = subprocess.run(
        ["git", "-C", str(repo), "show", f"{fetched}:{patch_rel}"],
        capture_output=True, text=True,
    )
    if show_proc.returncode != 0 or not show_proc.stdout:
        raise PatchError(f"failed to read {patch_rel} from UniXNU PR #464")
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(show_proc.stdout)

    entry = "../../../../../patches/xnu-12377/arm64-flush-lines-of-uncached-pages.patch\n"
    series_text = series_path.read_text()
    if entry not in series_text:
        if not series_text.endswith("\n"):
            series_text += "\n"
        series_text += entry
        series_path.write_text(series_text)

    _git(repo, "add", "--", patch_rel, series_rel)
    diff_proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--cached", "--quiet"],
        capture_output=True, text=True,
    )
    if diff_proc.returncode != 0:
        _git(
            repo,
            "-c", "user.name=dualbooter",
            "-c", "user.email=dualbooter@localhost",
            "commit", "-m", "Apply UniXNU PR #464 (flush lines of uncached pages)",
        )
    print(f"applied UniXNU PR #464 ({UNIXNU_PR464_HEAD}) via series append")


def _apply_unixnu_pr465(repo: Path) -> None:
    """Apply UniXNU PR #465 (uncached DRAM as Normal non-cacheable) after #464."""
    _git(repo, "fetch", "--no-recurse-submodules", "origin", "refs/pull/465/head")
    fetched = _git(repo, "rev-parse", "FETCH_HEAD")
    if fetched != UNIXNU_PR465_HEAD:
        raise PatchError(
            f"UniXNU PR #465 head is {fetched}, expected {UNIXNU_PR465_HEAD}; "
            "upstream PR moved, re-verify before building"
        )
    parents = _git(repo, "rev-list", "--parents", "-n", "1", fetched).split()
    if len(parents) != 2:
        raise PatchError(
            f"UniXNU PR #465 head {fetched} has {len(parents) - 1} parents; "
            "expected a single non-merge commit"
        )
    patch_rel = "patches/xnu-12377/arm64-uncached-dram-normal.patch"
    series_rel = "profiles/arch/arm64e/patches/xnu/series"
    patch_path = repo / patch_rel
    series_path = repo / series_rel
    if not series_path.is_file():
        raise PatchError(f"UniXNU series file not found at {series_path}")

    show_proc = subprocess.run(
        ["git", "-C", str(repo), "show", f"{fetched}:{patch_rel}"],
        capture_output=True, text=True,
    )
    if show_proc.returncode != 0 or not show_proc.stdout:
        raise PatchError(f"failed to read {patch_rel} from UniXNU PR #465")
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(show_proc.stdout)

    entry = "../../../../../patches/xnu-12377/arm64-uncached-dram-normal.patch\n"
    prev_entry = "../../../../../patches/xnu-12377/arm64-flush-lines-of-uncached-pages.patch\n"
    series_text = series_path.read_text()
    if entry not in series_text:
        if prev_entry not in series_text:
            raise PatchError(
                f"{series_rel}: expected {prev_entry.strip()} before appending PR #465"
            )
        if not series_text.endswith("\n"):
            series_text += "\n"
        series_text += entry
        series_path.write_text(series_text)

    _git(repo, "add", "--", patch_rel, series_rel)
    diff_proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--cached", "--quiet"],
        capture_output=True, text=True,
    )
    if diff_proc.returncode != 0:
        _git(
            repo,
            "-c", "user.name=dualbooter",
            "-c", "user.email=dualbooter@localhost",
            "commit", "-m", "Apply UniXNU PR #465 (uncached DRAM as Normal non-cacheable)",
        )
    print(f"applied UniXNU PR #465 ({UNIXNU_PR465_HEAD}) after PR #464")


def _patch_sleep_charging_and_thermal(device_dir: Path) -> None:
    """Fix screen-off charging stall (#382) and soften screen-on virtual-skin throttling.

    Releases ADSP thermal level / FCC to default safe values when entering sleep with
    external power connected and battery/USB hardware safety tiers inactive. Also raises
    high-virtual-skin screen-on floors while leaving JEITA (45/46/47 C) and USB (60 C)
    safety backstops untouched.
    """
    battery_path = device_dir / "package/ShengBattery.cpp"
    if not battery_path.is_file():
        raise PatchError(f"ShengBattery.cpp not found at {battery_path}")
    btext = battery_path.read_text()
    old_sleep = (
        "        if (__atomic_exchange_n(&self->sleepPending, 0u, __ATOMIC_ACQ_REL)) {\n"
        "            self->systemSleeping = true;\n"
        "            self->updateChargeThermalTimer(false);\n"
        "        }\n"
    )
    new_sleep = (
        "        if (__atomic_exchange_n(&self->sleepPending, 0u, __ATOMIC_ACQ_REL)) {\n"
        "            self->systemSleeping = true;\n"
        "            self->updateChargeThermalTimer(false);\n"
        "            if (self->wasUp && self->lastExternal == 1) {\n"
        "                self->thermalBypassState = {};\n"
        "                self->syncChargeLimit();\n"
        "                if (self->chargeThermalEnabled &&\n"
        "                    self->chargeThermal.jeita_tier == 0u && !self->chargeThermal.usb_hot) {\n"
        "                    sheng_battmgr_set_thermal_level(&self->bm, 0);\n"
        "                    sheng_battmgr_set_fcc_ua(&self->bm, SHENG_CT_FCC_DEFAULT_UA);\n"
        "                    self->chargeThermal.applied_level = 0u;\n"
        "                    self->chargeThermal.applied_fcc_ua = SHENG_CT_FCC_DEFAULT_UA;\n"
        "                    self->lastCtLevel = 0u;\n"
        "                    self->lastCtFccMa = SHENG_CT_FCC_DEFAULT_UA / 1000u;\n"
        "                }\n"
        "                self->pump();\n"
        "            }\n"
        "        }\n"
    )
    if new_sleep not in btext:
        if btext.count(old_sleep) != 1:
            raise PatchError(
                f"ShengBattery.cpp: expected sleepPending anchor once, found {btext.count(old_sleep)}"
            )
        btext = btext.replace(old_sleep, new_sleep, 1)
        battery_path.write_text(btext)
    print("patched ShengBattery.cpp: release thermal level/FCC on sleep entry (#382)")

    ct_path = device_dir / "package/ShengChargeThermal.h"
    if not ct_path.is_file():
        raise PatchError(f"ShengChargeThermal.h not found at {ct_path}")
    ctext = ct_path.read_text()
    ct_replacements = (
        (
            "    { 42000, 41000, 1300u },\n"
            "    { 43000, 42000, 1400u },\n"
            "    { 44500, 43000, 1400u },\n"
            "    { 45000, 44500, 1500u },\n",
            "    { 42000, 41000,  800u },\n"
            "    { 43000, 42000,  900u },\n"
            "    { 44500, 43000, 1000u },\n"
            "    { 45000, 44500, 1100u },\n",
            "kShengCtMonitorBat top 4 levels",
        ),
        (
            "    { 40500, 39700, 43000, 10650000, 670000, 0, 10000u,  4000u },\n"
            "    { 44000, 43500, 44000, 10650000, 670000, 0,  1000u,  1000u },\n"
            "    { 45000, 44500, 45000, 10650000, 670000, 0,   500u,   500u },\n"
            "    { 45500, 45000, 45500, 10650000, 670000, 0,   300u,   300u },\n",
            "    { 40500, 39700, 43000, 10650000, 670000, 0, 14000u,  5000u },\n"
            "    { 44000, 43500, 44000, 10650000, 670000, 0,  4000u,  3000u },\n"
            "    { 45000, 44500, 45000, 10650000, 670000, 0,  3000u,  2000u },\n"
            "    { 45500, 45000, 45500, 10650000, 670000, 0,  2000u,  1500u },\n",
            "kShengCtSicNormal top 4 tiers",
        ),
        (
            "    { 41000, 40000, 42500, 10650000, 670000, 0,  4000u,  2500u },\n"
            "    { 45500, 44500, 45500, 10650000, 670000, 0,  2800u,  2000u },\n"
            "    { 46500, 46000, 46500, 10650000, 670000, 0,  2000u,  1000u },\n"
            "    { 47000, 46700, 47000,  6650000, 670000, 0,   500u,   500u },\n",
            "    { 41000, 40000, 42500, 10650000, 670000, 0,  8000u,  4000u },\n"
            "    { 45500, 44500, 45500, 10650000, 670000, 0,  5000u,  3000u },\n"
            "    { 46500, 46000, 46500, 10650000, 670000, 0,  3500u,  2500u },\n"
            "    { 47000, 46700, 47000,  6650000, 670000, 0,  2500u,  2000u },\n",
            "kShengCtSicTgame top 4 tiers",
        ),
    )
    changed = False
    for old, new, label in ct_replacements:
        if new in ctext:
            continue
        if ctext.count(old) != 1:
            raise PatchError(
                f"ShengChargeThermal.h: expected {label} anchor once, found {ctext.count(old)}"
            )
        ctext = ctext.replace(old, new, 1)
        changed = True
    if "static const int32_t kTrig[3] SHENG_CT_RO_CONST = { 45000, 46000, 47000 };" not in ctext:
        raise PatchError("ShengChargeThermal.h: JEITA safety trigger check failed")
    if "if (in->usb_mc >= 60000) st->usb_hot = 1u;" not in ctext:
        raise PatchError("ShengChargeThermal.h: USB NTC safety trigger check failed")
    if changed:
        ct_path.write_text(ctext)
    print("patched ShengChargeThermal.h: tuned screen-on floors (JEITA/USB safety unchanged)")


def _patch_perf_and_power_defaults(device_dir: Path) -> None:
    """Tune GPU DCVS, CPU frame floor, and WCN7850 ASPM L1 defaults.

    Reduces ramp latency during scrolling and app launches while keeping all
    boot-arg overrides, the 95 C GPU thermal envelope, and gpu-ifpc=0 safety
    unchanged (enabling IFPC/ACD without GMU warm-boot triggers hardware reset
    on recovery).
    """
    gpu_path = device_dir / "package/GpuPowerProbe.cpp"
    if not gpu_path.is_file():
        raise PatchError(f"GpuPowerProbe.cpp not found at {gpu_path}")
    gtext = gpu_path.read_text()
    gpu_replacements = (
        ('bootArg("gpu-dcvs-active-min", 1),', 'bootArg("gpu-dcvs-active-min", 4),', "gpu-dcvs-active-min default"),
        ('bootArg("gpu-dcvs-idle-ms", 80),', 'bootArg("gpu-dcvs-idle-ms", 250),', "gpu-dcvs-idle-ms default"),
        ('unsigned span = bootArg("gpu-dcvs-span", 3);', 'unsigned span = bootArg("gpu-dcvs-span", 1);', "gpu-dcvs-span default"),
        (
            'nanoseconds_to_absolutetime((uint64_t)bootArg("gpu-dcvs-boost-ms", 0) * 1000000, &boostAbs);',
            'nanoseconds_to_absolutetime((uint64_t)bootArg("gpu-dcvs-boost-ms", 350) * 1000000, &boostAbs);',
            "gpu-dcvs-boost-ms default",
        ),
        ('const bool hidBoost = bootArg(kArgHidBoost, 0) != 0;', 'const bool hidBoost = bootArg(kArgHidBoost, 1) != 0;', "gpu-dcvs-hid-boost default"),
    )
    gchanged = False
    for old, new, label in gpu_replacements:
        if new in gtext:
            continue
        if gtext.count(old) != 1:
            raise PatchError(f"GpuPowerProbe.cpp: expected {label} anchor once, found {gtext.count(old)}")
        gtext = gtext.replace(old, new, 1)
        gchanged = True
    if gchanged:
        gpu_path.write_text(gtext)
    print("patched GpuPowerProbe.cpp: active-min=4, idle-ms=250, span=1, boost-ms=350, hid-boost=1 (gpu-ifpc=0 kept)")

    cpu_path = device_dir / "package/CpuFreqProbe.cpp"
    if not cpu_path.is_file():
        raise PatchError(f"CpuFreqProbe.cpp not found at {cpu_path}")
    ctext = cpu_path.read_text()
    cpu_old = "unsigned mode = 0, capMHz = 0, minMHz = 0, eMinMHz = 768, boostMs = 1000, frameMs = 300, framePct = 60, primeFramePct = 100, hidBoost = 1;"
    cpu_new = "unsigned mode = 0, capMHz = 0, minMHz = 0, eMinMHz = 768, boostMs = 1000, frameMs = 300, framePct = 75, primeFramePct = 100, hidBoost = 1;"
    if cpu_new not in ctext:
        if ctext.count(cpu_old) != 1:
            raise PatchError(f"CpuFreqProbe.cpp: expected framePct anchor once, found {ctext.count(cpu_old)}")
        ctext = ctext.replace(cpu_old, cpu_new, 1)
        cpu_path.write_text(ctext)
    print("patched CpuFreqProbe.cpp: framePct=75")

    wifi_path = device_dir / "package/WifiProbe.cpp"
    if not wifi_path.is_file():
        raise PatchError(f"WifiProbe.cpp not found at {wifi_path}")
    wtext = wifi_path.read_text()
    wifi_old = '        uint32_t wantAspm = 0u;\n        PE_parse_boot_argn("wifi-aspm", &wantAspm, sizeof wantAspm);'
    wifi_new = '        uint32_t wantAspm = 1u;\n        PE_parse_boot_argn("wifi-aspm", &wantAspm, sizeof wantAspm);'
    if wifi_new not in wtext:
        if wtext.count(wifi_old) != 1:
            raise PatchError(f"WifiProbe.cpp: expected wifi-aspm anchor once, found {wtext.count(wifi_old)}")
        wtext = wtext.replace(wifi_old, wifi_new, 1)
        wifi_path.write_text(wtext)
    print("patched WifiProbe.cpp: wifi-aspm=1 default")

    edge_path = device_dir / "patches/xnu-12377/sheng-edge-prime-cpu.patch"
    if not edge_path.is_file():
        raise PatchError(f"sheng-edge-prime-cpu.patch not found at {edge_path}")
    etext = edge_path.read_text()
    edge_old = (
        "+\tif (sheng_edge_gold_spill_e == 0 ||\n"
        "+\t    p_pset == PROCESSOR_SET_NULL ||\n"
        "+\t    p_pset->pset_type != PSET_AMP_P ||\n"
        "+\t    thread->sched_pri >= BASEPRI_RTQUEUES ||\n"
        "+\t    !sheng_sched_has_active_gpu_render()) {\n"
        "+\t\treturn false;\n"
        "+\t}\n"
        "+\tconst uint64_t rec_mask = os_atomic_load(&p_pset->recommended_bitmask, relaxed);\n"
        "+\tconst int rec_cpus = bit_count(rec_mask);\n"
        "+\tif (rec_cpus <= 0 || rec_cpus > 4 || (rec_mask & (1ULL << 6)) != 0) {\n"
        "+\t\treturn false;\n"
        "+\t}"
    )
    edge_new = (
        "+\tif (sheng_edge_gold_spill_e == 0 ||\n"
        "+\t    p_pset == PROCESSOR_SET_NULL ||\n"
        "+\t    p_pset->pset_type != PSET_AMP_P ||\n"
        "+\t    thread->sched_pri >= BASEPRI_RTQUEUES ||\n"
        "+\t    false) {\n"
        "+\t\treturn false;\n"
        "+\t}\n"
        "+\tconst uint64_t rec_mask = os_atomic_load(&p_pset->recommended_bitmask, relaxed);\n"
        "+\tconst int rec_cpus = bit_count(rec_mask);\n"
        "+\tif (rec_cpus <= 0) {\n"
        "+\t\treturn false;\n"
        "+\t}"
    )
    if edge_old.count("\n") != edge_new.count("\n"):
        raise PatchError("sheng-edge-prime-cpu.patch replacement line count mismatch")
    if edge_new not in etext:
        if etext.count(edge_old) != 1:
            raise PatchError(
                f"sheng-edge-prime-cpu.patch: expected gold spill anchor once, found {etext.count(edge_old)}"
            )
        etext = etext.replace(edge_old, edge_new, 1)
        edge_path.write_text(etext)
    print("patched sheng-edge-prime-cpu.patch: safe role==0-only A510 spill (edge-pe-spill remains 0)")

    cpu_mem_old = (
        "                      (gGameKneeEnabled && gameKneeActive) ? 1 : 0, pHotMc, gMemThermalActive,\n"
        "                      effPressure, policy.mem_bcm_max_tier)"
    )
    cpu_mem_new = (
        "                      (gGameKneeEnabled && gameKneeActive) ? 1 : 0, pHotMc, gMemThermalActive,\n"
        "                      effPressure >= 3u ? effPressure : 0u, policy.mem_bcm_max_tier)"
    )
    ctext = cpu_path.read_text()
    if cpu_mem_new not in ctext:
        if ctext.count(cpu_mem_old) != 1:
            raise PatchError(
                f"CpuFreqProbe.cpp: expected mem_bcm effPressure anchor once, found {ctext.count(cpu_mem_old)}"
            )
        ctext = ctext.replace(cpu_mem_old, cpu_mem_new, 1)
        cpu_path.write_text(ctext)
    print("patched CpuFreqProbe.cpp: gate mem_bcm effPressure cap to thermal_level >= 3")

    gold_shed_old = "unsigned boostEn = 0, boostMaxC = 95, boostResumeC = 0, memBcmEn = 1, thermalLegacy = 0, eShedEn = 1, goldShedEn = 1, d2ShedTurbo = 0;"
    gold_shed_new = "unsigned boostEn = 0, boostMaxC = 95, boostResumeC = 0, memBcmEn = 1, thermalLegacy = 0, eShedEn = 1, goldShedEn = 0, d2ShedTurbo = 0;"
    ctext = cpu_path.read_text()
    if gold_shed_new not in ctext:
        if ctext.count(gold_shed_old) != 1:
            raise PatchError(
                f"CpuFreqProbe.cpp: expected goldShedEn anchor once, found {ctext.count(gold_shed_old)}"
            )
        ctext = ctext.replace(gold_shed_old, gold_shed_new, 1)
        cpu_path.write_text(ctext)
    print("patched CpuFreqProbe.cpp: goldShedEn=0 default (keep CPU 6 online on desktop)")

    sched_path = device_dir / "package/display/ShengDpu9Sched.inc"
    if not sched_path.is_file():
        raise PatchError(f"ShengDpu9Sched.inc not found at {sched_path}")
    stext = sched_path.read_text()
    sched_old = (
        "        if (e1HaveSurf && &native_adreno_ring_done_lockfree != nullptr) {\n"
        "            uint32_t lfDone[2] = {0, 0}, lfEpoch = 0;\n"
        "            if (native_adreno_ring_done_lockfree(lfDone, &lfEpoch) &&\n"
        "                lfEpoch != ml->desktopGrant.recoveryEpoch)\n"
        "                return false;\n"
        "        }\n"
        "        const uint64_t now = mach_absolute_time();\n"
        "        if (now >= ml->desktopGrant.protectUntilAbs) {\n"
        "            if (outBudgetExpired) *outBudgetExpired = true;\n"
        "            return false;\n"
        "        }"
    )
    sched_new = (
        "        bool lfReady = false;\n"
        "        if (e1HaveSurf && &native_adreno_ring_done_lockfree != nullptr) {\n"
        "            uint32_t lfDone[2] = {0, 0}, lfEpoch = 0;\n"
        "            if (native_adreno_ring_done_lockfree(lfDone, &lfEpoch)) {\n"
        "                if (lfEpoch != ml->desktopGrant.recoveryEpoch)\n"
        "                    return false;\n"
        "                if (gopSurfaceFence && !(e1Flags & ((1u << 0) | (1u << 4))) &&\n"
        "                    (e1SurfTarget[0] != 0u || e1SurfTarget[1] != 0u) &&\n"
        "                    (e1SurfTarget[0] == 0u || int32_t(lfDone[0] - e1SurfTarget[0]) >= 0) &&\n"
        "                    (e1SurfTarget[1] == 0u || int32_t(lfDone[1] - e1SurfTarget[1]) >= 0))\n"
        "                    lfReady = true;\n"
        "            }\n"
        "        }\n"
        "        const uint64_t now = mach_absolute_time();\n"
        "        if (!lfReady && now >= ml->desktopGrant.protectUntilAbs) {\n"
        "            if (outBudgetExpired) *outBudgetExpired = true;\n"
        "            return false;\n"
        "        }"
    )
    if sched_new not in stext:
        if stext.count(sched_old) != 1:
            raise PatchError(
                f"ShengDpu9Sched.inc: expected desktop grant expiry anchor once, found {stext.count(sched_old)}"
            )
        stext = stext.replace(sched_old, sched_new, 1)
        sched_path.write_text(stext)
    print("patched ShengDpu9Sched.inc: keep already-finished desktop GPU frames on cursor arrival")


def _cherry_pick_nativemetal_perf_prs(repo: Path) -> None:
    """Cherry-pick unmerged NativeMetal perf/stability PRs onto the pin."""
    _cherry_pick_pr_specs(
        repo, NATIVEMETAL_PERF_PRS, "NativeMetal", PINNED_SIBLINGS["NativeMetal"]
    )
    _apply_nativemetal_pr154(repo)
    _apply_nativemetal_pr182(repo)
    _ensure_nativemetal_includes(repo)
    _patch_nativemetal_a740_perf(repo)


def _patch_nativemetal_a740_perf(repo: Path) -> None:
    """Enable A740 SYSMEM fast paths, macOS GMEM clear UBWC, and preamble consts."""
    bb_path = repo / "rust/metal-plan/src/batch_builder.rs"
    if not bb_path.is_file():
        raise PatchError(f"batch_builder.rs not found at {bb_path}")
    bb_text = bb_path.read_text()
    bb_replacements = (
        (
            "use native_metal_schema::{attachment_flags, ImageLayout, PixelFormat, ADRENO750_CHIP_ID};",
            "use native_metal_schema::{attachment_flags, ImageLayout, PixelFormat, ADRENO740_CHIP_ID, ADRENO750_CHIP_ID};",
            "ADRENO740_CHIP_ID import",
        ),
        (
            "    if chip_id == ADRENO750_CHIP_ID\n"
            "        && draw_count == 1\n"
            "        && tiles > 1",
            "    if (chip_id == ADRENO750_CHIP_ID || chip_id == ADRENO740_CHIP_ID)\n"
            "        && draw_count == 1\n"
            "        && tiles > 1",
            "A740 1-draw multi-tile SYSMEM",
        ),
        (
            "            if rp.render_width <= 256\n"
            "                && rp.render_height <= 128\n"
            "                && pass_pixels <= 12_288\n"
            "                && draw_count >= 1\n"
            "                && draw_count <= 2\n"
            "            {\n"
            "                return true;\n"
            "            }",
            "            if chip_id == ADRENO740_CHIP_ID\n"
            "                && pass_pixels <= 196_608\n"
            "                && draw_count >= 1\n"
            "                && draw_count <= 6\n"
            "            {\n"
            "                return true;\n"
            "            }\n"
            "            if rp.render_width <= 256\n"
            "                && rp.render_height <= 128\n"
            "                && pass_pixels <= 12_288\n"
            "                && draw_count >= 1\n"
            "                && draw_count <= 2\n"
            "            {\n"
            "                return true;\n"
            "            }",
            "A740 small UI SYSMEM cap",
        ),
        (
            "        } else if chip_id == ADRENO750_CHIP_ID\n"
            "            && tiles == 1\n"
            "            && pass_pixels <= 393_216\n"
            "            && draw_count >= 1\n"
            "            && draw_count <= 6\n"
            "        {\n"
            "            return true;\n"
            "        }",
            "        } else if ((chip_id == ADRENO750_CHIP_ID && pass_pixels <= 393_216)\n"
            "            || (chip_id == ADRENO740_CHIP_ID && pass_pixels <= 196_608))\n"
            "            && tiles == 1\n"
            "            && draw_count >= 1\n"
            "            && draw_count <= 6\n"
            "        {\n"
            "            return true;\n"
            "        }",
            "A740 small FB-fetch SYSMEM fast path",
        ),
        (
            "        && if chip_id == ADRENO750_CHIP_ID {\n"
            "            draw_count <= 96 && !is_linear_heavy_fb_candidate\n"
            "        } else {\n"
            "            draw_count <= 16 && !has_fb_fetch_barrier\n"
            "        };",
            "        && if chip_id == ADRENO750_CHIP_ID {\n"
            "            draw_count <= 96 && !is_linear_heavy_fb_candidate\n"
            "        } else if chip_id == ADRENO740_CHIP_ID {\n"
            "            draw_count <= 48 && !has_fb_fetch_barrier\n"
            "        } else {\n"
            "            draw_count <= 16 && !has_fb_fetch_barrier\n"
            "        };",
            "A740 linear multi-tile UI draw cap 16->48",
        ),
    )
    bb_changed = False
    for old, new, label in bb_replacements:
        if new in bb_text:
            continue
        if bb_text.count(old) != 1:
            raise PatchError(f"batch_builder.rs: expected {label} anchor once, found {bb_text.count(old)}")
        bb_text = bb_text.replace(old, new, 1)
        bb_changed = True
    if bb_changed:
        bb_path.write_text(bb_text)
    print("patched batch_builder.rs: enabled A740 SYSMEM fast paths, small FB-fetch, and linear UI cap 48")

    em_path = repo / "cpp/pm4-a740/src/emitter.cpp"
    if not em_path.is_file():
        raise PatchError(f"emitter.cpp not found at {em_path}")
    em_text = em_path.read_text()
    em_replacements = (
        (
            '        const char *env = std::getenv("NATIVE_METAL_ENABLE_A740_GMEM_CLEAR_UBWC");\n'
            "        if (env && env[0] != '\\0') return env[0] != '0';\n"
            "#if defined(TARGET_OS_IOS) && TARGET_OS_IOS\n"
            "        return true;\n"
            "#else\n"
            "        return false;\n"
            "#endif",
            '        const char *env = std::getenv("NATIVE_METAL_ENABLE_A740_GMEM_CLEAR_UBWC");\n'
            "        if (env && env[0] != '\\0') return env[0] != '0';\n"
            "        return true;",
            "a740_gmem_clear_ubwc_enabled",
        ),
        (
            "    const bool present_only = !force_full_present && limits.emit_ib1_preamble &&\n"
            "        limits.chip_id == NM_ADRENO750_CHIP_ID && hdr.command_count == 1 &&\n"
            "        commands[0].opcode == NM_CMD_PRESENT_SCANOUT;",
            "    const bool present_only = !force_full_present && limits.emit_ib1_preamble &&\n"
            "        (limits.chip_id == NM_ADRENO750_CHIP_ID || limits.chip_id == NM_ADRENO740_CHIP_ID) &&\n"
            "        hdr.command_count == 1 &&\n"
            "        commands[0].opcode == NM_CMD_PRESENT_SCANOUT;",
            "A740 present_only short-present fast path",
        ),
    )
    em_changed = False
    for em_old, em_new, em_label in em_replacements:
        if em_new in em_text:
            continue
        if em_text.count(em_old) != 1:
            raise PatchError(
                f"emitter.cpp: expected {em_label} anchor once, found {em_text.count(em_old)}"
            )
        em_text = em_text.replace(em_old, em_new, 1)
        em_changed = True
    if em_changed:
        em_path.write_text(em_text)
    print("patched emitter.cpp: enabled macOS A740 GMEM clear UBWC and short present_only fast path")

    air_path = repo / "cpp/air-to-nir/src/air_to_nir_cabi.cpp"
    if not air_path.is_file():
        raise PatchError(f"air_to_nir_cabi.cpp not found at {air_path}")
    air_text = air_path.read_text()
    air_old = (
        "    if (!preamble_consts_disabled() &&\n"
        "        (chip_id == NM_AIR_CHIP_ADRENO_750 ||\n"
        "         (chip_id == NM_AIR_CHIP_ADRENO_740 && a740_preamble_consts_enabled()))) {\n"
        "        ctx->dev_info_gfx.props.load_shader_consts_via_preamble = true;\n"
        "    }"
    )
    air_new = (
        "    if (!preamble_consts_disabled() &&\n"
        "        (chip_id == NM_AIR_CHIP_ADRENO_750 ||\n"
        "         chip_id == NM_AIR_CHIP_ADRENO_740)) {\n"
        "        ctx->dev_info_gfx.props.load_shader_consts_via_preamble = true;\n"
        "    }"
    )
    if air_new not in air_text:
        if air_text.count(air_old) != 1:
            raise PatchError(
                f"air_to_nir_cabi.cpp: expected preamble consts anchor once, found {air_text.count(air_old)}"
            )
        air_text = air_text.replace(air_old, air_new, 1)
        air_path.write_text(air_text)
    print("patched air_to_nir_cabi.cpp: enabled load_shader_consts_via_preamble on A740 by default")

    mm_path = repo / "objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm"
    if not mm_path.is_file():
        raise PatchError(f"NativeAdrenoMetalV2.mm not found at {mm_path}")
    mm_text = mm_path.read_text()
    mm_replacements = (
        (
            "    uint64_t usedRoots[128];\n"
            "    const uint32_t nRoots = nm_v2_batch_import_roots(_dev, batch, usedRoots, 128);\n"
            "    if (nRoots > 1 && nRoots <= 128) std::sort(usedRoots, usedRoots + nRoots);\n"
            "    auto used = [&](uint64_t tok) {\n"
            "        return nRoots > 128 || std::binary_search(usedRoots, usedRoots + nRoots, tok);\n"
            "    };\n"
            "    NmV2ImportSeed stackSeeds[128];",
            "    uint64_t usedRoots[512];\n"
            "    const uint32_t nRoots = nm_v2_batch_import_roots(_dev, batch, usedRoots, 512);\n"
            "    if (nRoots > 1 && nRoots <= 512) std::sort(usedRoots, usedRoots + nRoots);\n"
            "    auto used = [&](uint64_t tok) {\n"
            "        return nRoots > 512 || std::binary_search(usedRoots, usedRoots + nRoots, tok);\n"
            "    };\n"
            "    NmV2ImportSeed stackSeeds[512];",
            "usedRoots/stackSeeds 128->512",
        ),
        (
            "        entry.reserved = 0u;\n"
            "        if (heapSeeds.empty() && stackCount < 128u) {",
            "        entry.reserved = 0u;\n"
            "        if (heapSeeds.empty() && stackCount < 512u) {",
            "liveIoSurfaceRoots stackCount cap 128->512",
        ),
        (
            "            entry.reserved = 1u; /* NM_V2_IMPORT_SEED_FLAG_MANAGED_NOCOPY */\n"
            "            if (heapSeeds.empty() && stackCount < 128u) {",
            "            entry.reserved = 1u; /* NM_V2_IMPORT_SEED_FLAG_MANAGED_NOCOPY */\n"
            "            if (heapSeeds.empty() && stackCount < 512u) {",
            "liveNoCopyRoots stackCount cap 128->512",
        ),
        (
            "    const BOOL sScheduledPresentEnabled =\n"
            "        nm_v2_scheduled_present_enabled_for_device(nm_v2_state_chip_id(st), st ? st->_dev : nullptr);",
            "    const BOOL sScheduledPresentEnabled =\n"
            "        nm_v2_scheduled_present_enabled_for_device(nm_v2_state_chip_id(st), st ? st->_dev : nullptr) ||\n"
            "        ([&]() -> BOOL {\n"
            "            if (nm_v2_state_chip_id(st) != NM_ADRENO740_CHIP_ID) return NO;\n"
            "#ifdef NM_V2_HOST_TEST\n"
            "            if (nm_v2_scheduled_present_env_override() >= 0) return NO;\n"
            "#else\n"
            "            static int sA740SchedOv = -1;\n"
            "            static dispatch_once_t sA740SchedOnce;\n"
            "            dispatch_once(&sA740SchedOnce, ^{\n"
            "                sA740SchedOv = nm_v2_scheduled_present_env_override();\n"
            "            });\n"
            "            if (sA740SchedOv >= 0) return NO;\n"
            "#endif\n"
            "            const NSUInteger qPrio = _queue ? [_queue getGPUPriority] : 1u;\n"
            "            return (qPrio != 2u && qPrio != 3u) ? YES : NO;\n"
            "        }());",
            "A740 Ring 0 FIFO scheduledPresent",
        ),
    )
    mm_changed = False
    for mm_old, mm_new, mm_label in mm_replacements:
        if mm_new in mm_text:
            continue
        if mm_text.count(mm_old) != 1:
            raise PatchError(
                f"NativeAdrenoMetalV2.mm: expected {mm_label} anchor once, found {mm_text.count(mm_old)}"
            )
        mm_text = mm_text.replace(mm_old, mm_new, 1)
        mm_changed = True
    if mm_changed:
        mm_path.write_text(mm_text)
    print("patched NativeAdrenoMetalV2.mm: expanded usedRoots/stackSeeds to 512 and enabled A740 Ring 0 FIFO scheduledPresent")


def _apply_nativemetal_pr182(repo: Path) -> None:
    """Apply NativeMetal PR #182 runtime retry loop for pending IOSurface destroys."""
    _git(repo, "fetch", "--no-recurse-submodules", "origin", "refs/pull/182/head")
    fetched = _git(repo, "rev-parse", "FETCH_HEAD")
    if fetched != NATIVEMETAL_PR182_HEAD:
        raise PatchError(
            f"NativeMetal PR #182 head is {fetched}, expected "
            f"{NATIVEMETAL_PR182_HEAD}; upstream PR moved, re-verify before building"
        )
    mm_path = repo / "objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm"
    if not mm_path.is_file():
        raise PatchError(f"NativeAdrenoMetalV2.mm not found at {mm_path}")
    text = mm_path.read_text()
    decl_new = "- (BOOL)_retryPendingDestroyIoSurfaceRoots:(uint32_t *)attempts deadline:(uint64_t *)deadlineNs;\n"
    if decl_new in text:
        print(f"NativeMetal PR #182 already applied")
        return

    replacements = (
        (
            "- (void)_reapPendingDestroyIoSurfaceRoots;\n",
            "- (void)_reapPendingDestroyIoSurfaceRoots;\n" + decl_new,
            1,
            "_retryPendingDestroyIoSurfaceRoots declaration",
        ),
        (
            "- (void)_reapPendingDestroyIoSurfaceRoots {\n",
            "// Called with `_ioSurfaceRootCond` locked by an import that overlaps a root whose destroy answered PENDING. That answer does\n"
            "// not only stand for work the GPU has yet to finish: while another thread submits or frees memory, a destroy is put off to\n"
            "// a fence that did not exist when this thread waited for the GPU, so it can come again right after the wait. Nothing\n"
            "// signals the condition when it ends. Retry until the deadline, and return NO once it has passed.\n"
            "- (BOOL)_retryPendingDestroyIoSurfaceRoots:(uint32_t *)attempts deadline:(uint64_t *)deadlineNs {\n"
            "    static constexpr uint64_t kLimitNs = 2000ULL * 1000ULL * 1000ULL;\n"
            "    const uint64_t nowNs = nm_v2_uptime_ns();\n"
            "    if (*attempts == 0u) *deadlineNs = nowNs + kLimitNs;\n"
            "    if (nowNs >= *deadlineNs) return NO;\n"
            "    const uint64_t remainingNs = *deadlineNs - nowNs;\n"
            "    const uint32_t attempt = (*attempts)++;\n"
            "    [_ioSurfaceRootCond unlock];\n"
            "    if (attempt > 0u) {\n"
            "        if (attempt > 1u) usleep(attempt < 10u ? 100u : 1000u);\n"
            "        if (_dev) (void)nm_v2_device_wait_idle(_dev, remainingNs);\n"
            "    }\n"
            "    [self _reapPendingDestroyIoSurfaceRoots];\n"
            "    [_ioSurfaceRootCond lock];\n"
            "    return YES;\n"
            "}\n\n"
            "- (void)_reapPendingDestroyIoSurfaceRoots {\n",
            1,
            "_retryPendingDestroyIoSurfaceRoots implementation",
        ),
        (
            "    BOOL reapedPendingLease = NO;\n"
            "    BOOL waitedIdleForPendingLease = NO;\n",
            "    uint32_t destroyRetries = 0u;\n"
            "    uint64_t destroyDeadlineNs = 0ULL;\n",
            2,
            "destroy retry local variables",
        ),
        (
            "            if (hasIdlePendingLease) {\n"
            "                if (!reapedPendingLease) {\n"
            "                    reapedPendingLease = YES;\n"
            "                    [_ioSurfaceRootCond unlock];\n"
            "                    [self _reapPendingDestroyIoSurfaceRoots];\n"
            "                    [_ioSurfaceRootCond lock];\n"
            "                    continue;\n"
            "                }\n"
            "                if (!waitedIdleForPendingLease && _dev) {\n"
            "                    waitedIdleForPendingLease = YES;\n"
            "                    NmV2Device *dev = _dev;\n"
            "                    [_ioSurfaceRootCond unlock];\n"
            "                    (void)nm_v2_device_wait_idle(dev, 2000000000ULL);\n"
            "                    [self _reapPendingDestroyIoSurfaceRoots];\n"
            "                    [_ioSurfaceRootCond lock];\n"
            "                    continue;\n"
            "                }\n",
            "            if (hasIdlePendingLease) {\n"
            "                if ([self _retryPendingDestroyIoSurfaceRoots:&destroyRetries deadline:&destroyDeadlineNs]) continue;\n",
            2,
            "hasIdlePendingLease retry loop",
        ),
    )

    for old, new, expected, label in replacements:
        count = text.count(old)
        if count != expected:
            raise PatchError(
                f"NativeAdrenoMetalV2.mm: expected {expected} {label} anchor(s), found {count}"
            )
        text = text.replace(old, new)

    mm_path.write_text(text)
    print(f"applied NativeMetal PR #182 ({NATIVEMETAL_PR182_HEAD}) runtime retry loop")


def _apply_nativemetal_pr154(repo: Path) -> None:
    """Apply NativeMetal PR #154 alongside PR #152 without dropping either cache."""
    _git(repo, "fetch", "--no-recurse-submodules", "origin", "refs/pull/154/head")
    fetched = _git(repo, "rev-parse", "FETCH_HEAD")
    if fetched != NATIVEMETAL_PR154_HEAD:
        raise PatchError(
            f"NativeMetal PR #154 head is {fetched}, expected "
            f"{NATIVEMETAL_PR154_HEAD}; upstream PR moved, re-verify before building"
        )
    parents = _git(repo, "rev-list", "--parents", "-n", "1", fetched).split()
    if len(parents) != 2:
        raise PatchError(
            f"NativeMetal PR #154 head {fetched} has {len(parents) - 1} parents; "
            "expected a single non-merge commit"
        )
    diff_proc = subprocess.run(
        ["git", "-C", str(repo), "diff", f"{fetched}^", fetched, "--", *NATIVEMETAL_PR154_FILES],
        capture_output=True, text=True,
    )
    if diff_proc.returncode != 0 or not diff_proc.stdout:
        raise PatchError("failed to generate diff for NativeMetal PR #154 files")
    apply_proc = subprocess.run(
        ["git", "-C", str(repo), "apply", "--3way", "-"],
        input=diff_proc.stdout, capture_output=True, text=True,
    )
    if apply_proc.returncode != 0:
        detail = (apply_proc.stderr or apply_proc.stdout).strip()
        raise PatchError(f"failed to apply NativeMetal PR #154 files: {detail}")

    mm_path = repo / "objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm"
    if not mm_path.is_file():
        raise PatchError(f"NativeAdrenoMetalV2.mm not found at {mm_path}")
    text = mm_path.read_text()

    replacements = (
        (
            "static std::atomic<uint32_t> sPsoCacheStores{0};\n",
            "static std::atomic<uint32_t> sPsoCacheStores{0};\n"
            "static std::atomic<uint32_t> sPendingDiskCacheWrites{0};\n"
            "static constexpr uint32_t kMaxPendingDiskCacheWrites = 64u;\n"
            "static dispatch_queue_t nm_v2_disk_cache_write_queue(void) {\n"
            "    static dispatch_queue_t sQueue = nil;\n"
            "    static dispatch_once_t sOnce;\n"
            "    dispatch_once(&sOnce, ^{\n"
            "        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(\n"
            "            DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);\n"
            '        sQueue = dispatch_queue_create("org.blu-sharky.NativeAdrenoMetalV2.disk-cache-write", attr);\n'
            "    });\n"
            "    return sQueue;\n"
            "}\n",
            "sPsoCacheStores queue helper",
        ),
        (
            "                    if (ast == NM_AIR_OK && haveKey) {\n"
            "                        nm_v2_air_mem_cache().store(cacheKey, &compiled);\n"
            "                        if (cacheDir) {\n"
            "                            // Persist cold-compiled shaders into writable cacheDir using the exact\n"
            "                            // layout probed by nm_v2_pick_writable_cache_dir() (never touch read-only seedDir).\n"
            "                            (void)nm_air_cache_store_ex(cacheDir, &cacheKey, cacheMetalNaming ? 1 : 0, &compiled);\n"
            "                        }\n"
            "                    }\n",
            "                    if (ast == NM_AIR_OK && haveKey) {\n"
            "                        nm_v2_air_mem_cache().store(cacheKey, &compiled);\n"
            "                        if (cacheDir) {\n"
            "                            // Persist cold-compiled shaders into writable cacheDir using the exact\n"
            "                            // layout probed by nm_v2_pick_writable_cache_dir() (never touch read-only seedDir).\n"
            "#ifdef NM_V2_HOST_TEST\n"
            "                            (void)nm_air_cache_store_ex(cacheDir, &cacheKey, cacheMetalNaming ? 1 : 0, &compiled);\n"
            "#else\n"
            "                            if (sPendingDiskCacheWrites.load(std::memory_order_relaxed) < kMaxPendingDiskCacheWrites) {\n"
            "                                NmAirCompiledShader bgCompiled{};\n"
            "                                if (nm_air_shader_clone(&compiled, &bgCompiled) == NM_AIR_OK) {\n"
            "                                    std::string bgDir(cacheDir);\n"
            "                                    const NmAirCacheKey bgKey = cacheKey;\n"
            "                                    const int bgMetalNaming = cacheMetalNaming ? 1 : 0;\n"
            "                                    sPendingDiskCacheWrites.fetch_add(1u, std::memory_order_relaxed);\n"
            "                                    dispatch_async(nm_v2_disk_cache_write_queue(), ^{\n"
            "                                        (void)nm_air_cache_store_ex(bgDir.c_str(), &bgKey, bgMetalNaming, &bgCompiled);\n"
            "                                        NmAirCompiledShader toFree = bgCompiled;\n"
            "                                        nm_air_shader_free(&toFree);\n"
            "                                        sPendingDiskCacheWrites.fetch_sub(1u, std::memory_order_relaxed);\n"
            "                                    });\n"
            "                                }\n"
            "                            }\n"
            "#endif\n"
            "                        }\n"
            "                    }\n",
            "nm_air_cache_store_ex async offload",
        ),
        (
            "            if (canStore) {\n"
            "                const nm::pso_cache::Status sst = nm::pso_cache::store(\n"
            "                    psoCacheDir, psoCacheMetalNaming != NO, psoDiskKey, psoCompilerRev, storeRec);\n"
            "                if (sst == nm::pso_cache::Status::Stored) {\n"
            "                    sPsoCacheStores.fetch_add(1u, std::memory_order_relaxed);\n"
            "                }\n"
            "            }\n",
            "            if (canStore) {\n"
            "#ifdef NM_V2_HOST_TEST\n"
            "                const nm::pso_cache::Status sst = nm::pso_cache::store(\n"
            "                    psoCacheDir, psoCacheMetalNaming != NO, psoDiskKey, psoCompilerRev, storeRec);\n"
            "                if (sst == nm::pso_cache::Status::Stored) {\n"
            "                    sPsoCacheStores.fetch_add(1u, std::memory_order_relaxed);\n"
            "                }\n"
            "#else\n"
            "                if (sPendingDiskCacheWrites.load(std::memory_order_relaxed) < kMaxPendingDiskCacheWrites) {\n"
            "                    std::string bgDir(psoCacheDir);\n"
            "                    std::string bgRev(psoCompilerRev);\n"
            "                    const nm::pso_cache::Key bgKey = psoDiskKey;\n"
            "                    const bool bgMetalNaming = (psoCacheMetalNaming != NO);\n"
            "                    auto bgRec = std::make_shared<nm::pso_cache::Record>(storeRec);\n"
            "                    sPendingDiskCacheWrites.fetch_add(1u, std::memory_order_relaxed);\n"
            "                    dispatch_async(nm_v2_disk_cache_write_queue(), ^{\n"
            "                        const nm::pso_cache::Status sst = nm::pso_cache::store(\n"
            "                            bgDir.c_str(), bgMetalNaming, bgKey, bgRev.c_str(), *bgRec);\n"
            "                        if (sst == nm::pso_cache::Status::Stored) {\n"
            "                            sPsoCacheStores.fetch_add(1u, std::memory_order_relaxed);\n"
            "                        }\n"
            "                        sPendingDiskCacheWrites.fetch_sub(1u, std::memory_order_relaxed);\n"
            "                    });\n"
            "                }\n"
            "#endif\n"
            "            }\n",
            "nm::pso_cache::store async offload",
        ),
    )

    for old, new, label in replacements:
        if text.count(old) != 1:
            raise PatchError(
                f"NativeAdrenoMetalV2.mm: expected {label} anchor once, "
                f"found {text.count(old)}"
            )
        text = text.replace(old, new, 1)

    mm_path.write_text(text)
    print(f"applied NativeMetal PR #154 ({NATIVEMETAL_PR154_HEAD}) alongside PR #152")


def _ensure_nativemetal_includes(repo: Path) -> None:
    """PR #152 uses std::list/std::map without including them (build #7)."""
    path = repo / "objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm"
    if not path.is_file():
        raise PatchError(f"NativeAdrenoMetalV2.mm not found at {path}")
    text = path.read_text()
    missing = [
        header for header in ("list", "map")
        if f"#include <{header}>" not in text
        and f"#import <{header}>" not in text
    ]
    if missing:
        lines = text.splitlines(keepends=True)
        insert_at = None
        for index, line in enumerate(lines):
            if re.match(r"\s*#\s*(?:include|import)\b", line):
                insert_at = index + 1
            elif insert_at is not None and line.strip():
                break
        if insert_at is None:
            raise PatchError(
                "NativeAdrenoMetalV2.mm: no include block to extend"
            )
        lines[insert_at:insert_at] = [
            f"#include <{header}>\n" for header in missing
        ]
        text = "".join(lines)
        path.write_text(text)
    for header in ("list", "map"):
        if f"#include <{header}>" not in text:
            raise PatchError(
                f"NativeAdrenoMetalV2.mm: missing #include <{header}>"
            )
    print("ensured NativeAdrenoMetalV2.mm includes <list> and <map>")


def compute_geometry(userdata: dict, partition_gib: int, partition_first_lba: int | None = None, partition_last_lba: int | None = None) -> dict:
    if partition_gib < MIN_PARTITION_GIB:
        raise PatchError(
            f"partition size {partition_gib} GiB is too small; need at least "
            f"{MIN_PARTITION_GIB} GiB (16.4 GiB root images + logs/headroom)"
        )
    try:
        first = int(userdata["first_lba"])
        last = int(userdata["last_lba"])
        sector = int(userdata.get("lba_bytes", 4096))
    except (KeyError, TypeError, ValueError) as exc:
        raise PatchError("board.toml [userdata] needs integer first_lba/last_lba/lba_bytes") from exc
    if sector <= 0 or MIB % sector:
        raise PatchError(f"unsupported lba_bytes {sector} for 1 MiB alignment")
    align = MIB // sector
    if align <= 0:
        raise PatchError(f"lba_bytes {sector} is too large")
    # This fork's tablet keeps its pre-existing 113.13 GiB unixnu partition
    # (GPT sectors 34350592..64007162, verified with sgdisk). The package
    # workflow cannot pass exact LBAs yet, so a 113 GiB build on this fork
    # means that exact partition rather than a whole-GiB approximation.
    if partition_gib == 113 and partition_first_lba is None and partition_last_lba is None:
        partition_first_lba = 34350592
        partition_last_lba = 64007162
    # Expanded layout: Android userdata 40 GiB (sectors 3094784..13580543),
    # unixnu takes the rest (13580544..64007162, 192.31 GiB). A 192 GiB
    # build on this fork means that exact partition.
    if partition_gib == 192 and partition_first_lba is None and partition_last_lba is None:
        partition_first_lba = 13580544
        partition_last_lba = 64007162
    if (partition_first_lba is None) != (partition_last_lba is None):
        raise PatchError("partition first and last LBA must be supplied together")
    if partition_first_lba is not None and partition_last_lba is not None:
        start = partition_first_lba
        end = partition_last_lba
        if end < start:
            raise PatchError("partition last LBA is before first LBA")
        size_bytes = (end - start + 1) * sector
        if size_bytes < MIN_PARTITION_GIB * GIB:
            raise PatchError(
                f"partition size {size_bytes} bytes is too small; need at least "
                f"{MIN_PARTITION_GIB} GiB (16.4 GiB root images + logs/headroom)"
            )
    else:
        end = ((last + 1) // align) * align - 1
        size_bytes = partition_gib * GIB
        if size_bytes % sector:
            raise PatchError("partition size is not aligned to lba_bytes")
        start = end + 1 - size_bytes // sector
    if start <= first or (start - first) * sector < MIB:
        raise PatchError(
            f"{partition_gib} GiB unixnu partition leaves no usable userdata "
            f"(original userdata {first}..{last})"
        )
    return {
        "old_userdata_first_lba": first,
        "old_userdata_last_lba": last,
        "lba_bytes": sector,
        "unixnu_first_lba": start,
        "unixnu_last_lba": end,
        "unixnu_bytes": size_bytes,
        "new_userdata_end_lba": start - 1,
        "new_userdata_bytes": (start - first) * sector,
    }


def patch_board_text(text: str, first_lba: int, last_lba: int, data_gib: int) -> str:
    lines = text.splitlines(keepends=True)
    section = None
    seen_first = seen_last = seen_data = 0
    out: list[str] = []

    for raw in lines:
        newline = "\n" if raw.endswith("\n") else ""
        body = raw[:-1] if raw.endswith("\n") else raw
        stripped = body.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            header = stripped[1:-1].strip()
            if len(header) >= 2 and header[0] == '"' and header[-1] == '"' and header.count('"') == 2:
                header = header[1:-1]
            section = header
        if section == "userdata":
            match = re.match(r'^(\s*)"?first_lba"?\s*=\s*\d+(.*)$', body)
            if match:
                body = f'{match.group(1)}"first_lba" = {first_lba}{match.group(2)}'
                seen_first += 1
            else:
                match = re.match(r'^(\s*)"?last_lba"?\s*=\s*\d+(.*)$', body)
                if match:
                    body = f'{match.group(1)}"last_lba" = {last_lba}{match.group(2)}'
                    seen_last += 1
        match = re.match(r'^(\s*)"?data_gib"?\s*=\s*\d+(.*)$', body)
        if match:
            body = f'{match.group(1)}"data_gib" = {data_gib}{match.group(2)}'
            seen_data += 1
        out.append(body + newline)

    if seen_first != 1 or seen_last != 1:
        raise PatchError(
            f"board.toml: expected one first_lba and last_lba in [userdata], "
            f"found first={seen_first} last={seen_last}"
        )
    if seen_data < 1:
        raise PatchError("board.toml: no data_gib entries found to update")
    text = "".join(out)
    # Account repair: after fingerprint enrollment on existing Data,
    # aks_unwrap_key (selector 11) fails with kIOReturnNotPermitted and
    # Apple Account update/sign-out spin forever. Use the hardware-verified
    # existing-Data variant from issue #350: omit aks-sls and disable the
    # optional software keybag. Temporary-boot test before flashing.
    aks_anchor = '"aks=1", "aks-sls=3", "aks-data-identity=1", "aks-keybag=1"'
    aks_repair = '"aks=1", "aks-data-identity=1", "aks-keybag=0"'
    if text.count(aks_anchor) != 1:
        raise PatchError("board.toml: expected fixed AKS args anchor exactly once")
    text = text.replace(aks_anchor, aks_repair, 1)
    print("patched AKS args for account repair: omit aks-sls, aks-keybag=0")
    tb_old = '"ca-triple-buffer=1"'
    tb_new = '"ca-triple-buffer=0"'
    if text.count(tb_old) != 1:
        raise PatchError(f"board.toml: expected {tb_old} once, found {text.count(tb_old)}")
    text = text.replace(tb_old, tb_new, 1)
    print("patched board.toml: ca-triple-buffer=0 to remove forced +2 frame latency")
    return text


def patch_root_layout_text(text: str) -> str:
    old = 'static const char wanted[] = "userdata";'
    new = 'static const char wanted[] = "unixnu";'
    if text.count(old) == 1:
        return text.replace(old, new, 1)
    if text.count(new) == 1 and old not in text:
        return text  # idempotent rerun on an already patched tree
    raise PatchError(
        'RootLayout.h: expected exactly one `static const char wanted[] = "userdata";` line'
    )


def apply_patch(device_dir: Path, partition_gib: int, data_gib: int | None = None, partition_first_lba: int | None = None, partition_last_lba: int | None = None,
                *, output: dict | None = None) -> dict:
    device_dir = device_dir.resolve()
    pin_checkouts(device_dir)
    board_path = device_dir / "board.toml"
    root_layout_path = device_dir / "drivers/ShengUfs/RootLayout.h"
    if not board_path.is_file():
        raise PatchError(f"board.toml not found under {device_dir}")
    if not root_layout_path.is_file():
        raise PatchError(f"ShengUfs RootLayout.h not found at {root_layout_path}")

    try:
        board = tomllib.loads(board_path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise PatchError(f"cannot parse {board_path}: {exc}") from exc
    userdata = board.get("userdata")
    if not isinstance(userdata, dict):
        raise PatchError("board.toml has no [userdata] section")

    geometry = compute_geometry(userdata, partition_gib, partition_first_lba, partition_last_lba)
    if data_gib is None:
        data_gib = partition_gib - ROOT_RESERVE_GIB
    if not isinstance(data_gib, int) or isinstance(data_gib, bool):
        raise PatchError("data_gib must be an integer")
    if data_gib < MIN_DATA_GIB:
        raise PatchError(f"data_gib {data_gib} GiB is too small; need at least {MIN_DATA_GIB} GiB")
    if data_gib > 1024:
        raise PatchError("data_gib exceeds the supported maximum of 1024 GiB")
    if partition_gib - data_gib < ROOT_RESERVE_GIB:
        raise PatchError(
            f"partition {partition_gib} GiB with data_gib {data_gib} GiB leaves "
            f"{partition_gib - data_gib} GiB, less than the {ROOT_RESERVE_GIB} GiB reserve "
            "for root images, logs and headroom"
        )

    board_text = patch_board_text(
        board_path.read_text(),
        geometry["unixnu_first_lba"],
        geometry["unixnu_last_lba"],
        data_gib,
    )
    root_text = patch_root_layout_text(root_layout_path.read_text())

    # Validate the patched TOML before writing either file.
    try:
        patched = tomllib.loads(board_text)
    except tomllib.TOMLDecodeError as exc:
        raise PatchError(f"patched board.toml is invalid: {exc}") from exc
    if int(patched["userdata"]["first_lba"]) != geometry["unixnu_first_lba"]:
        raise PatchError("patched board.toml first_lba validation failed")
    if int(patched["userdata"]["last_lba"]) != geometry["unixnu_last_lba"]:
        raise PatchError("patched board.toml last_lba validation failed")
    value = patched.get("payload", {}).get("runtime", {}).get("data_gib")
    if value is not None and value != data_gib:
        raise PatchError("patched board.toml data_gib validation failed")
    macos = patched.get("os_overrides", {}).get("macos-27.3-26C5035r", {})
    value = macos.get("payload", {}).get("runtime", {}).get("data_gib")
    if value is not None and value != data_gib:
        raise PatchError("patched macOS data_gib validation failed")

    # Check GitHub output format early too.
    report = {
        "device_dir": str(device_dir),
        "partition_gib": partition_gib,
        "data_gib": data_gib,
        **geometry,
    }

    root_layout_path.write_text(root_text)
    board_path.write_text(board_text)

    if output is not None:
        output.append(report)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("device", type=Path, help="fresh UniXNU-sheng checkout")
    ap.add_argument("--partition-gib", type=int, required=True, help="new unixnu GPT partition size in GiB")
    ap.add_argument("--partition-first-lba", type=int, default=None,
                    help="exact first LBA of an existing unixnu GPT partition; use with --partition-last-lba")
    ap.add_argument("--partition-last-lba", type=int, default=None,
                    help="exact last LBA of an existing unixnu GPT partition; use with --partition-first-lba")
    ap.add_argument("--data-gib", type=int, default=None,
                    help=f"Data seed size in GiB (default: partition - {ROOT_RESERVE_GIB})")
    ap.add_argument("--report", type=Path, help="write patch report JSON here")
    ap.add_argument("--github-output", type=Path, help="append key=value workflow outputs to this file")
    args = ap.parse_args(argv)

    try:
        report = apply_patch(args.device, args.partition_gib, args.data_gib, args.partition_first_lba, args.partition_last_lba)
    except (PatchError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    if args.github_output:
        args.github_output.parent.mkdir(parents=True, exist_ok=True)
        with args.github_output.open("a") as out:
            for key in (
                "partition_gib", "data_gib", "unixnu_first_lba", "unixnu_last_lba",
                "unixnu_bytes", "new_userdata_end_lba", "new_userdata_bytes",
            ):
                out.write(f"{key}={report[key]}\n")
    print(
        f"patched {report['device_dir']}: unixnu LBA "
        f"{report['unixnu_first_lba']}..{report['unixnu_last_lba']} "
        f"({report['partition_gib']} GiB), data_gib={report['data_gib']}, "
        f"remaining userdata {report['new_userdata_bytes'] / GIB:.3f} GiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
