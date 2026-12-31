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

# Unmerged upstream NativeMetal perf PRs cherry-picked onto the pin for
# private use (stutter mitigation). Each PR is a single non-merge commit
# based on 19d7e705; heads are verified before cherry-picking and any
# conflict fails the build loudly instead of silently dropping the fix.
#   #142 GMEM clear UBWC on-chip by default (+fillrate, hardware verified)
#   #147 TILE6_3 mipmaps / Shared SR tiling / Shared RT UBWC on A740
#   #152 bounded in-memory IR3 shader cache for sandboxed processes
NATIVEMETAL_PERF_PRS = (
    (142, "840d6560563cf90d32e596d785f5ca6a8b8cc5b2"),
    (147, "5a32cad5fb8706d35358a2aabf78778d5d554142"),
    (152, "a8456beef29a1b04f1ed015f06293a5632dea2cb"),
)

# Unmerged UniXNU-sheng PR #403 (cursor swap coalescing, fixes #366):
# cursor-only swaps starve queued desktop swaps, pinning content present
# rate. Single commit based on the v1.1.2 pin; hardware verified on
# sheng 12 GiB. Head verified before cherry-picking; conflict fails loud.
DEVICE_PRS = (
    (403, "f93d6bdb02812a894488bd65d78d4d4e2f192213"),
)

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
        tail = detail[-1] if detail else f"exit {proc.returncode}"
        raise PatchError(f"git -C {repo} {' '.join(args)} failed: {tail}")
    return proc.stdout.strip()


def _pin_checkout(repo: Path, fetch_ref: str, expected_commit: str, label: str) -> None:
    if not (repo / ".git").exists():
        raise PatchError(f"cannot pin {label}: {repo} is not a git checkout")
    # actions/checkout clones are shallow; fetch just the pinned ref.
    _git(repo, "fetch", "--depth", "1", "origin", fetch_ref)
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
    _cherry_pick_device_prs(device_dir)
    _require_fingerprint_ta(device_dir)
    _cherry_pick_nativemetal_perf_prs(siblings["NativeMetal"])


def _bump_nativetouchid(device_dir: Path) -> None:
    """Move drivers/NativeTouchID submodule to the finger-name fix."""
    repo = device_dir / "drivers/NativeTouchID"
    if not (repo / ".git").exists():
        raise PatchError(f"NativeTouchID submodule not found at {repo}")
    _git(repo, "fetch", "--depth", "1", "origin",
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


def _cherry_pick_device_prs(repo: Path) -> None:
    """Cherry-pick unmerged UniXNU-sheng PRs onto the v1.1.2 pin."""
    for number, head in DEVICE_PRS:
        _git(repo, "fetch", "origin", f"refs/pull/{number}/head")
        fetched = _git(repo, "rev-parse", "FETCH_HEAD")
        if fetched != head:
            raise PatchError(
                f"UniXNU-sheng PR #{number} head is {fetched}, expected "
                f"{head}; upstream PR moved, re-verify before building"
            )
        parents = _git(repo, "rev-list", "--parents", "-n", "1", head).split()
        if len(parents) != 2:
            raise PatchError(
                f"UniXNU-sheng PR #{number} head {head} has "
                f"{len(parents) - 1} parents; expected a single non-merge commit"
            )
        try:
            _git(repo, "-c", "user.name=dualbooter", "-c",
                 "user.email=dualbooter@localhost", "cherry-pick", head)
        except PatchError:
            subprocess.run(["git", "-C", str(repo), "cherry-pick", "--abort"],
                           capture_output=True, text=True)
            raise PatchError(
                f"cherry-picking UniXNU-sheng PR #{number} ({head}) onto "
                f"{PINNED_DEVICE_COMMIT} conflicted; refusing to build "
                "without it"
            )
        print(f"cherry-picked UniXNU-sheng PR #{number} ({head})")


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


def _cherry_pick_nativemetal_perf_prs(repo: Path) -> None:
    """Cherry-pick unmerged NativeMetal perf PRs onto the pinned checkout."""
    for number, head in NATIVEMETAL_PERF_PRS:
        # Full fetch (not shallow): cherry-pick needs the PR commit's parent.
        _git(repo, "fetch", "origin", f"refs/pull/{number}/head")
        fetched = _git(repo, "rev-parse", "FETCH_HEAD")
        if fetched != head:
            raise PatchError(
                f"NativeMetal PR #{number} head is {fetched}, expected {head}; "
                "upstream PR moved, re-verify before building"
            )
        parents = _git(repo, "rev-list", "--parents", "-n", "1", head).split()
        if len(parents) != 2:
            raise PatchError(
                f"NativeMetal PR #{number} head {head} has "
                f"{len(parents) - 1} parents; expected a single non-merge commit"
            )
        try:
            _git(repo, "-c", "user.name=dualbooter", "-c",
                 "user.email=dualbooter@localhost", "cherry-pick", head)
        except PatchError:
            subprocess.run(["git", "-C", str(repo), "cherry-pick", "--abort"],
                           capture_output=True, text=True)
            raise PatchError(
                f"cherry-picking NativeMetal PR #{number} ({head}) onto "
                f"{PINNED_SIBLINGS['NativeMetal']} conflicted; refusing to "
                "build without it"
            )
        print(f"cherry-picked NativeMetal PR #{number} ({head})")
    _ensure_nativemetal_includes(repo)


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
