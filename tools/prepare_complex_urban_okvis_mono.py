#!/usr/bin/env python3
"""
Prepare Complex Urban Dataset (urban*_euroc_format) for OKVIS2/OKVIS2-X runs.

Problem this fixes:
- cam0/data.csv in some conversions contains only timestamps (no filename column).
- imu0/data.csv may contain 17 columns:
  [timestamp, qx, qy, qz, qw, ex, ey, ez, gx, gy, gz, ax, ay, az, mx, my, mz]
  but OKVIS readers expect:
  [timestamp, gx, gy, gz, ax, ay, az]

This script:
- Regenerates cam0/data.csv from filenames in cam0/data (timestamp.png).
- Optional stereo mode:
  - Regenerates cam1/data.csv.
  - If cam1/data is missing, auto-populates it from a detected `stereo_right` folder.
  - Uses timestamp intersection of cam0/cam1 for deterministic stereo sync.
- Converts imu0/data.csv to EuRoC-like 7-column format (gyro+acc only).
- Creates .bak backups next to the original files (unless --no-backup).
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
from typing import Dict, Iterable, List, Optional, Set, Tuple


def _backup(path: str, *, no_backup: bool) -> None:
    if no_backup:
        return
    bak = path + ".bak"
    if os.path.exists(bak):
        return
    shutil.copy2(path, bak)


def _sorted_cam_images(cam_data_dir: str) -> List[Tuple[str, str]]:
    """Return list of (timestamp_ns, filename) sorted by timestamp."""
    imgs = glob.glob(os.path.join(cam_data_dir, "*"))
    pairs: List[Tuple[str, str]] = []
    for p in imgs:
        base = os.path.basename(p)
        stem, ext = os.path.splitext(base)
        if not stem.isdigit():
            continue
        pairs.append((stem, base))
    pairs.sort(key=lambda x: int(x[0]))
    return pairs


def _pairs_to_map(pairs: List[Tuple[str, str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ts, fn in pairs:
        out[ts] = fn
    return out


def _write_cam_csv(cam_dir: str, pairs: List[Tuple[str, str]], *, no_backup: bool) -> None:
    csv_path = os.path.join(cam_dir, "data.csv")
    if os.path.exists(csv_path):
        _backup(csv_path, no_backup=no_backup)

    tmp = csv_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("#timestamp[ns],filename\n")
        for ts, fn in pairs:
            f.write(f"{ts},{fn}\n")
    os.replace(tmp, csv_path)


def rewrite_cam_csv(dataset_root: str, cam_idx: int, *, no_backup: bool) -> List[Tuple[str, str]]:
    cam_dir = os.path.join(dataset_root, f"cam{cam_idx}")
    cam_data_dir = os.path.join(cam_dir, "data")
    if not os.path.isdir(cam_data_dir):
        raise FileNotFoundError(f"Missing directory: {cam_data_dir}")

    pairs = _sorted_cam_images(cam_data_dir)
    if not pairs:
        raise RuntimeError(f"No timestamp-named images found in: {cam_data_dir}")

    _write_cam_csv(cam_dir, pairs, no_backup=no_backup)
    return pairs


def _link_or_copy(src: str, dst: str, *, force_copy: bool) -> None:
    if os.path.exists(dst):
        return
    if force_copy:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def _find_stereo_right_dir(dataset_root: str) -> Optional[str]:
    dataset_root = os.path.abspath(dataset_root)
    p0 = dataset_root
    p1 = os.path.dirname(p0)
    p2 = os.path.dirname(p1)

    candidates: List[str] = []
    patterns = [
        os.path.join(p0, "image", "stereo_right"),
        os.path.join(p1, "image", "stereo_right"),
        os.path.join(p1, "*", "image", "stereo_right"),
        os.path.join(p2, "*", "image", "stereo_right"),
        os.path.join(p2, "*_img", "*", "image", "stereo_right"),
    ]
    for pat in patterns:
        candidates.extend(glob.glob(pat))
    for cand in candidates:
        if os.path.isdir(cand) and _sorted_cam_images(cand):
            return os.path.abspath(cand)
    return None


def _populate_cam1_from_source(
    dataset_root: str,
    right_source_dir: str,
    left_timestamps: Set[str],
    *,
    force_copy: bool,
) -> int:
    cam1_data_dir = os.path.join(dataset_root, "cam1", "data")
    os.makedirs(cam1_data_dir, exist_ok=True)

    staged = 0
    for ts, fn in _sorted_cam_images(right_source_dir):
        if ts not in left_timestamps:
            continue
        src = os.path.join(right_source_dir, fn)
        dst = os.path.join(cam1_data_dir, fn)
        if not os.path.exists(dst):
            _link_or_copy(src, dst, force_copy=force_copy)
            staged += 1
    return staged


def prepare_stereo_csv(
    dataset_root: str,
    right_images_dir: Optional[str],
    *,
    no_backup: bool,
    force_copy_cam1: bool,
) -> Tuple[int, int, int]:
    cam0_pairs = rewrite_cam_csv(dataset_root, 0, no_backup=no_backup)
    cam0_map = _pairs_to_map(cam0_pairs)
    left_timestamps = set(cam0_map.keys())

    cam1_data_dir = os.path.join(dataset_root, "cam1", "data")
    if not os.path.isdir(cam1_data_dir) or not _sorted_cam_images(cam1_data_dir):
        source = os.path.abspath(right_images_dir) if right_images_dir else _find_stereo_right_dir(dataset_root)
        if not source:
            raise RuntimeError(
                "Stereo requested but cam1/data is missing and no stereo_right source was found. "
                "Pass --right-images-dir explicitly."
            )
        _populate_cam1_from_source(
            dataset_root,
            source,
            left_timestamps,
            force_copy=force_copy_cam1,
        )

    cam1_pairs = _sorted_cam_images(cam1_data_dir)
    if not cam1_pairs:
        raise RuntimeError(f"No timestamp-named images found in: {cam1_data_dir}")
    cam1_map = _pairs_to_map(cam1_pairs)

    common = sorted(set(cam0_map.keys()).intersection(cam1_map.keys()), key=int)
    if not common:
        raise RuntimeError("No common timestamps between cam0/data and cam1/data.")

    cam0_common = [(ts, cam0_map[ts]) for ts in common]
    cam1_common = [(ts, cam1_map[ts]) for ts in common]

    _write_cam_csv(os.path.join(dataset_root, "cam0"), cam0_common, no_backup=no_backup)
    _write_cam_csv(os.path.join(dataset_root, "cam1"), cam1_common, no_backup=no_backup)

    return len(cam0_common), len(cam1_common), len(common)


def convert_imu_csv(dataset_root: str, *, no_backup: bool) -> None:
    imu_csv = os.path.join(dataset_root, "imu0", "data.csv")
    if not os.path.exists(imu_csv):
        raise FileNotFoundError(f"Missing file: {imu_csv}")

    # Read a few lines to determine format.
    with open(imu_csv, "r", encoding="utf-8") as f:
        first = f.readline().strip()
        # If there's a header, keep it but still detect by first data line.
        if first.startswith("#") or first.lower().startswith("timestamp"):
            header = first
            second = f.readline().strip()
            sample = second
            has_header = True
        else:
            header = ""
            sample = first
            has_header = False

    cols = sample.split(",") if sample else []
    if len(cols) == 7:
        # Already OKVIS/EuRoC-like: timestamp + 6 values.
        return

    if len(cols) != 17:
        raise RuntimeError(
            f"Unexpected imu0/data.csv format. Expected 7 or 17 columns, got {len(cols)}.\n"
            f"Sample line: {sample[:200]}"
        )

    _backup(imu_csv, no_backup=no_backup)

    tmp = imu_csv + ".tmp"
    with open(imu_csv, "r", encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        fout.write("#timestamp[ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n")
        for line in fin:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#") or line.lower().startswith("timestamp"):
                continue
            parts = line.split(",")
            if len(parts) < 17:
                continue
            ts = parts[0]
            # Given format:
            # [ts, qx,qy,qz,qw, ex,ey,ez, gx,gy,gz, ax,ay,az, mx,my,mz]
            gx, gy, gz = parts[8], parts[9], parts[10]
            ax, ay, az = parts[11], parts[12], parts[13]
            fout.write(f"{ts},{gx},{gy},{gz},{ax},{ay},{az}\n")
    os.replace(tmp, imu_csv)


def main(argv: Iterable[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root", help="Path to dataset root (contains cam0/, imu0/, ...)")
    ap.add_argument("--encoder-csv", default="", help="Optional path to Complex-Urban sensor_data/encoder.csv to generate wheel0/data.csv") # hyunho, 2025-12-29: add encoder-csv argument
    ap.add_argument("--stereo", action="store_true", help="Prepare stereo (cam0+cam1) CSVs.")
    ap.add_argument(
        "--right-images-dir",
        default="",
        help="Optional source folder for right images (e.g. .../image/stereo_right). "
             "Used only when --stereo and cam1/data is missing.",
    )
    ap.add_argument(
        "--copy-cam1",
        action="store_true",
        help="Copy right images into cam1/data (default: try hardlink/symlink first).",
    )
    ap.add_argument("--no-backup", action="store_true", help="Do not create .bak backups")
    args = ap.parse_args(list(argv))

    root = os.path.abspath(args.dataset_root)
    if not os.path.isdir(root):
        raise FileNotFoundError(root)

    if args.stereo:
        n0, n1, n_common = prepare_stereo_csv(
            root,
            args.right_images_dir if args.right_images_dir else None,
            no_backup=args.no_backup,
            force_copy_cam1=args.copy_cam1,
        )
    else:
        cam0_pairs = rewrite_cam_csv(root, 0, no_backup=args.no_backup)
        n0 = len(cam0_pairs)
        n1 = 0
        n_common = 0

    convert_imu_csv(root, no_backup=args.no_backup)

    # hyunho, 2025-12-29: generate wheel0/data.csv from encoder.csv
    if args.encoder_csv:
        enc_in = os.path.abspath(args.encoder_csv)
        if not os.path.exists(enc_in):
            raise FileNotFoundError(enc_in)
        wheel0_dir = os.path.join(root, "wheel0")
        os.makedirs(wheel0_dir, exist_ok=True)
        out_csv = os.path.join(wheel0_dir, "data.csv")
        if os.path.exists(out_csv):
            _backup(out_csv, no_backup=args.no_backup)
        tmp = out_csv + ".tmp"
        with open(enc_in, "r", encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
            fout.write("#timestamp[ns],left_count,right_count\n")
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#") or "timestamp" in line.lower():
                    continue
                parts = line.split(",")
                if len(parts) < 3:
                    continue
                ts, l, r = parts[0], parts[1], parts[2]
                fout.write(f"{ts},{l},{r}\n")
        os.replace(tmp, out_csv)

    if args.stereo:
        print("OKVIS stereo preparation done.")
        print(f"- cam0/data.csv: regenerated (common timestamps), frames={n0}")
        print(f"- cam1/data.csv: regenerated (common timestamps), frames={n1}")
        print(f"- stereo synced common timestamps: {n_common}")
    else:
        print("OKVIS mono preparation done.")
        print(f"- cam0/data.csv: regenerated from cam0/data/*, frames={n0}")
    print(f"- imu0/data.csv: converted to 7-column gyro+acc format (if originally 17 columns)")
    # hyunho, 2025-12-29: print wheel0/data.csv if generated
    if args.encoder_csv:
        print(f"- wheel0/data.csv: generated from {enc_in}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

