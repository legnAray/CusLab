import argparse
import os
import re
import shutil
from typing import List


def parse_args():
    ap = argparse.ArgumentParser(description="Delete run folders under logs/*/* whose ckpt max step < threshold.")
    ap.add_argument("root", nargs="?", default="logs", help="logs 根目录（默认: ./logs）")
    ap.add_argument(
        "-t", "--threshold", type=int, default=500, help="阈值步数，最大 ckpt 步数小于该值则删除（默认: 500）"
    )
    ap.add_argument("--pattern", default=r"ckpt_(\d+)\.pt", help=r"ckpt 文件名正则（默认: ckpt_(\\d+)\\.pt）")
    ap.add_argument("-e", "--execute", action="store_true", help="实际执行删除（默认只打印将删除哪些目录）")
    ap.add_argument("--keep-missing", action="store_true", help="没有 ckpt 文件或 ckpt 目录为空时保留（默认删除）")
    return ap.parse_args()


def max_step_in_ckpt(ckpt_dir: str, rx: re.Pattern) -> int:
    max_step = -1
    try:
        for name in os.listdir(ckpt_dir):
            m = rx.fullmatch(name)
            if m:
                try:
                    step = int(m.group(1))
                    if step > max_step:
                        max_step = step
                except ValueError:
                    pass
    except FileNotFoundError:
        return -1
    # -1 means no matching ckpt files; return 0 so it is treated as "below threshold".
    return 0 if max_step < 0 else max_step


def main():
    args = parse_args()
    root = os.path.abspath(args.root)
    rx = re.compile(args.pattern)
    to_delete: List[str] = []

    # Do not follow symlinks to avoid re-traversing aliases like "latest -> …".
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Only treat directories containing a "ckpt" subdir as a run directory.
        if "ckpt" not in dirnames:
            continue
        run_dir = dirpath
        ckpt_dir = os.path.join(run_dir, "ckpt")

        # Skip if run_dir itself is a symlink (usually not the case).
        if os.path.islink(run_dir):
            continue

        # Compute the max ckpt step for this run.
        max_step = max_step_in_ckpt(ckpt_dir, rx)

        if max_step == 0 and args.keep_missing:
            print(f"KEEP   (no ckpt & --keep-missing): {run_dir}")
            continue

        if max_step < args.threshold:
            print(f"DELETE (max {max_step} < {args.threshold}): {run_dir}")
            to_delete.append(run_dir)
        else:
            print(f"KEEP   (max {max_step} >= {args.threshold}): {run_dir}")

        # Do not descend into this run's subdirectories (optional).
        # Rewrite dirnames to avoid walking into ckpt/info.
        dirnames[:] = []

    if not to_delete:
        print("\nNo directories meet the deletion criteria.")
        return

    if args.execute:
        for d in to_delete:
            shutil.rmtree(d)
        print(f"\nDeleted {len(to_delete)} run directorie(s).")
    else:
        print("\n[DRY-RUN] Add -e or --execute to actually delete them.")


if __name__ == "__main__":
    main()
