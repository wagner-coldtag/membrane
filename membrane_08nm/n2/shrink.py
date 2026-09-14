"""
shrink_profiles.py
====================

Utility to shrink LAMMPS `fix ave/chunk` density-profile output files
(profile_equil.dat / profile_run.dat, or <species>_profile_*.dat) by
averaging together consecutive time-blocks in groups of N.

This does NOT change the file format -- the output is still a valid
ave/chunk-style file (comment header + repeating
"<timestep> <n_chunks> [<total_count>]" blocks), just with far fewer,
pre-averaged blocks. Your existing Streamlit app's parse_chunk_profile()
/ get_profile_in_window() code reads it exactly the same way, just
faster and with a much smaller file on disk.

HOW AVERAGING WORKS
--------------------
- Blocks are grouped in the order they appear in the file (i.e. in time
  order), N at a time. A trailing partial group (fewer than N blocks
  left at the end of the file) is still averaged over whatever remains
  -- nothing is silently dropped.
- The averaged block's timestep = mean of the group's original
  timesteps, rounded to the nearest integer (LAMMPS timesteps are ints).
- Any optional extra header field (e.g. a total-count column some
  ave/chunk setups include) is averaged the same way.
- Every per-chunk data column, including the coordinate column(s), is
  averaged across the group. Coordinates should already be identical
  block to block (chunk geometry doesn't change over time), so this is
  a no-op for those columns beyond floating-point rounding.

USAGE
-----
Single file:
    python shrink_profiles.py path/to/profile_run.dat path/to/out/profile_run.dat --group 10

Whole directory tree (mirrors e.g. membrane_1nm/ into a new top-level
folder, shrinking every *profile_equil.dat and *profile_run.dat file it
finds -- at any depth, including <species>_profile_*.dat inside mixture
folders -- and copying everything else, like equil.log/run.log, through
unchanged):
    python shrink_profiles.py membrane_1nm membrane_1nm_shrunk --group 10 --tree
    python shrink_profiles.py membrane_2nm membrane_2nm_shrunk --group 10 --tree

Then point your Streamlit app's MEMBRANE_FOLDER dict at the *_shrunk
folders (or just replace the originals once you've checked the output).
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd


def parse_chunk_profile_raw(path: Path):
    """Parse a fix ave/chunk file into (comment_lines, header_cols, blocks).

    blocks is a list of (timestep, extra_header_fields, DataFrame) tuples,
    where extra_header_fields holds anything after n_chunks on the block's
    header line (e.g. a total-count field), kept as floats.
    """
    lines = path.read_text(errors="ignore").splitlines()

    comment_lines = [l for l in lines if l.strip().startswith("#")]
    header_cols = None
    if comment_lines:
        header_cols = comment_lines[-1].lstrip("#").split()

    data_lines = [l for l in lines if l.strip() and not l.strip().startswith("#")]

    blocks = []
    idx = 0
    while idx < len(data_lines):
        header_tokens = data_lines[idx].split()
        if len(header_tokens) in (2, 3):
            try:
                block_timestep = float(header_tokens[0])
                n_chunks = int(float(header_tokens[1]))
            except ValueError:
                idx += 1
                continue

            extra = header_tokens[2:]

            rows = []
            for k in range(1, n_chunks + 1):
                if idx + k >= len(data_lines):
                    break
                rows.append(data_lines[idx + k].split())

            if rows:
                width = len(rows[0])
                cols = header_cols if (header_cols and len(header_cols) == width) else [f"col{c}" for c in range(width)]
                try:
                    block_df = pd.DataFrame(rows, columns=cols).astype(float)
                    blocks.append((block_timestep, [float(x) for x in extra], block_df))
                except ValueError:
                    pass
            idx += n_chunks + 1
        else:
            idx += 1

    return comment_lines, header_cols, blocks


def shrink_chunk_profile(input_path, output_path, group_size=10):
    """Average consecutive blocks of `input_path` in groups of `group_size`
    and write a shrunk file with the same ave/chunk format to `output_path`.
    Returns True on success, False if the file couldn't be parsed at all."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    comment_lines, header_cols, blocks = parse_chunk_profile_raw(input_path)

    if not blocks:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for line in comment_lines:
            f.write(line + "\n")

        for i in range(0, len(blocks), group_size):
            group = blocks[i:i + group_size]

            avg_timestep = round(sum(b[0] for b in group) / len(group))
            n_extra = len(group[0][1])
            avg_extra = [sum(b[1][j] for b in group) / len(group) for j in range(n_extra)]

            dfs = [b[2] for b in group]
            avg_df = pd.concat(dfs, keys=range(len(dfs))).groupby(level=1).mean()
            n_chunks = len(avg_df)

            header_fields = [str(avg_timestep), str(n_chunks)] + [f"{v:.6g}" for v in avg_extra]
            f.write(" ".join(header_fields) + "\n")

            for _, row in avg_df.iterrows():
                f.write(" ".join(f"{v:.6g}" for v in row.values) + "\n")

    return True


def process_tree(input_root, output_root, group_size=10):
    """Walk input_root, shrink every *profile_equil.dat / *profile_run.dat
    file found (at any depth) into the same relative location under
    output_root, and copy everything else (equil.log, run.log, etc.)
    through untouched."""
    input_root = Path(input_root)
    output_root = Path(output_root)

    total_before, total_after = 0, 0

    for src in input_root.rglob("*"):
        if src.is_dir():
            continue
        rel = src.relative_to(input_root)
        dst = output_root / rel

        if src.name.endswith("profile_equil.dat") or src.name.endswith("profile_run.dat"):
            ok = shrink_chunk_profile(src, dst, group_size=group_size)
            if ok:
                before, after = src.stat().st_size, dst.stat().st_size
                total_before += before
                total_after += after
                print(f"shrunk  {rel}  ({before/1e6:.1f} MB -> {after/1e6:.1f} MB)")
            else:
                print(f"skipped {rel}  (couldn't parse -- copying as-is instead)")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                total_before += src.stat().st_size
                total_after += dst.stat().st_size
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    if total_before:
        print(f"\nTotal: {total_before/1e6:.1f} MB -> {total_after/1e6:.1f} MB "
              f"({100 * (1 - total_after / total_before):.0f}% smaller)")


def main():
    parser = argparse.ArgumentParser(description="Shrink LAMMPS ave/chunk profile files by time-averaging in groups.")
    parser.add_argument("input", help="Input file, or input directory root if --tree is used")
    parser.add_argument("output", help="Output file, or output directory root if --tree is used")
    parser.add_argument("--group", type=int, default=10, help="Number of consecutive time-blocks to average together (default: 10)")
    parser.add_argument("--tree", action="store_true", help="Treat input/output as directory trees; process every profile file found, copying everything else through unchanged")
    args = parser.parse_args()

    if args.tree:
        process_tree(args.input, args.output, group_size=args.group)
    else:
        ok = shrink_chunk_profile(args.input, args.output, group_size=args.group)
        print(f"Wrote {args.output}" if ok else f"Could not parse any blocks from {args.input}")


if __name__ == "__main__":
    main()
