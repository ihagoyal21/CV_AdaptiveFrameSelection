"""One-off: move caches written before the grid tag existed into their new homes.

Feature files, decoded-frame JPEGs and reader answers are all keyed by frame
*index*, so they are only valid for one candidate grid (sample_fps,
max_candidates). Those keys now carry a grid tag. Existing caches sit at the old
untagged paths and would simply be ignored - which for the reader cache means
re-running the VLM over everything.

This renames them into place. Run it ONCE, with the config whose grid those
caches were actually built under (if you changed sample_fps since, pass the
original values with --fps / --max-candidates).

    python scripts/90_migrate_cache.py --config configs/default.yaml          # dry run
    python scripts/90_migrate_cache.py --config configs/default.yaml --apply
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afs.utils import grid_tag, load_config, reader_tag  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fps", type=float, default=None,
                    help="grid the OLD cache was built with (default: the config's)")
    ap.add_argument("--max-candidates", type=int, default=None)
    ap.add_argument("--apply", action="store_true", help="actually move (default: dry run)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.fps is not None:
        cfg["frames"]["sample_fps"] = args.fps
    if args.max_candidates is not None:
        cfg["frames"]["max_candidates"] = args.max_candidates

    cache = Path(cfg["paths"]["cache_dir"])
    grid = grid_tag(cfg)
    side = cfg["frames"]["reader_max_side"]
    new_rtag = reader_tag(cfg)
    old_rtag = new_rtag[: -(len(grid) + 1)]          # same string without "_<grid>"

    moves = [
        (cache / "features" / cfg["encoder"]["tag"],
         cache / "features" / f"{cfg['encoder']['tag']}_{grid}"),
        (cache / "reader" / old_rtag,
         cache / "reader" / new_rtag),
        (cache / "frames" / f"side{side}",
         cache / "frames" / f"side{side}_{grid}"),
    ]

    print(f"cache root : {cache.resolve()}")
    print(f"grid tag   : {grid}\n")
    todo = []
    for src, dst in moves:
        if not src.exists():
            print(f"  skip   {src}  (not present)")
        elif dst.exists():
            print(f"  SKIP   {src}\n         -> {dst} already exists; merge by hand")
        else:
            n = sum(1 for _ in src.rglob("*") if _.is_file())
            print(f"  move   {src}\n         -> {dst}   ({n} files)")
            todo.append((src, dst))

    if not todo:
        print("\nnothing to do.")
        return
    if not args.apply:
        print("\ndry run - re-run with --apply to perform these moves.")
        return
    for src, dst in todo:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    print(f"\nmoved {len(todo)} director{'y' if len(todo) == 1 else 'ies'}.")


if __name__ == "__main__":
    main()
