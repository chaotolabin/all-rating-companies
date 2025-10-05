import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.clustering.data_structure.sector_trie import (
    build_trie_from_file,
    find_by_sector_id,
    render_subtrie_ascii,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", default=str(PROJECT_ROOT / "data" / "names.json"))
    parser.add_argument("sectors", nargs="+", help="one or more sector ids (e.g., A C P85100)")
    parser.add_argument("--show", action="store_true", help="render ascii subtree for each match")
    parser.add_argument("--depth", type=int, default=2, help="render depth")
    args = parser.parse_args()

    trie = build_trie_from_file(Path(args.names))
    for s in args.sectors:
        tokens = find_by_sector_id(trie, s)
        if tokens:
            print("MATCH:", "-".join(tokens))
            if args.show:
                print(render_subtrie_ascii(trie, tokens=tokens, max_depth=args.depth))
        else:
            print("NO MATCH:", s)


if __name__ == "__main__":
    main()
