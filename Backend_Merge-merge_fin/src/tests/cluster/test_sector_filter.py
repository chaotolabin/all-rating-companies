import argparse
from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.clustering.pre_processing import io
from src.core.clustering.pre_processing import (
    collect_sector_keys,
    filter_companies_by_sectors,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test bộ lọc doanh nghiệp theo mã ngành (sector_filter)")
    parser.add_argument("sectors", nargs="+", help="Danh sách mã ngành đầu vào, ví dụ: A C A1111 P85-8510")
    parser.add_argument("--names", default=str(io.names_json_path()), help="Đường dẫn names.json (mặc định: data/names.json)")
    parser.add_argument("--limit", type=int, default=20, help="Giới hạn số dòng in ra")
    parser.add_argument("--save", type=str, default="", help="Ghi kết quả ra file JSONL (tùy chọn)")
    args = parser.parse_args()

    names_path = Path(args.names)

    # Thu thập các key nút (bao gồm hậu duệ)
    keys = collect_sector_keys(args.sectors, names_json_path=names_path)
    print(f"So luong key nganh thu duoc: {len(keys)}")
    sample_keys = list(sorted(keys))[: min(len(keys), 30)]
    if sample_keys:
        print("Vi du key:")
        for k in sample_keys:
            print("  ", k)

    # Lọc doanh nghiệp
    results = filter_companies_by_sectors(args.sectors, names_json_path=names_path, prefer=args.prefer)
    print(f"So doanh nghiep tim duoc: {len(results)}")
    for row in results[: args.limit]:
        print(json.dumps(row, ensure_ascii=False))

    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("Da ghi:", out_path)


if __name__ == "__main__":
    main()
