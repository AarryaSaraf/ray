"""Blog benchmark only: write sorted copies of TPC-H lineitem, orders and part.

For each table in ``common.SORTED_TABLES`` this reads the table as generated, sorts
it by its sort column and writes it under ``--dest`` with the row group size of the
source (122,880 rows) and about as many rows per file. lineitem and orders, which
sort by a date, are sorted one calendar year at a time, so that no single sort holds
the whole table. Anything already under the destination table directory is deleted
first.

    python tpch/make_sorted.py --sf 1000 --dest s3://bucket/prefix
"""
import argparse
from datetime import date

import pyarrow.fs
import ray
from ray.data.expressions import col

from common import SORTED_TABLES

SOURCE_URI = "s3://ray-benchmark-data/tpch/parquet"
FIRST_YEAR, LAST_YEAR = 1992, 1998
ROW_GROUP_ROWS = 122_880
# Rows per source file, as read from the SF1000 footers.
ROWS_PER_FILE = {"lineitem": 6_000_000, "orders": 1_500_000, "part": 200_000}
# The tables whose sort column is a date.
SORTED_BY_YEAR = ("lineitem", "orders")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sf", type=int, required=True)
    parser.add_argument("--dest", required=True)
    args = parser.parse_args()
    dest = args.dest.rstrip("/")
    if dest.startswith(SOURCE_URI):
        raise ValueError("--dest must not be inside the source data")

    ray.init()
    # Files then hold neighbouring blocks of the sorted data.
    ray.data.DataContext.get_current().execution_options.preserve_order = True

    for table, key in SORTED_TABLES.items():
        source = f"{SOURCE_URI}/sf{args.sf}/{table}"
        target = f"{dest}/sf{args.sf}/{table}"
        filesystem, target_path = pyarrow.fs.FileSystem.from_uri(target)
        filesystem.delete_dir_contents(target_path, missing_dir_ok=True)
        years = range(FIRST_YEAR, LAST_YEAR + 1) if table in SORTED_BY_YEAR else [None]
        for year in years:
            rows = ray.data.read_parquet(source)
            if year is not None:
                # The first and last pass are open ended, so that every row is in one.
                in_year = None
                if year > FIRST_YEAR:
                    in_year = col(key) >= date(year, 1, 1)
                if year < LAST_YEAR:
                    before_next = col(key) < date(year + 1, 1, 1)
                    in_year = before_next if in_year is None else in_year & before_next
                rows = rows.filter(expr=in_year)
            rows.sort(key).write_parquet(
                target,
                min_rows_per_file=ROWS_PER_FILE[table],
                row_group_size=ROW_GROUP_ROWS,
            )
            print(f"make_sorted {table} {year or 'all'}: written", flush=True)
        source_rows = ray.data.read_parquet(source).count()
        target_rows = ray.data.read_parquet(target).count()
        print(
            f"make_sorted {table}: {target_rows} rows written to {target}, "
            f"{source_rows} rows in {source}",
            flush=True,
        )
        if source_rows != target_rows:
            raise AssertionError(f"{table}: row counts differ")


if __name__ == "__main__":
    main()
