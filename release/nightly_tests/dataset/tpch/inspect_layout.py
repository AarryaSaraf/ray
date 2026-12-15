"""Blog benchmark only: compare the as-generated TPC-H files with the sorted copy.

Reads Parquet footers (and one file per table in full) and prints, for each table
and layout: file count, bytes on S3, rows, row groups, Arrow types, per-column
compressed and uncompressed bytes with encodings, in-memory bytes per row, and how
many row groups a one-year (or one-prefix) filter on the sort column must read.
"""
import argparse
import collections
import datetime
import os

import pyarrow.fs as pafs
import pyarrow.parquet as pq

import ray

SOURCE_URI = "s3://ray-benchmark-data/tpch/parquet"
# The column each table's sorted copy is sorted by, and the range a filter keeps.
PROBES = {
    "lineitem": ("column10", datetime.date(1994, 1, 1), datetime.date(1994, 12, 31)),
    "orders": ("column4", datetime.date(1994, 1, 1), datetime.date(1994, 12, 31)),
    "part": ("column1", "forest", "forest￿"),
}
FILES_PER_TASK = 25


@ray.remote(num_cpus=1)
def read_footers(uri, paths, sort_column, low, high):
    filesystem, _ = pafs.FileSystem.from_uri(uri)
    out = {
        "rows": 0,
        "row_groups": 0,
        "row_groups_kept": 0,
        "row_groups_without_stats": 0,
        "compressed": collections.Counter(),
        "uncompressed": collections.Counter(),
        "encodings": collections.defaultdict(set),
        "physical": {},
        "created_by": set(),
    }
    for path in paths:
        metadata = pq.ParquetFile(filesystem.open_input_file(path)).metadata
        out["created_by"].add(metadata.created_by)
        out["rows"] += metadata.num_rows
        out["row_groups"] += metadata.num_row_groups
        sort_index = metadata.schema.names.index(sort_column)
        for g in range(metadata.num_row_groups):
            row_group = metadata.row_group(g)
            for c in range(metadata.num_columns):
                column = row_group.column(c)
                name = column.path_in_schema
                out["compressed"][name] += column.total_compressed_size
                out["uncompressed"][name] += column.total_uncompressed_size
                out["encodings"][name].update(column.encodings)
                out["physical"][name] = column.physical_type
            stats = row_group.column(sort_index).statistics
            if stats is None or not stats.has_min_max:
                out["row_groups_without_stats"] += 1
                out["row_groups_kept"] += 1
            elif stats.max >= low and stats.min <= high:
                out["row_groups_kept"] += 1
    return out


def inspect(label, uri, table):
    sort_column, low, high = PROBES[table]
    filesystem, root = pafs.FileSystem.from_uri(uri)
    infos = [
        info
        for info in filesystem.get_file_info(pafs.FileSelector(root, recursive=True))
        if info.is_file and info.path.endswith(".parquet")
    ]
    infos.sort(key=lambda info: info.path)
    paths = [info.path for info in infos]
    sizes = sorted(info.size for info in infos)
    parts = ray.get(
        [
            read_footers.remote(
                uri, paths[i : i + FILES_PER_TASK], sort_column, low, high
            )
            for i in range(0, len(paths), FILES_PER_TASK)
        ]
    )
    total = parts[0]
    for part in parts[1:]:
        for key in (
            "rows",
            "row_groups",
            "row_groups_kept",
            "row_groups_without_stats",
        ):
            total[key] += part[key]
        total["compressed"].update(part["compressed"])
        total["uncompressed"].update(part["uncompressed"])
        for name, encodings in part["encodings"].items():
            total["encodings"][name].update(encodings)
        total["created_by"].update(part["created_by"])
    # One middle file read in full, for the in-memory width of each column.
    sample = pq.read_table(filesystem.open_input_file(paths[len(paths) // 2]))
    gib = 2**30
    print(
        f"layout {table} {label}: files={len(paths)} bytes={sum(sizes) / gib:.1f}GiB "
        f"file_min={sizes[0] / 2**20:.0f}MiB file_median={sizes[len(sizes) // 2] / 2**20:.0f}MiB "
        f"file_max={sizes[-1] / 2**20:.0f}MiB rows={total['rows']} "
        f"row_groups={total['row_groups']} writer={sorted(total['created_by'])}"
    )
    print(
        f"layout {table} {label}: filter on {sort_column} in [{low}, {high}] reads "
        f"{total['row_groups_kept']} of {total['row_groups']} row groups "
        f"({total['row_groups_without_stats']} without statistics)"
    )
    print(
        f"layout {table} {label}: in memory {sample.nbytes / sample.num_rows:.1f} "
        f"bytes/row over {sample.num_rows} rows of one file"
    )
    for field in sample.schema:
        name = field.name
        print(
            f"layout {table} {label} column {name}: arrow={field.type} "
            f"parquet={total['physical'][name]} "
            f"compressed={total['compressed'][name] / gib:.2f}GiB "
            f"uncompressed={total['uncompressed'][name] / gib:.2f}GiB "
            f"memory_bytes_per_row={sample.column(name).nbytes / sample.num_rows:.1f} "
            f"encodings={sorted(total['encodings'][name])}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sf", type=int, required=True)
    args = parser.parse_args()
    sorted_uri = os.environ["TPCH_SORTED_URI"]
    ray.init()
    for table in PROBES:
        inspect("normal", f"{SOURCE_URI}/sf{args.sf}/{table}", table)
        inspect("sorted", f"{sorted_uri}/sf{args.sf}/{table}", table)


if __name__ == "__main__":
    main()
