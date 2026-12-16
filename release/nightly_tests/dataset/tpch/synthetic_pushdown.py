"""Blog benchmark only: two queries that only Datasource V2 answers by skipping data.

    python tpch/synthetic_pushdown.py --dest s3://bucket/prefix

The script first writes a synthetic table of readings under ``<dest>/readings``,
unless a run with the same sizes already did: --files files of --rows-per-file
rows, one in each ``day=dNNNN`` folder, in row groups of --row-group-rows rows.
Rows are ordered by ``id`` across the whole table, so every row group covers its
own range of ids. With the default sizes and 2,000 files that is 20 billion rows
and about 1.3 TiB.

    id          0, 1, 2, ...
    m0 ... m7   eight random numbers between 0 and 1
    day         the folder, "d0000", "d0001", ...

It then runs each query under the cases in TPCH_CASES (see ``run_blog_cases``).
Every run reports ``answer``, so that the readers can be checked against each other.

    min_max     the smallest and largest id, m0, ..., m7 of the table
    folder_or   the rows whose day is "d0017" or whose id is below 1000, whole:
                one file and the start of another

The old Parquet reader reads every row of the nine columns for the first query,
and for the second cannot split a filter that is one folder *or* a range of a
column, so it reads the whole table and filters afterwards. Datasource V2 answers
the first from the statistics in the files' footers, and for the second reads only
the folder and the row groups that can match.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs
import pyarrow.parquet as pq
import ray
from ray.data.aggregate import Max, Min, Sum
from ray.data.expressions import col

import common

COLUMNS = ["id"] + [f"m{number}" for number in range(8)]


@ray.remote(num_cpus=1, memory=2 * 2**30)
def _write_file(path: str, first_id: int, sizes: dict) -> int:
    """Write one file of the table and return its number of rows."""
    filesystem, file_path = pyarrow.fs.FileSystem.from_uri(path)
    if isinstance(filesystem, pyarrow.fs.LocalFileSystem):
        filesystem.create_dir(os.path.dirname(file_path), recursive=True)
    rng = np.random.default_rng(first_id)
    rows, row_group_rows = sizes["rows_per_file"], sizes["row_group_rows"]
    writer = None
    with filesystem.open_output_stream(file_path) as sink:
        # One row group at a time.
        for start in range(first_id, first_id + rows, row_group_rows):
            count = min(row_group_rows, first_id + rows - start)
            columns = {"id": np.arange(start, start + count, dtype=np.int64)}
            for name in COLUMNS[1:]:
                columns[name] = rng.random(count)
            table = pa.table(columns)
            if writer is None:
                writer = pq.ParquetWriter(sink, table.schema, compression="snappy")
            writer.write_table(table, row_group_size=row_group_rows)
        writer.close()
    return rows


def make_table(table_dir: str, sizes: dict):
    """Write the table, unless ``table_dir`` holds one of these sizes already."""
    filesystem, table_path = pyarrow.fs.FileSystem.from_uri(table_dir)
    # Next to the directory, not in it: the readers read every file in it.
    marker_path = table_path + ".json"
    if filesystem.get_file_info(marker_path).type == pyarrow.fs.FileType.File:
        with filesystem.open_input_stream(marker_path) as f:
            if json.loads(f.read()) == sizes:
                print(f"synthetic: {table_dir} is already written", flush=True)
                return
    if isinstance(filesystem, pyarrow.fs.LocalFileSystem):
        filesystem.create_dir(table_path, recursive=True)
    filesystem.delete_dir_contents(table_path, missing_dir_ok=True)
    started = time.time()
    pending = [
        _write_file.remote(
            f"{table_dir}/day=d{number:04d}/part-0.parquet",
            number * sizes["rows_per_file"],
            sizes,
        )
        for number in range(sizes["files"])
    ]
    rows = done = 0
    while pending:
        finished, pending = ray.wait(pending, num_returns=min(100, len(pending)))
        rows += sum(ray.get(finished))
        done += len(finished)
        print(
            f"synthetic: {done} of {sizes['files']} files written, "
            f"{time.time() - started:.0f}s",
            flush=True,
        )
    with filesystem.open_output_stream(marker_path) as f:
        f.write(json.dumps(sizes).encode())
    stored = sum(
        info.size
        for info in filesystem.get_file_info(
            pyarrow.fs.FileSelector(table_path, recursive=True)
        )
        if info.type == pyarrow.fs.FileType.File
    )
    print(
        f"synthetic: wrote {table_dir}: {rows} rows, {stored / 2**30:.1f} GiB stored",
        flush=True,
    )


def min_max(table_dir: str) -> str:
    aggregates = []
    for column in COLUMNS:
        aggregates += [Min(column), Max(column)]
    result = ray.data.read_parquet(table_dir).aggregate(*aggregates)
    return str(sorted((name, str(value)) for name, value in result.items()))


def _measure(block: pa.Table) -> pa.Table:
    return pa.table(
        {
            "rows": [block.num_rows],
            "columns": [block.num_columns],
            "id_sum": [pc.sum(block["id"]).as_py() or 0],
        }
    )


def folder_or(table_dir: str) -> str:
    kept = ray.data.read_parquet(table_dir).filter(
        expr=(col("day") == "d0017") | (col("id") < 1000)
    )
    measured = kept.map_batches(_measure, batch_format="pyarrow", batch_size=None)
    result = measured.aggregate(Sum("rows"), Sum("id_sum"), Max("columns"))
    return (
        f"rows={result['sum(rows)']} id_sum={result['sum(id_sum)']} "
        f"columns={result['max(columns)']}"
    )


QUERIES = {"min_max": min_max, "folder_or": folder_or}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True)
    parser.add_argument("--files", type=int, default=2000)
    parser.add_argument("--rows-per-file", type=int, default=10_000_000)
    parser.add_argument("--row-group-rows", type=int, default=1_000_000)
    parser.add_argument("--query", choices=sorted(QUERIES))
    args = parser.parse_args()
    table_dir = f"{args.dest.rstrip('/')}/readings"

    if args.query:

        def benchmark_fn():
            return {"answer": QUERIES[args.query](table_dir)}

        return common.run_blog_cases(f"synthetic_{args.query}", benchmark_fn)

    sizes = {
        "files": args.files,
        "rows_per_file": args.rows_per_file,
        "row_group_rows": args.row_group_rows,
    }
    make_table(table_dir, sizes)
    results = {}
    try:
        for query in QUERIES:
            # This script again for one query, which runs the query's cases.
            with tempfile.TemporaryDirectory() as directory:
                output = os.path.join(directory, "result.json")
                env = dict(
                    os.environ,
                    TEST_OUTPUT_JSON=output,
                    RAY_ADDRESS=ray.get_runtime_context().gcs_address,
                )
                subprocess.run(sys.orig_argv + ["--query", query], env=env)
                if os.path.exists(output):
                    with open(output) as f:
                        results.update(json.load(f))
    finally:
        with open(os.environ.get("TEST_OUTPUT_JSON", "./result.json"), "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    ray.init()
    main()
