"""Blog benchmark only: read TPC-H lineitem together with files of far wider rows.

The wide files look like lineitem files on disk and decode to hundreds of times
more memory. Each holds rows of lineitem as generated, with l_comment (column15)
replaced by one of a few long texts. The texts repeat, so Parquet stores them in a
few kilobytes per row group, and a reader has to expand every one of them.

    python tpch/wide_rows.py --sf 1000 --dest s3://bucket/prefix

The script first writes the wide files under ``<dest>/sf<sf>/lineitem_wide``, unless
a run with the same sizes already did. It then reads the lineitem directory and the
wide files as one dataset and returns its number of rows and the total length of
l_comment: WIDE_ROWS_V2_RUNS times with Datasource V2, then once with the old
Parquet reader, which is expected to run out of memory. Every run is its own driver
process and is stopped after WIDE_ROWS_TIME_LIMIT_S seconds. The old reader runs
last because a run that exhausts memory can take nodes down with it.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs
import pyarrow.parquet as pq
import ray
from ray.data.aggregate import Max, Sum

import common

SOURCE_URI = "s3://ray-benchmark-data/tpch/parquet"
COMMENT_COLUMN = "column15"
# The number of different long texts.
DOCUMENTS = 8
# What Ray prints when it kills a worker, or fails a task, for lack of memory.
OUT_OF_MEMORY = re.compile(r"\(OOM\)|OOM killer|OutOfMemoryError|low on memory")


def _documents(comment_bytes: int) -> list:
    documents = []
    for number in range(DOCUMENTS):
        sentence = f"Terms of delivery, revision {number}: carefully final deposits. "
        repeats = comment_bytes // len(sentence) + 1
        documents.append((sentence * repeats)[:comment_bytes])
    return documents


@ray.remote(num_cpus=1, memory=6 * 2**30)
def _write_wide_file(
    source: str, target: str, rows: int, row_group_rows: int, comment_bytes: int
) -> int:
    """Write one wide file from the first ``rows`` rows of one lineitem file."""
    source_fs, source_path = pyarrow.fs.FileSystem.from_uri(source)
    target_fs, target_path = pyarrow.fs.FileSystem.from_uri(target)
    documents = _documents(comment_bytes)
    # One row group of comments, built once: every row group writes this array.
    comments = pa.array(
        [documents[i % DOCUMENTS] for i in range(row_group_rows)], pa.string()
    )
    written = 0
    with source_fs.open_input_file(source_path) as f:
        source_file = pq.ParquetFile(f)
        schema = source_file.schema_arrow
        comment_index = schema.get_field_index(COMMENT_COLUMN)
        batches = source_file.iter_batches(batch_size=row_group_rows)
        with pq.ParquetWriter(
            target_path, schema, filesystem=target_fs, compression="zstd"
        ) as writer:
            for batch in batches:
                if written >= rows:
                    break
                if batch.num_rows != row_group_rows:
                    continue
                table = pa.Table.from_batches([batch]).set_column(
                    comment_index, schema.field(comment_index), comments
                )
                writer.write_table(table, row_group_size=row_group_rows)
                written += table.num_rows
    return written


def make_wide_files(source_dir: str, wide_dir: str, sizes: dict):
    """Write the wide files, unless ``wide_dir`` already holds them at these sizes."""
    filesystem, wide_path = pyarrow.fs.FileSystem.from_uri(wide_dir)
    # Next to the directory, not in it: the readers read every file in it.
    marker_path = wide_path + ".json"
    if filesystem.get_file_info(marker_path).type == pyarrow.fs.FileType.File:
        with filesystem.open_input_stream(marker_path) as f:
            if json.loads(f.read()) == sizes:
                print(f"wide_rows: {wide_dir} is already written", flush=True)
                return
    source_fs, source_path = pyarrow.fs.FileSystem.from_uri(source_dir)
    scheme = source_dir.split("://")[0] + "://" if "://" in source_dir else ""
    selector = pyarrow.fs.FileSelector(source_path)
    sources = sorted(
        scheme + info.path
        for info in source_fs.get_file_info(selector)
        if info.path.endswith(".parquet")
    )[: sizes["files"]]
    if len(sources) < sizes["files"]:
        raise ValueError(f"{source_dir} has only {len(sources)} files")
    if isinstance(filesystem, pyarrow.fs.LocalFileSystem):
        filesystem.create_dir(wide_path, recursive=True)
    filesystem.delete_dir_contents(wide_path, missing_dir_ok=True)
    written = ray.get(
        [
            _write_wide_file.remote(
                source,
                f"{wide_dir}/wide-{number:04d}.parquet",
                sizes["rows"],
                sizes["row_group_rows"],
                sizes["comment_bytes"],
            )
            for number, source in enumerate(sources)
        ]
    )
    if set(written) != {sizes["rows"]}:
        raise AssertionError(f"rows written per file: {sorted(set(written))}")
    with filesystem.open_output_stream(marker_path) as f:
        f.write(json.dumps(sizes).encode())
    stored = sum(
        info.size
        for info in filesystem.get_file_info(pyarrow.fs.FileSelector(wide_path))
    )
    decoded = sizes["files"] * sizes["rows"] * sizes["comment_bytes"]
    print(
        f"wide_rows: wrote {sizes['files']} files to {wide_dir}: "
        f"{stored / 2**30:.2f} GiB stored, {decoded / 2**30:.0f} GiB of comments "
        "once decoded",
        flush=True,
    )


def _measure(block: pa.Table) -> pa.Table:
    memory = psutil.Process().memory_full_info()
    return pa.table(
        {
            "rows": [block.num_rows],
            "comment_bytes": [pc.sum(pc.binary_length(block[COMMENT_COLUMN])).as_py()],
            # What this worker alone holds, at the end of each block it read.
            "worker_memory_bytes": [getattr(memory, "uss", memory.rss)],
        }
    )


def read_all(paths: list) -> dict:
    measured = ray.data.read_parquet(paths).map_batches(
        _measure, batch_format="pyarrow", batch_size=None
    )
    result = measured.aggregate(
        Sum("rows"), Sum("comment_bytes"), Max("worker_memory_bytes")
    )
    return {
        "answer": f"rows={result['sum(rows)']} "
        f"comment_bytes={result['sum(comment_bytes)']}",
        "peak_worker_memory_gb": round(result["max(worker_memory_bytes)"] / 2**30, 2),
    }


def _run_case(name: str, reader: str, label: str, time_limit_s: float) -> dict:
    """Run one case in a new driver process and return its metrics and outcome."""
    case = f"{name}_{reader}_normal_{label}"
    out_of_memory_lines = []
    with tempfile.TemporaryDirectory() as directory:
        output = os.path.join(directory, "result.json")
        env = dict(
            os.environ,
            WIDE_ROWS_ONE_CASE=f"{reader}:{label}",
            TEST_OUTPUT_JSON=output,
            RAY_ADDRESS=ray.get_runtime_context().gcs_address,
        )
        started = time.time()
        process = subprocess.Popen(
            sys.orig_argv,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )

        def forward_output():
            for line in process.stdout:
                sys.stdout.write(line)
                if OUT_OF_MEMORY.search(line):
                    out_of_memory_lines.append(line.strip())

        forwarder = threading.Thread(target=forward_output, daemon=True)
        forwarder.start()
        try:
            code = process.wait(timeout=time_limit_s)
            outcome = "ok" if code == 0 else f"failed:exit{code}"
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            outcome = f"stopped after {time_limit_s:.0f}s"
        forwarder.join(timeout=30)
        metrics = {}
        if os.path.exists(output):
            with open(output) as f:
                metrics = json.load(f).get(case, {})
    if outcome == "ok" and "time" not in metrics:
        outcome = "failed:no result"
    metrics.update(
        outcome=outcome,
        wall_seconds=round(time.time() - started, 1),
        out_of_memory_lines=len(out_of_memory_lines),
        out_of_memory_example=out_of_memory_lines[0][:2000]
        if out_of_memory_lines
        else "",
    )
    print(
        f"blog run {name} reader={reader} round={label} "
        f"seconds={metrics.get('time', float('nan')):.2f} "
        f"wall_seconds={metrics['wall_seconds']} "
        f"peak_worker_memory_gb={metrics.get('peak_worker_memory_gb', float('nan'))} "
        f"out_of_memory_lines={len(out_of_memory_lines)} {outcome}",
        flush=True,
    )
    return {case: metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sf", type=int, required=True)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--source", default=SOURCE_URI)
    parser.add_argument("--files", type=int, default=32)
    parser.add_argument("--rows", type=int, default=4_000_768)
    parser.add_argument("--row-group-rows", type=int, default=1024)
    parser.add_argument("--comment-bytes", type=int, default=65_536)
    args = parser.parse_args()
    if args.rows % args.row_group_rows:
        raise ValueError("--rows must be a multiple of --row-group-rows")
    source_dir = f"{args.source.rstrip('/')}/sf{args.sf}/lineitem"
    wide_dir = f"{args.dest.rstrip('/')}/sf{args.sf}/lineitem_wide"
    if wide_dir.startswith(SOURCE_URI):
        raise ValueError("--dest must not be inside the source data")
    name = f"wide_rows_sf{args.sf}"

    def benchmark_fn():
        return {"sf": args.sf, **read_all([source_dir, wide_dir])}

    one_case = os.environ.get("WIDE_ROWS_ONE_CASE")
    if one_case:
        reader, label = one_case.split(":")
        return common._run_one_blog_case(name, benchmark_fn, reader, "normal", label)

    sizes = {
        "files": args.files,
        "rows": args.rows,
        "row_group_rows": args.row_group_rows,
        "comment_bytes": args.comment_bytes,
    }
    make_wide_files(source_dir, wide_dir, sizes)
    time_limit_s = float(os.environ.get("WIDE_ROWS_TIME_LIMIT_S", 1800))
    results = {}
    try:
        for run in range(int(os.environ.get("WIDE_ROWS_V2_RUNS", 3))):
            results.update(_run_case(name, "v2", f"run{run}", time_limit_s))
        results.update(_run_case(name, "v1", "run0", time_limit_s))
    finally:
        with open(os.environ.get("TEST_OUTPUT_JSON", "./result.json"), "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    ray.init()
    main()
