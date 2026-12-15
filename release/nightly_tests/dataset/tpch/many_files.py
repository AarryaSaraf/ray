"""Blog benchmark only: read TPC-H lineitem rewritten as millions of small files.

    python tpch/many_files.py --sf 1000 --dest s3://bucket/prefix --source-files 240

The script first rewrites the first --source-files files of lineitem (all of them
by default) under ``<dest>/sf<sf>/lineitem_many``, unless a run with the same sizes
already did: every --rows-per-file rows of every row group become one file, in one
folder per source file. At scale factor 1000 and 480 rows a file, each source file
becomes 12,544 files, so 240 of them become about 3 million. Files of an earlier
run with other sizes are not deleted.

It then reads that directory and returns its number of rows and the total length
of l_comment (column15), once with Datasource V2 and then once with the old Parquet
reader, which keeps every file in the driver's memory: about 3 KB a file, so the
number of files that exhausts the head node grows with the head node's memory.
Every run is its own driver process, is stopped after MANY_FILES_TIME_LIMIT_S
seconds, and reports the most memory its driver held and how full the head node
got. The old reader runs last because a driver that exhausts the head node's
memory can take the cluster down.
"""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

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
UPLOAD_THREADS = 8
# What Ray prints when it kills a worker, or fails a task, for lack of memory.
OUT_OF_MEMORY = re.compile(r"\(OOM\)|OOM killer|OutOfMemoryError|low on memory")


def _file_writer(target_dir: str):
    """A function that stores bytes as ``<target_dir>/<name>``."""
    if target_dir.startswith("s3://"):
        import boto3
        from botocore.config import Config

        # One request per file, and patient with S3 slowing a new prefix down.
        client = boto3.client(
            "s3", config=Config(retries={"max_attempts": 20, "mode": "adaptive"})
        )
        bucket, _, prefix = target_dir[len("s3://") :].partition("/")

        def write(name: str, data: bytes):
            client.put_object(Bucket=bucket, Key=f"{prefix}/{name}", Body=data)

    else:
        os.makedirs(target_dir, exist_ok=True)

        def write(name: str, data: bytes):
            with open(os.path.join(target_dir, name), "wb") as f:
                f.write(data)

    return write


@ray.remote(num_cpus=4)
def _split_file(source: str, target_dir: str, rows_per_file: int) -> tuple:
    """Rewrite one lineitem file as files of ``rows_per_file`` rows."""
    source_fs, source_path = pyarrow.fs.FileSystem.from_uri(source)
    write = _file_writer(target_dir)
    files = rows = 0
    with source_fs.open_input_file(source_path) as f, ThreadPoolExecutor(
        UPLOAD_THREADS
    ) as uploads:
        source_file = pq.ParquetFile(f)
        for row_group in range(source_file.metadata.num_row_groups):
            table = source_file.read_row_group(row_group)
            pending = []
            for number, start in enumerate(range(0, table.num_rows, rows_per_file)):
                buffer = io.BytesIO()
                # Snappy, as in the source files.
                pq.write_table(table.slice(start, rows_per_file), buffer)
                name = f"rg{row_group:03d}-{number:04d}.parquet"
                pending.append(uploads.submit(write, name, buffer.getvalue()))
            for upload in pending:
                upload.result()
            files += len(pending)
            rows += table.num_rows
    return files, rows


def make_many_files(source_dir: str, many_dir: str, sizes: dict):
    """Rewrite lineitem as small files, unless ``many_dir`` holds them already."""
    filesystem, many_path = pyarrow.fs.FileSystem.from_uri(many_dir)
    # Next to the directory, not in it: the readers read every file in it.
    marker_path = many_path + ".json"
    if filesystem.get_file_info(marker_path).type == pyarrow.fs.FileType.File:
        with filesystem.open_input_stream(marker_path) as f:
            marker = json.loads(f.read())
        if marker["sizes"] == sizes:
            print(f"many_files: {many_dir} is already written: {marker}", flush=True)
            return
    source_fs, source_path = pyarrow.fs.FileSystem.from_uri(source_dir)
    scheme = source_dir.split("://")[0] + "://" if "://" in source_dir else ""
    selector = pyarrow.fs.FileSelector(source_path)
    sources = sorted(
        scheme + info.path
        for info in source_fs.get_file_info(selector)
        if info.path.endswith(".parquet")
    )
    if sizes["source_files"]:
        sources = sources[: sizes["source_files"]]
    started = time.time()
    pending = [
        _split_file.remote(
            source, f"{many_dir}/file-{number:04d}", sizes["rows_per_file"]
        )
        for number, source in enumerate(sources)
    ]
    files = rows = done = 0
    while pending:
        finished, pending = ray.wait(pending, num_returns=min(50, len(pending)))
        for file_count, row_count in ray.get(finished):
            files += file_count
            rows += row_count
        done += len(finished)
        print(
            f"many_files: {done} of {len(sources)} source files split, "
            f"{files} files written, {time.time() - started:.0f}s",
            flush=True,
        )
    marker = {"sizes": sizes, "files": files, "rows": rows}
    with filesystem.open_output_stream(marker_path) as f:
        f.write(json.dumps(marker).encode())
    print(f"many_files: wrote {many_dir}: {marker}", flush=True)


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


def read_all(path: str) -> dict:
    measured = ray.data.read_parquet(path).map_batches(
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
    driver_memory = {"peak": 0, "head_node_peak_percent": 0.0, "stop": False}
    with tempfile.TemporaryDirectory() as directory:
        output = os.path.join(directory, "result.json")
        env = dict(
            os.environ,
            MANY_FILES_ONE_CASE=f"{reader}:{label}",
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

        def watch_driver_memory():
            # From this process, so that the numbers survive the driver's death.
            driver = psutil.Process(process.pid)
            next_report = time.time() + 60
            while not driver_memory["stop"]:
                try:
                    now = driver.memory_info().rss
                except psutil.Error:
                    return
                head_node_percent = psutil.virtual_memory().percent
                driver_memory["peak"] = max(driver_memory["peak"], now)
                driver_memory["head_node_peak_percent"] = max(
                    driver_memory["head_node_peak_percent"], head_node_percent
                )
                if time.time() >= next_report:
                    next_report += 60
                    print(
                        f"blog driver memory {name} reader={reader} "
                        f"at={time.time() - started:.0f}s gb={now / 2**30:.2f} "
                        f"head_node_used_percent={head_node_percent}",
                        flush=True,
                    )
                time.sleep(1)

        threads = [
            threading.Thread(target=forward_output, daemon=True),
            threading.Thread(target=watch_driver_memory, daemon=True),
        ]
        for thread in threads:
            thread.start()
        try:
            code = process.wait(timeout=time_limit_s)
            outcome = "ok" if code == 0 else f"failed:exit{code}"
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            outcome = f"stopped after {time_limit_s:.0f}s"
        driver_memory["stop"] = True
        for thread in threads:
            thread.join(timeout=30)
        metrics = {}
        if os.path.exists(output):
            with open(output) as f:
                metrics = json.load(f).get(case, {})
    if outcome == "ok" and "time" not in metrics:
        outcome = "failed:no result"
    metrics.update(
        outcome=outcome,
        wall_seconds=round(time.time() - started, 1),
        driver_peak_memory_gb=round(driver_memory["peak"] / 2**30, 2),
        head_node_peak_used_percent=driver_memory["head_node_peak_percent"],
        out_of_memory_lines=len(out_of_memory_lines),
        out_of_memory_example=out_of_memory_lines[0][:2000]
        if out_of_memory_lines
        else "",
    )
    print(
        f"blog run {name} reader={reader} round={label} "
        f"seconds={metrics.get('time', float('nan')):.2f} "
        f"wall_seconds={metrics['wall_seconds']} "
        f"driver_peak_memory_gb={metrics['driver_peak_memory_gb']} "
        f"head_node_peak_used_percent={metrics['head_node_peak_used_percent']} "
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
    parser.add_argument("--rows-per-file", type=int, default=480)
    parser.add_argument(
        "--source-files",
        type=int,
        default=0,
        help="Split only the first this many lineitem files; 0 splits them all.",
    )
    args = parser.parse_args()
    source_dir = f"{args.source.rstrip('/')}/sf{args.sf}/lineitem"
    many_dir = f"{args.dest.rstrip('/')}/sf{args.sf}/lineitem_many"
    if many_dir.startswith(SOURCE_URI):
        raise ValueError("--dest must not be inside the source data")
    name = f"many_files_sf{args.sf}"

    def benchmark_fn():
        return {"sf": args.sf, **read_all(many_dir)}

    one_case = os.environ.get("MANY_FILES_ONE_CASE")
    if one_case:
        reader, label = one_case.split(":")
        return common._run_one_blog_case(name, benchmark_fn, reader, "normal", label)

    sizes = {"rows_per_file": args.rows_per_file, "source_files": args.source_files}
    make_many_files(source_dir, many_dir, sizes)
    time_limit_s = float(os.environ.get("MANY_FILES_TIME_LIMIT_S", 3600))
    results = {}
    try:
        results.update(_run_case(name, "v2", "run0", time_limit_s))
        results.update(_run_case(name, "v1", "run0", time_limit_s))
    finally:
        with open(os.environ.get("TEST_OUTPUT_JSON", "./result.json"), "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    ray.init()
    main()
