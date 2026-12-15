import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import pyarrow as pa
import pyarrow.compute as pc
import ray
from ray._private.internal_api import get_memory_info_reply, get_state_from_address
from ray.data.datatype import DataType
from ray.data.expressions import udf
from benchmark import Benchmark

# Define schemas for TPC-H tables
TABLE_COLUMNS = {
    "region": {
        "column0": "r_regionkey",
        "column1": "r_name",
        "column2": "r_comment",
    },
    "nation": {
        "column0": "n_nationkey",
        "column1": "n_name",
        "column2": "n_regionkey",
        "column3": "n_comment",
    },
    "supplier": {
        "column0": "s_suppkey",
        "column1": "s_name",
        "column2": "s_address",
        "column3": "s_nationkey",
        "column4": "s_phone",
        "column5": "s_acctbal",
        "column6": "s_comment",
    },
    "customer": {
        "column0": "c_custkey",
        "column1": "c_name",
        "column2": "c_address",
        "column3": "c_nationkey",
        "column4": "c_phone",
        "column5": "c_acctbal",
        "column6": "c_mktsegment",
        "column7": "c_comment",
    },
    "orders": {
        "column0": "o_orderkey",
        "column1": "o_custkey",
        "column2": "o_orderstatus",
        "column3": "o_totalprice",
        "column4": "o_orderdate",
        "column5": "o_orderpriority",
        "column6": "o_clerk",
        "column7": "o_shippriority",
        "column8": "o_comment",
    },
    "part": {
        "column0": "p_partkey",
        "column1": "p_name",
        "column2": "p_mfgr",
        "column3": "p_brand",
        "column4": "p_type",
        "column5": "p_size",
        "column6": "p_container",
        "column7": "p_retailprice",
        "column8": "p_comment",
    },
    "partsupp": {
        "column0": "ps_partkey",
        "column1": "ps_suppkey",
        "column2": "ps_availqty",
        "column3": "ps_supplycost",
        "column4": "ps_comment",
    },
    "lineitem": {
        "column00": "l_orderkey",
        "column01": "l_partkey",
        "column02": "l_suppkey",
        "column03": "l_linenumber",
        "column04": "l_quantity",
        "column05": "l_extendedprice",
        "column06": "l_discount",
        "column07": "l_tax",
        "column08": "l_returnflag",
        "column09": "l_linestatus",
        "column10": "l_shipdate",
        "column11": "l_commitdate",
        "column12": "l_receiptdate",
        "column13": "l_shipinstruct",
        "column14": "l_shipmode",
        "column15": "l_comment",
    },
}


@udf(return_dtype=DataType.float64())
def to_f64(arr: pa.Array) -> pa.Array:
    """Cast any numeric type to float64."""
    return pc.cast(arr, pa.float64())


def parse_tpch_args(description: str = "TPC-H Benchmark") -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--sf",
        choices=[1, 10, 100, 1000, 10000],
        type=int,
        default=1,
        help="Scale factor",
    )
    return parser.parse_args()


# Blog benchmark only: the tables that have a sorted copy and the column each is
# sorted by (lineitem by l_shipdate, orders by o_orderdate, part by p_name), and the
# layout that load_table reads now.
SORTED_TABLES = {"lineitem": "column10", "orders": "column4", "part": "column1"}
_layout = "normal"


def load_table(
    table_name: str,
    scale_factor: int,
    base_uri: str = "s3://ray-benchmark-data/tpch/parquet",
) -> ray.data.Dataset:
    # Blog benchmark only: in the "sorted" layout, the tables in SORTED_TABLES come
    # from TPCH_SORTED_URI (the copy that make_sorted.py writes).
    if _layout == "sorted" and table_name in SORTED_TABLES:
        base_uri = os.environ["TPCH_SORTED_URI"]
    path = f"{base_uri}/sf{scale_factor}/{table_name}"
    ds = ray.data.read_parquet(path)

    if table_name in TABLE_COLUMNS:
        ds = ds.rename_columns(TABLE_COLUMNS[table_name])

    return ds


def run_tpch_benchmark(name: str, benchmark_fn):
    if os.environ.get("TPCH_CASES"):
        return run_blog_cases(name, benchmark_fn)
    # This limit is ~2x the worst p90 observed in Ray 2.59.
    #
    # TODO: Ratchet it down as shuffle scalability improves.
    benchmark = Benchmark(max_sched_loop_duration_s=2)
    benchmark.run_fn(name, benchmark_fn)
    benchmark.write_result()


def _object_store_used_gb() -> float:
    state = get_state_from_address(ray.get_runtime_context().gcs_address)
    used = get_memory_info_reply(state).store_stats.object_store_bytes_used
    return used / 2**30


def _run_one_blog_case(name: str, benchmark_fn, reader: str, layout: str, label: str):
    """Run one case once in this process and write its metrics."""
    global _layout
    ray.data.DataContext.get_current().use_datasource_v2 = reader == "v2"
    _layout = layout
    # The driver of the run before this one has just exited. Wait for the cluster to
    # drop that driver's objects, and record what is still there.
    deadline = time.time() + 120
    while _object_store_used_gb() > 1 and time.time() < deadline:
        time.sleep(2)
    used_at_start_gb = round(_object_store_used_gb(), 2)

    def fn():
        return {**benchmark_fn(), "object_store_used_at_start_gb": used_at_start_gb}

    # No scheduling loop limit: it would fail a slow run instead of reporting it.
    benchmark = Benchmark(max_sched_loop_duration_s=None)
    try:
        benchmark.run_fn(f"{name}_{reader}_{layout}_{label}", fn)
    finally:
        benchmark.write_result()


def run_blog_cases(name: str, benchmark_fn):
    """Blog benchmark only: run one query under several readers and data layouts.

    TPCH_CASES lists the cases as reader:layout, for example
    "v1:normal,v2:normal,v1:sorted,v2:sorted": reader v1 is the old Parquet reader and
    v2 is Datasource V2; layout "normal" is the data as generated and "sorted" is the
    sorted copy. Each round runs every case once; round i starts at case i, so
    that no case always runs first or last. TPCH_REPEAT is the number of rounds, and
    no round starts after TPCH_TIME_BUDGET_S seconds. A case that fails is reported
    and the other cases still run.

    Every run is a separate driver process (this script again, with TPCH_ONE_CASE
    set), because a driver that runs a query twice still holds objects of the first
    run during the second: the cluster frees a driver's objects when it exits, so
    every run starts with an empty object store. One run before the first round is
    not reported; it absorbs what only the first run on a new cluster pays.
    """
    one_case = os.environ.get("TPCH_ONE_CASE")
    if one_case:
        return _run_one_blog_case(name, benchmark_fn, *one_case.split(":"))
    cases = [case.split(":") for case in os.environ["TPCH_CASES"].split(",")]
    rounds = int(os.environ.get("TPCH_REPEAT", 1))
    time_budget_s = float(os.environ.get("TPCH_TIME_BUDGET_S", "inf"))
    address = ray.get_runtime_context().gcs_address
    started = time.time()
    results, lines = {}, []

    def run(reader: str, layout: str, label: str) -> str:
        case = f"{name}_{reader}_{layout}_{label}"
        with tempfile.TemporaryDirectory() as directory:
            output = os.path.join(directory, "result.json")
            env = dict(
                os.environ,
                TPCH_ONE_CASE=f"{reader}:{layout}:{label}",
                TEST_OUTPUT_JSON=output,
                RAY_ADDRESS=address,
            )
            code = subprocess.run(sys.orig_argv, env=env).returncode
            metrics = {}
            if os.path.exists(output):
                with open(output) as f:
                    metrics = json.load(f).get(case, {})
        if label != "warmup":
            results[case] = metrics
        outcome = "ok" if code == 0 and "time" in metrics else f"failed:exit{code}"
        return (
            f"blog run {name} reader={reader} layout={layout} round={label} "
            f"seconds={metrics.get('time', float('nan')):.2f} "
            f"spilled_gb={metrics.get('object_store_spilled_total_gb', float('nan')):.0f} "
            f"used_at_start_gb={metrics.get('object_store_used_at_start_gb', float('nan')):.2f} "
            f"{outcome}"
        )

    try:
        print(run(*cases[0], "warmup"), flush=True)
        for round_number in range(rounds):
            if round_number and time.time() - started > time_budget_s:
                lines.append(
                    f"blog stop {name} before round {round_number}: time budget passed"
                )
                break
            first = round_number % len(cases)
            for reader, layout in cases[first:] + cases[:first]:
                lines.append(run(reader, layout, f"run{round_number}"))
                print(lines[-1], flush=True)
    finally:
        with open(os.environ.get("TEST_OUTPUT_JSON", "./result.json"), "w") as f:
            json.dump(results, f)
        # Again at the end, so that every run is in the tail of the log.
        print("\n".join(lines), flush=True)
