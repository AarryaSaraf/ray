import argparse
import os
import sys
import time

import pyarrow as pa
import pyarrow.compute as pc
import ray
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
    parser.add_argument("--repeat", type=int, default=1, help="Runs of the query")
    return parser.parse_args()


def load_table(
    table_name: str,
    scale_factor: int,
    base_uri: str = "s3://ray-benchmark-data/tpch/parquet",
) -> ray.data.Dataset:
    path = f"{base_uri}/sf{scale_factor}/{table_name}"
    # Experiment only: TPCH_TABLE_BIN_BYTES="orders=134217728,customer=536870912" gives
    # a table its own read task size. The packer reads the variable in read_parquet.
    own = dict(
        item.split("=")
        for item in os.environ.get("TPCH_TABLE_BIN_BYTES", "").split(",")
        if "=" in item
    )
    key = "RAY_DATA_PARQUET_BIN_PACKING_BYTES"
    usual = os.environ.get(key)
    if table_name in own:
        os.environ[key] = own[table_name]
    try:
        ds = ray.data.read_parquet(path)
    finally:
        if table_name in own:
            if usual is None:
                del os.environ[key]
            else:
                os.environ[key] = usual

    if table_name in TABLE_COLUMNS:
        ds = ds.rename_columns(TABLE_COLUMNS[table_name])

    return ds


# Disk shuffle starts hundreds of differently named helper tasks; their lines pushed
# the read lines out of the part of the log that Buildkite keeps.
NOISY_TASK_NAMES = ("shuffle_file_server", "ShuffleFileServer", "_cleanup_shuffle_dir")


def task_report(case: str, started: float, returned: float) -> list:
    """Lines saying when and on which nodes each operator's tasks of one run ran."""
    from ray.util.state import list_tasks
    from ray.util.state.common import RAY_MAX_LIMIT_FROM_API_SERVER

    time.sleep(3)  # workers report task events about once a second
    tasks, limit = None, 0
    for limit in (RAY_MAX_LIMIT_FROM_API_SERVER, 10000):
        try:
            tasks = list_tasks(
                detail=True, limit=limit, timeout=120, raise_on_missing_output=False
            )
            break
        except Exception as error:
            failure = repr(error)
    if tasks is None:
        return [f"stage {case}: listing failed: {failure}"]
    driver_node = ray.get_runtime_context().get_node_id()
    node_ids = sorted(
        (node["NodeID"] for node in ray.nodes() if node.get("Alive")),
        key=lambda node_id: (node_id != driver_node, node_id),
    )
    node_names = {node_id: f"n{i}" for i, node_id in enumerate(node_ids)}
    groups, in_run = {}, []
    for task in tasks:
        created = task.creation_time_ms
        if created is None or not started <= created / 1000 <= returned:
            continue
        in_run.append(task)
        name = task.name or task.func_or_class_name or ""
        if any(part in name for part in NOISY_TASK_NAMES):
            continue
        groups.setdefault(name, []).append(task)
    lines = [
        f"stage {case}: {len(tasks)} task records fetched (limit {limit}), "
        f"{sum(map(len, groups.values()))} created in this run of "
        f"{returned - started:.2f} s; {len(node_ids)} nodes, n0 holds the driver"
    ]

    def spread(values):
        values = sorted(values)
        if not values:
            return "none"
        return f"{values[0]:.2f}/{values[len(values) // 2]:.2f}/{values[-1]:.2f}"

    def first_created(group):
        return min(task.creation_time_ms for task in group)

    for name, group in sorted(groups.items(), key=lambda item: first_created(item[1])):
        created = [task.creation_time_ms / 1000 - started for task in group]
        ran = [
            (
                task.start_time_ms / 1000 - started,
                (task.end_time_ms or returned * 1000) / 1000 - started,
                task.creation_time_ms / 1000 - started,
                task,
            )
            for task in group
            if task.start_time_ms
        ]
        per_node = {}
        for task in group:
            node = node_names.get(task.node_id, "none" if not task.node_id else "other")
            per_node[node] = per_node.get(node, 0) + 1
        marks = [(start, 1) for start, _, _, _ in ran] + [
            (end, -1) for _, end, _, _ in ran
        ]
        running = most = 0
        for _, change in sorted(marks):
            running += change
            most = max(most, running)
        lines.append(
            f"stage {case} | {name[:70]} | {len(group)} tasks | created "
            f"{min(created):.1f}-{max(created):.1f} | ended "
            f"{spread([r[1] for r in ran])} | ran {spread([r[1] - r[0] for r in ran])} | "
            f"task seconds {sum(r[1] - r[0] for r in ran):.0f} | most at once {most} | "
            f"nodes used {len(per_node)} | waited {spread([r[0] - r[2] for r in ran])}"
        )
    return lines + listing_report(case, started, in_run)


def listing_report(case: str, started: float, tasks: list) -> list:
    """One line a ListFiles task: its own times and those of the footer reads it started."""

    def at(ms):
        return "none" if not ms else f"{ms / 1000 - started:.2f}"

    def name_of(task):
        return task.name or task.func_or_class_name or ""

    children = {}
    for task in tasks:
        children.setdefault(task.parent_task_id, []).append(task)
    listings = sorted(
        (task for task in tasks if name_of(task).startswith("ListFiles")),
        key=lambda task: task.creation_time_ms,
    )
    lines = []
    for number, listing in enumerate(listings, 1):
        own = children.get(listing.task_id, [])
        actors = [t for t in own if "__init__" in name_of(t)]
        calls = [t for t in own if "read_footers" in name_of(t)]
        ready = [t.end_time_ms for t in actors if t.end_time_ms]
        called = [t.creation_time_ms for t in calls]
        back = sorted(t.end_time_ms for t in calls if t.end_time_ms)
        lines.append(
            f"listing {case} | {number} | created {at(listing.creation_time_ms)} | "
            f"started {at(listing.start_time_ms)} | ended {at(listing.end_time_ms)} | "
            f"{len(actors)} footer actors ready {at(min(ready, default=0))}-"
            f"{at(max(ready, default=0))} | {len(calls)} footer calls, first sent "
            f"{at(min(called, default=0))}, last sent {at(max(called, default=0))}, "
            f"first back {at(back[0] if back else 0)}, last back "
            f"{at(back[-1] if back else 0)}"
        )
    return lines


# Experiment only (round 15): the read task sizings a job can rotate through, as the
# RAY_DATA_PARQUET_BIN_PACKING_* switches each one sets. All keep 512 MiB as the
# largest task. "first_quarter" and "first_all" pack a read's first (CPUs / 4) or
# (CPUs) tasks to 128 MiB; "grow" sizes each task to the bytes listed so far over
# (CPUs / 4), no less than 128 MiB; "fit" holds the listing and sizes every task
# to its bytes over the CPUs, no less than 128 MiB.
_MIB = 1024 * 1024
_SIZINGS = {
    "base": {},
    "first_quarter": {"SMALL_BYTES": 128 * _MIB, "BINS_PER_CPU": 0.25},
    "first_all": {"SMALL_BYTES": 128 * _MIB, "BINS_PER_CPU": 1},
    "grow": {"GROW_MIN_BYTES": 128 * _MIB, "BINS_PER_CPU": 0.25},
    "fit": {"FIT_MIN_BYTES": 128 * _MIB, "BINS_PER_CPU": 1},
    "small32": {"SMALL_READ_BYTES_PER_CPU": 32 * _MIB},
    "small64": {"SMALL_READ_BYTES_PER_CPU": 64 * _MIB},
    "small128": {"SMALL_READ_BYTES_PER_CPU": 128 * _MIB},
}
_SIZING_SWITCHES = sorted({key for sizing in _SIZINGS.values() for key in sizing})

# Experiment only (rounds 17 and 18): settings a run can take that are not read task
# sizings. "v1" reads with the old Parquet reader; "footer32" and "footer64" give the
# new reader's listing that many footer reader actors (8 by default); "disk" and
# "v1_disk" shuffle through local disk, as Ray Data does by default, with the new and
# old reader; "noest128" sizes the new reader's tasks as before the decoded-size
# estimate (128 MiB of the read columns' uncompressed bytes, no memory request) and
# "noest512" the same way at 512 MiB. Round 19, the new reader's listing: "tasks16" reads
# footers in plain tasks instead of the 8 actors; "results10" has a footer call return
# its ten files as one object instead of ten; "blocks10" also emits them as one listing
# block instead of ten; "tasks_blocks10" is "tasks16" and "blocks10" together;
# "nofooter" reads no footers, a file a task. Round 20, Q6: "tasks64" is "tasks16" with
# 64 footer tasks in flight instead of 16; "shards8" and "shards32" list the files when
# the query is planned and give the listing that many tasks, each reading its share of
# the footers in plain tasks and packing its own read tasks; "noprune" keeps every row
# group without testing its statistics against the filter; "nofusion" keeps the read
# its own operator; "reserve10" lets an operator reserve a tenth of the cluster's
# resources between them instead of half. Round 21, Q6, all with footers in plain
# tasks: "coalesce64" and "coalesce128" merge a file's neighbouring row groups into read
# units of that many MiB of estimated decoded data ("coalesce128_actors" with the 8
# actors instead); "shards8_coalesce128" is both changes. Round 22, Q6: "filtercols"
# sums l_discount instead of the revenue, so the read takes only the three filter
# columns and never touches l_extendedprice (the most that decoding it only for
# matching rows could save); "tasks16_filtercols" is the same with footers in tasks.
# Round 23, the high-cardinality aggregate test: "bin64" packs read tasks to 64 MiB of
# estimated decoded data, as that test sets it; "noest64" packs them to 64 MiB of the
# read columns' uncompressed bytes, as before the estimate. Round 25: "bin256" packs them
# to 256 MiB of estimated decoded data.
_FOOTER_ACTORS = "RAY_DATA_PARQUET_FOOTER_NUM_ACTORS"
_BY_UNCOMPRESSED = "RAY_DATA_PARQUET_SIZE_BY_UNCOMPRESSED"
_BIN_BYTES = "RAY_DATA_PARQUET_BIN_PACKING_BYTES"
_FOOTER_TASKS = "RAY_DATA_PARQUET_FOOTER_TASKS"
_FOOTER_RESULTS = "RAY_DATA_PARQUET_FOOTER_RESULT_BATCH_SIZE"
_NO_FOOTERS = "RAY_DATA_PARQUET_LISTING_NO_FOOTERS"
_MANIFEST_PER_RESULT = "RAY_DATA_PARQUET_LISTING_MANIFEST_PER_RESULT"
_FOOTER_INFLIGHT = "RAY_DATA_PARQUET_FOOTER_MAX_INFLIGHT_BATCHES"
_LIST_SHARDS = "RAY_DATA_LIST_FILES_SHARDS"
_NO_PRUNING = "RAY_DATA_PARQUET_LISTING_NO_RG_PRUNING"
_NO_FUSION = "RAY_DATA_NO_READ_FUSION"
_COALESCE = "RAY_DATA_PARQUET_FOOTER_COALESCE_BYTES"
Q6_SUM_DISCOUNT = "TPCH_Q6_SUM_DISCOUNT"
_RUN_SETTINGS = {
    "v1": {"use_datasource_v2": False},
    "footer32": {_FOOTER_ACTORS: 32},
    "footer64": {_FOOTER_ACTORS: 64},
    "disk": {"use_disk_based_hash_shuffle": True},
    "v1_disk": {"use_datasource_v2": False, "use_disk_based_hash_shuffle": True},
    "noest128": {_BY_UNCOMPRESSED: 1, _BIN_BYTES: 128 * _MIB},
    "noest512": {_BY_UNCOMPRESSED: 1},
    "bin64": {_BIN_BYTES: 64 * _MIB},
    "bin256": {_BIN_BYTES: 256 * _MIB},
    "noest64": {_BY_UNCOMPRESSED: 1, _BIN_BYTES: 64 * _MIB},
    "tasks16": {_FOOTER_TASKS: 1},
    "results10": {_FOOTER_RESULTS: 10},
    "blocks10": {_FOOTER_RESULTS: 10, _MANIFEST_PER_RESULT: 1},
    "tasks_blocks10": {_FOOTER_TASKS: 1, _FOOTER_RESULTS: 10, _MANIFEST_PER_RESULT: 1},
    "nofooter": {_NO_FOOTERS: 1},
    "tasks64": {_FOOTER_TASKS: 1, _FOOTER_INFLIGHT: 64},
    "shards8": {_LIST_SHARDS: 8, _FOOTER_TASKS: 1},
    "shards32": {_LIST_SHARDS: 32, _FOOTER_TASKS: 1},
    "noprune": {_NO_PRUNING: 1},
    "nofusion": {_NO_FUSION: 1},
    "reserve10": {"op_resource_reservation_ratio": 0.1},
    "filtercols": {Q6_SUM_DISCOUNT: 1},
    "tasks16_filtercols": {_FOOTER_TASKS: 1, Q6_SUM_DISCOUNT: 1},
    "coalesce64": {_FOOTER_TASKS: 1, _COALESCE: 64 * _MIB},
    "coalesce128": {_FOOTER_TASKS: 1, _COALESCE: 128 * _MIB},
    "coalesce128_actors": {_COALESCE: 128 * _MIB},
    "shards8_coalesce128": {
        _LIST_SHARDS: 8,
        _FOOTER_TASKS: 1,
        _COALESCE: 128 * _MIB,
    },
}
_RUN_ENV = (
    _FOOTER_ACTORS,
    _BY_UNCOMPRESSED,
    _BIN_BYTES,
    _FOOTER_TASKS,
    _FOOTER_RESULTS,
    _NO_FOOTERS,
    _MANIFEST_PER_RESULT,
    _FOOTER_INFLIGHT,
    _LIST_SHARDS,
    _NO_PRUNING,
    _NO_FUSION,
    _COALESCE,
    Q6_SUM_DISCOUNT,
)
_CONTEXT_FIELDS = (
    "use_datasource_v2",
    "use_disk_based_hash_shuffle",
    "op_resource_reservation_ratio",
)
_CONTEXT_DEFAULTS = {}
# Experiment only: the dataset a query last executed, for printing its plans.
LAST_DATASET = []


def note_dataset(dataset) -> None:
    LAST_DATASET[:] = [dataset]


def plan_report(case: str) -> list:
    """The logical and physical plans of the run's dataset, a line each."""
    from ray.data._internal.util import explain_plan

    if not LAST_DATASET:
        return []
    text = explain_plan(LAST_DATASET[0]._logical_plan)
    return [f"plan {case} | {line}" for line in text.splitlines() if line.strip()]


def listing_profile(case: str) -> list:
    """Lines summing the timings the listing left in the cluster's key-value store."""
    import json

    from ray.experimental.internal_kv import (
        _internal_kv_del,
        _internal_kv_get,
        _internal_kv_list,
    )

    found = {}
    for key in _internal_kv_list("tpch_prof:"):
        value = _internal_kv_get(key)
        if value:
            found.setdefault(key.decode().split(":")[1], []).append(json.loads(value))
    _internal_kv_del("tpch_prof:", del_by_prefix=True)

    def total(records, field):
        return sum(record[field] for record in records)

    lines = []
    listings, footers = found.get("listing", []), found.get("footer", [])
    if listings:
        took = sorted(r["ended"] - r["marks"]["entered"] for r in listings)
        parts = {k: total(listings, k) for k in ("waiting", "fetching", "manifests")}
        parts["yielded"] = total(listings, "yielded")
        lines.append(
            f"profile {case} | listing | {len(listings)} tasks | "
            f"{total(listings, 'files')} files | "
            f"{total(listings, 'manifests_out')} manifests | seconds sum {sum(took):.2f} "
            f"longest {took[-1]:.2f} | "
            + " | ".join(f"{k} {v:.2f}" for k, v in parts.items())
            + f" | other {sum(took) - sum(parts.values()):.2f}"
        )
    if footers:
        calls = sorted(r["call_s"] for r in footers)
        lines.append(
            f"profile {case} | footers | {len(footers)} calls | "
            f"{total(footers, 'files')} files | call seconds sum {sum(calls):.2f} "
            f"median {calls[len(calls) // 2]:.3f} longest {calls[-1]:.3f} | "
            f"thread seconds fetch {total(footers, 'fetch_s'):.2f} "
            f"filter {total(footers, 'filter_s'):.2f} "
            f"sizing {total(footers, 'sizing_s'):.2f} "
            f"chunks {total(footers, 'chunks_s'):.2f} | "
            f"row groups {total(footers, 'row_groups')} "
            f"kept {total(footers, 'kept')} "
            f"fully matched {total(footers, 'fully_matched')} | "
            f"read units {total(footers, 'chunks')} | "
            f"leaf columns {max(r['leaves_read'] for r in footers)} of "
            f"{max(r['leaves'] for r in footers)} | "
            f"filtered files {total(footers, 'filtered_files')}"
        )
    return lines


def set_sizing(sizing: str):
    assert sizing in _SIZINGS or sizing in _RUN_SETTINGS, sizing
    for switch in _SIZING_SWITCHES:
        os.environ.pop(f"RAY_DATA_PARQUET_BIN_PACKING_{switch}", None)
    for switch, value in _SIZINGS.get(sizing, {}).items():
        os.environ[f"RAY_DATA_PARQUET_BIN_PACKING_{switch}"] = str(value)
    # All are read on the driver when a query is planned, so they can change per run.
    context = ray.data.DataContext.get_current()
    for field in _CONTEXT_FIELDS:
        _CONTEXT_DEFAULTS.setdefault(field, getattr(context, field))
        setattr(context, field, _CONTEXT_DEFAULTS[field])
    for variable in _RUN_ENV:
        os.environ.pop(variable, None)
    for setting, value in _RUN_SETTINGS.get(sizing, {}).items():
        if setting in _RUN_ENV:
            os.environ[setting] = str(value)
        else:
            setattr(context, setting, value)
    print(
        f"run settings {sizing}: v2={context.use_datasource_v2} "
        f"disk_shuffle={context.use_disk_based_hash_shuffle} "
        f"reservation={context.op_resource_reservation_ratio} "
        + " ".join(
            f"{v.replace('RAY_DATA_', '')}={os.environ.get(v, 'default')}"
            for v in _RUN_ENV
        ),
        flush=True,
    )


# The lines of a run's report that are printed again at the very end of the log.
_KEPT_LINE_PARTS = (
    "| Read",
    "| ListFiles",
    "| Project",
    "read_footers",
    "profile ",
    "plan ",
    "HashAggregate",
    "DiskHash",
)


def run_tpch_benchmark(name: str, benchmark_fn, repeat: int = 1, report_tasks=False):
    # This limit is ~2x the worst p90 observed in Ray 2.59.
    #
    # TODO: Ratchet it down as shuffle scalability improves.
    # Experiment only: TPCH_MAX_SCHED_LOOP_S lifts the limit so a slow run still reports.
    benchmark = Benchmark(
        max_sched_loop_duration_s=float(os.environ.get("TPCH_MAX_SCHED_LOOP_S", 2))
    )
    # Experiment only: TPCH_REPEAT overrides the run count, TPCH_TIME_BUDGET_S stops
    # starting runs once it has passed, and TPCH_SIZING_ROTATION (names from
    # _SIZINGS, comma separated) gives run i the i-th sizing, going round the list.
    repeat = int(os.environ.get("TPCH_REPEAT", repeat))
    time_budget_s = float(os.environ.get("TPCH_TIME_BUDGET_S", "inf"))
    rotation = [s for s in os.environ.get("TPCH_SIZING_ROTATION", "").split(",") if s]
    first_sizing = os.environ.get("TPCH_ALTERNATE_FIT_FIRST")  # round 14's switch
    if first_sizing and not rotation:
        rotation = [first_sizing, "fit" if first_sizing == "base" else "base"]
    report_tasks = report_tasks or os.environ.get("TPCH_REPORT_TASKS") == "1"
    benchmark_started = time.time()
    reports, run_lines, read_lines = [], [], []
    for run in range(repeat):  # the first run is cold, the rest warm
        if run and time.time() - benchmark_started > time_budget_s:
            print(
                f"sizing stop {name} before run {run}: time budget passed", flush=True
            )
            break
        sizing = "default"
        case = name if run == 0 else f"{name}_warm{run}"
        if rotation:
            sizing = rotation[run % len(rotation)]
            set_sizing(sizing)
            # The sizing is in the case name so that the last line names it.
            case = f"{name}_run{run}_{sizing}"
        started = time.time()
        benchmark.run_fn(case, benchmark_fn)
        returned = time.time()
        run_seconds = benchmark.result.get(case, {}).get("time", returned - started)
        run_lines.append(
            f"sizing run {name} run={run} sizing={sizing} seconds={run_seconds:.2f}"
        )
        print(run_lines[-1], flush=True)
        if report_tasks:
            try:
                report = task_report(case, started, returned)
            except Exception as error:  # the report must not fail a finished run
                report = [f"stage {case}: report failed: {error!r}"]
            # Printed after each run and again at the end: Buildkite keeps only the
            # tail of the log and has dropped the last lines of some jobs.
            try:
                report += listing_profile(case)
                if os.environ.get("TPCH_PLANS") == "1" and run < len(rotation):
                    report += plan_report(case)
            except Exception as error:
                report.append(f"profile {case}: failed: {error!r}")
            print("\n".join(report), flush=True)
            reports += report
            kept = [
                line
                for line in report
                if any(part in line for part in _KEPT_LINE_PARTS)
            ]
            read_lines += [line for line in kept if not line.startswith("p")]
            # The job log loses lines when it is long; the result file does not.
            benchmark.result.setdefault(case, {})["report"] = kept
    benchmark.write_result()
    print("\n".join(run_lines), flush=True)
    seconds = {
        case: round(metrics["time"], 2) for case, metrics in benchmark.result.items()
    }
    if report_tasks:
        print("\n".join(reports))
        # Again at the very end, so that every run's read tasks survive in the tail.
        print("\n".join(read_lines))
        print(f"{name} runs: {seconds}", flush=True)
        sys.stderr.flush()
        time.sleep(20)  # let the log shipper pick the last lines up
    return seconds


def print_timeline(dataset, started: float, returned: float):
    """Print each operator's block and task times, in seconds after ``started``."""
    seconds = int(returned - started) + 2

    def cumulative(values):
        out, total = [], 0
        for value in values:
            total += value
            out.append(f"{total:.0f}")
        return " ".join(out)

    def walk(stats):
        for parent in stats.parents or []:
            walk(parent)
        for name, blocks in stats.metadata.items():
            tasks = {}
            blocks_ended, rows_ended = [0] * seconds, [0.0] * seconds
            for block in blocks:
                e = block.exec_stats
                if e is None or not e.start_unix_time_s:
                    continue
                start = e.start_unix_time_s - started
                end = start + e.wall_time_s
                key = e.task_idx if e.task_idx is not None else -len(tasks) - 1
                task = tasks.setdefault(
                    key, [start, end, end, 0, 0.0, 0.0, 0.0]
                )  # start, first block end, end, rows, block s, cpu s, worker's task s
                task[0], task[1] = min(task[0], start), min(task[1], end)
                task[2] = max(task[2], end)
                task[3] += block.num_rows or 0
                task[4] += e.wall_time_s
                task[5] += e.cpu_time_s or 0
                if block.task_exec_stats is not None:
                    task[6] = max(task[6], block.task_exec_stats.task_wall_time_s)
                second = min(max(int(end), 0), seconds - 1)
                blocks_ended[second] += 1
                rows_ended[second] += (block.num_rows or 0) / 1e6
            if not tasks:
                print(f"timeline {name[:45]}: no block times")
                continue
            ran = list(tasks.values())
            print(
                f"timeline {name[:45]}: {sum(blocks_ended)} blocks, {len(ran)} tasks, "
                f"first starts {min(t[0] for t in ran):.2f} s, first block ends "
                f"{min(t[1] for t in ran):.2f} s, last ends {max(t[2] for t in ran):.2f} s; "
                f"block seconds {sum(t[4] for t in ran):.0f}, cpu seconds "
                f"{sum(t[5] for t in ran):.0f}, worker task seconds {sum(t[6] for t in ran):.0f}"
            )
            if sum(blocks_ended) < 20:
                continue
            print("  blocks ended by each second: " + cumulative(blocks_ended))
            if sum(rows_ended) > 1:
                print("  million rows ended by each second: " + cumulative(rows_ended))
            if len(ran) < 20:
                continue
            running = [
                sum(1 for t in ran if t[0] <= second + 0.5 < t[2])
                for second in range(seconds)
            ]
            print(
                "  tasks running at each half second mark: "
                + " ".join(map(str, running))
            )
            for low, high in ((0, 4), (4, 8), (8, 16), (16, 24), (24, 1e9)):
                group = [t for t in ran if low <= t[0] < high]
                if group:
                    n = len(group)
                    print(
                        f"  tasks started in {low}-{high:.0f} s: {n}, first block start to "
                        f"last block end {sum(t[2] - t[0] for t in group) / n:.2f} s each, "
                        f"first block ends after {sum(t[1] - t[0] for t in group) / n:.2f} s, "
                        f"worker task {sum(t[6] for t in group) / n:.2f} s, "
                        f"{sum(t[3] for t in group) / n / 1e6:.2f} M rows"
                    )

    walk(dataset._raw_stats())
    print(f"timeline query returned at {returned - started:.2f} s")
