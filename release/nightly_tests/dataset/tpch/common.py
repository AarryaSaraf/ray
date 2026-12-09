import argparse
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
    ds = ray.data.read_parquet(path)

    if table_name in TABLE_COLUMNS:
        ds = ds.rename_columns(TABLE_COLUMNS[table_name])

    return ds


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
        return [f"tasks {case}: listing failed: {failure}"]
    driver_node = ray.get_runtime_context().get_node_id()
    node_ids = sorted(
        (node["NodeID"] for node in ray.nodes() if node.get("Alive")),
        key=lambda node_id: (node_id != driver_node, node_id),
    )
    node_names = {node_id: f"n{i}" for i, node_id in enumerate(node_ids)}
    groups = {}
    for task in tasks:
        created = task.creation_time_ms
        if created is None or not started <= created / 1000 <= returned:
            continue
        groups.setdefault(task.name or task.func_or_class_name, []).append(task)
    seconds = int(returned - started) + 2
    lines = [
        f"tasks {case}: {len(tasks)} task records fetched (limit {limit}), "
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
            f"tasks {case} | {name[:60]} | {len(group)} tasks, min/median/max: created "
            f"{spread(created)} s, started {spread([r[0] for r in ran])} s, ended "
            f"{spread([r[1] for r in ran])} s, waited {spread([r[0] - r[2] for r in ran])} s, "
            f"ran {spread([r[1] - r[0] for r in ran])} s; most at once {most}; per node "
            + " ".join(f"{node}:{count}" for node, count in sorted(per_node.items()))
        )
        if "Read" not in name and "ListFiles" not in name:
            continue
        if len(group) <= 100:
            lines.append(
                "  each task, created/started/ended node: "
                + "; ".join(
                    f"{c:.1f}/{s:.1f}/{e:.1f} {node_names.get(t.node_id, '?')}"
                    for s, e, c, t in sorted(ran, key=lambda r: r[2])
                )
            )
            continue
        lines.append(
            "  created by each second: "
            + " ".join(
                str(sum(1 for c in created if c < second + 1))
                for second in range(seconds)
            )
        )
        lines.append(
            "  running at each half second mark: "
            + " ".join(
                str(sum(1 for s, e, _, _ in ran if s <= second + 0.5 < e))
                for second in range(seconds)
            )
        )
    return lines


def run_tpch_benchmark(name: str, benchmark_fn, repeat: int = 1, report_tasks=False):
    # This limit is ~2x the worst p90 observed in Ray 2.59.
    #
    # TODO: Ratchet it down as shuffle scalability improves.
    benchmark = Benchmark(max_sched_loop_duration_s=2)
    reports = []
    for run in range(repeat):  # the first run is cold, the rest warm
        case = name if run == 0 else f"{name}_warm{run}"
        started = time.time()
        benchmark.run_fn(case, benchmark_fn)
        returned = time.time()
        if report_tasks:
            try:
                reports += task_report(case, started, returned)
            except Exception as error:  # the report must not fail a finished run
                reports.append(f"tasks {case}: report failed: {error!r}")
    benchmark.write_result()
    seconds = {
        case: round(metrics["time"], 2) for case, metrics in benchmark.result.items()
    }
    # Printed last so that it is in the tail of the log that Buildkite keeps.
    for line in reports:
        print(line)
    if report_tasks:
        print(f"{name} runs: {seconds}")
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
