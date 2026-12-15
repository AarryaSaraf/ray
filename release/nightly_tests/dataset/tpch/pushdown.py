"""Blog benchmark only: single-table queries that Parquet pushdown can answer cheaply.

Each query runs under the cases in TPCH_CASES, like the TPC-H queries (see
``run_blog_cases``). The queries read the files' own column names (column00, ...).
Every run reports ``answer``, so that the readers can be checked against each other.

    profile        min and max of the eleven numeric and date columns of lineitem
    max_shipdate   max(l_shipdate) of lineitem
    count_key      rows of lineitem with l_orderkey above a tenth of its range; the
                   data as generated is ordered by l_orderkey
    count_year     rows of lineitem shipped in 1994; the sorted copy is ordered by
                   l_shipdate
    prefix         rows of part whose p_name starts with "forest"; the sorted copy
                   is ordered by p_name
"""
import argparse
import os
from datetime import datetime

import ray
from ray.data.aggregate import Max, Min
from ray.data.expressions import col

import common

SOURCE_URI = "s3://ray-benchmark-data/tpch/parquet"
# l_orderkey, l_partkey, l_suppkey, l_linenumber, l_quantity, l_extendedprice,
# l_discount, l_tax, l_shipdate, l_commitdate, l_receiptdate.
PROFILE_COLUMNS = [f"column{i:02d}" for i in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12)]


def read(table: str, sf: int) -> ray.data.Dataset:
    base_uri = SOURCE_URI
    if common._layout == "sorted" and table in common.SORTED_TABLES:
        base_uri = os.environ["TPCH_SORTED_URI"]
    return ray.data.read_parquet(f"{base_uri}/sf{sf}/{table}")


def profile(sf: int) -> str:
    aggregates = []
    for column in PROFILE_COLUMNS:
        aggregates += [Min(column), Max(column)]
    result = read("lineitem", sf).aggregate(*aggregates)
    return str(sorted((name, str(value)) for name, value in result.items()))


def max_shipdate(sf: int) -> str:
    return str(read("lineitem", sf).aggregate(Max("column10")))


def count_key(sf: int) -> str:
    # l_orderkey goes up to 6,000,000 times the scale factor.
    return str(read("lineitem", sf).filter(expr=col("column00") > 600_000 * sf).count())


def count_year(sf: int) -> str:
    shipped_in_1994 = (col("column10") >= datetime(1994, 1, 1)) & (
        col("column10") < datetime(1995, 1, 1)
    )
    return str(read("lineitem", sf).filter(expr=shipped_in_1994).count())


def prefix(sf: int) -> str:
    forest = read("part", sf).filter(expr=col("column1").str.starts_with("forest"))
    return str(forest.materialize().count())


QUERIES = {
    "profile": profile,
    "max_shipdate": max_shipdate,
    "count_key": count_key,
    "count_year": count_year,
    "prefix": prefix,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", choices=sorted(QUERIES), required=True)
    parser.add_argument("--sf", type=int, required=True)
    args = parser.parse_args()

    def benchmark_fn():
        return {"sf": args.sf, "answer": QUERIES[args.query](args.sf)}

    common.run_blog_cases(f"pushdown_{args.query}_sf{args.sf}", benchmark_fn)


if __name__ == "__main__":
    ray.init()
    main()
