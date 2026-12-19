"""The cost of one segment of a DSpark worker call of DeepSeek V4.1.

A work is identified by its coordinates (:class:`Work`), and the stored points of the
runs the PerfDB reads answer a query, in this order:

1. the point that has the coordinates of the query (``exact``);
2. the points that surround the query among those that share its discrete facts
   (``interpolated``): a prefill linearly along its batch size, its new tokens and its
   prefix, a decode step along the size of the graph it replays and its prefix;
3. in HYBRID or SOL mode, the analytic model the caller gave (source ``sol``). Its
   residual is calibrated on the stored points; in SOL none is read.

Where several completed runs measured one point, the run that ended last answers, or,
when the caller selects ``repeated_points="mean"``, the mean of the runs. The rows of one
run that share the coordinates are one value, their mean latency.

What a segment does is its stages
(:mod:`simopus.sdk.estimator.operations.compute.segment.stages`). They are the steps of
the operation, so its estimate is the bound of the hardware description for the
segment, and the analytic model prices the same stages under the document of a caller.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar, NamedTuple

from simopus.sdk.contracts.database import DatabaseMode
from simopus.sdk.contracts.runtime.extend import (
    ExtendBatchShape,
    summarize_extend_batch,
)
from simopus.sdk.perfdb.dspark_segment import OP, NativeSegmentQuery
from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.operations.compute.segment.analytic import (
    NativeSegmentAnalyticModel,
    _freeze_analytic_anchors,
)
from simopus.sdk.estimator.operations.compute.segment.stages import (
    as_steps,
    segment_geometry,
    segment_stages,
)
from simopus.sdk.estimator.results.recorder import linear_axis
from simopus.sdk.perfdb.database import PerfDB, PerfDataNotAvailableError
from simopus.sdk.perfdb import dspark as measured_rows
from simopus.sdk.estimator.results.performance_result import PerformanceResult
from simopus.sdk.estimator.operations.query import (
    effective_query_mode,
    require_silicon_or,
)

# The coordinates a work is interpolated along, by the names they are recorded under.
_PREFILL_AXES = ("batch_size", "num_tokens", "prefix_len")
_DECODE_AXES = ("capture_size", "prefix_len")


class Work(NamedTuple):
    """The coordinates of the work of one segment: what its cost depends on.

    The requests of the call are reduced as for every operation
    (``summarize_extend_batch``). A decode step also has the size of the graph it
    replays and the attention variant of that graph; these are ``None`` for a prefill.
    The output budget, the sampling settings, the state of the proposal buffer and the
    run of a row are not coordinates: a step that finds no buffer, or one too small,
    costs what the step costs that finds it ready.

    Example:
        ``Work(2, "decode_target", 4, 24, 262144, 4, "candidate_filtered")``
    """

    tp_size: int
    segment_kind: str
    batch_size: int
    total_extend_tokens: int
    representative_prefix_len: int
    capture_size: int | None
    target_attention_variant: str | None


def work_of(query: NativeSegmentQuery) -> Work:
    """Return the coordinates of the work ``query`` describes."""
    native = query.native_input
    summary = summarize_extend_batch(ExtendBatchShape("EXTEND", native.requests))
    runtime = query._runtime_coordinates(native)
    return Work(
        runtime.tp_size,
        query.segment_kind,
        summary.batch_size,
        summary.total_extend_tokens,
        summary.representative_prefix_len,
        runtime.target_capture_size,
        runtime.target_attention_variant,
    )


def _place(work: Work) -> tuple[tuple[Any, ...], tuple[int, ...]]:
    """Return the discrete facts of a work and its place among the works that share them.

    A prefill is placed by its batch size, its new tokens and its prefix. A decode step
    is placed by the size of the graph it replays and its prefix: a batch smaller than
    its graph costs what the graph costs.

    Example:
        ``_place(Work(2, "decode_target", 9, 54, 4096, 10, "candidate_filtered"))``
        -> ``((2, "decode_target", "candidate_filtered"), (10, 4096))``
    """
    if work.capture_size is None:
        return (work.tp_size, work.segment_kind), (
            work.batch_size,
            work.total_extend_tokens,
            work.representative_prefix_len,
        )
    return (work.tp_size, work.segment_kind, work.target_attention_variant), (
        work.capture_size,
        work.representative_prefix_len,
    )


def _tree(places: Mapping[tuple[int, ...], Work], depth: int = 0) -> Any:
    """Return the places as nested ``(sorted values, {value: subtree})``; leaves are works."""
    if depth == len(next(iter(places))):
        (work,) = places.values()
        return work
    children: dict[int, dict[tuple[int, ...], Work]] = {}
    for place, work in places.items():
        children.setdefault(place[depth], {})[place] = work
    return sorted(children), {
        value: _tree(inner, depth + 1) for value, inner in children.items()
    }


def _surrounding(node: Any, at: tuple[int, ...]) -> list[tuple[Work, float]] | None:
    """Return the works that surround the place ``at`` with their weights, or ``None``.

    The place is interpolated linearly along one coordinate after the other. Along a
    coordinate the nearest stored values on both sides are taken for which the remaining
    coordinates have an answer; a place outside the stored values has none.

    Example:
        works at the prefixes 256 and 512, ``at=(320,)`` ->
        ``[(work at 256, 0.75), (work at 512, 0.25)]``
    """
    if not at:
        return [(node, 1.0)]
    values, children = node
    split = bisect.bisect_left(values, at[0])
    exact = split < len(values) and values[split] == at[0]
    sides = []
    for candidates in (
        reversed(values[: split + exact]),
        values[split:],
    ):
        for value in candidates:
            found = _surrounding(children[value], at[1:])
            if found is not None:
                sides.append((value, found))
                break
        else:
            return None
    (low, below), (high, above) = sides
    if low == high:
        return below
    weight = (at[0] - low) / (high - low)
    return [(work, share * (1 - weight)) for work, share in below] + [
        (work, share * weight) for work, share in above
    ]


class _Points:
    """The stored points of the runs a PerfDB reads: one latency, shape and run for each work."""

    def __init__(
        self, rows: Iterable[tuple[int, NativeSegmentQuery, float]], *, repeated: str
    ) -> None:
        # Rows come by run, the run that ended last coming last. Per work: the values
        # of each run in that order, and the shape of a row of the last run with that run.
        runs: dict[Work, dict[int, list[float]]] = {}
        self.shape = {}
        self.run_id = {}
        for run_id, query, latency in rows:
            work = work_of(query)
            values = runs.setdefault(work, {})
            if run_id not in values:
                self.shape[work], self.run_id[work] = query.to_shape(), run_id
            values.setdefault(run_id, []).append(latency)
        self.latency = {}
        for work, values in runs.items():
            means = [math.fsum(run) / len(run) for run in values.values()]
            self.latency[work] = (
                math.fsum(means) / len(means) if repeated == "mean" else means[-1]
            )
        # The works that share their discrete facts, by place. Of the decode works of
        # one graph and prefix, the fullest batch stands for the graph.
        places: dict[tuple[Any, ...], dict[tuple[int, ...], Work]] = {}
        for work in self.latency:
            facts, place = _place(work)
            group = places.setdefault(facts, {})
            if place not in group or work.batch_size > group[place].batch_size:
                group[place] = work
        self.places = {facts: _tree(group) for facts, group in places.items()}
        self._anchors: dict[tuple[int, str], Any] = {}

    def row(self, work: Work) -> dict[str, Any]:
        """Return the shape of the stored row of ``work`` with the run it belongs to."""
        return {**self.shape[work], "run_id": self.run_id[work]}

    def anchors(self, tp_size: int, segment_kind: str) -> Any:
        """Return the positive timings used to scale the analytical cost of a segment."""
        group = (tp_size, segment_kind)
        if group not in self._anchors:
            rows = tuple(
                (self.shape[work], latency)
                for work, latency in self.latency.items()
                if work.tp_size == tp_size
                and work.segment_kind == segment_kind
                and latency > 0
            )
            self._anchors[group] = _freeze_analytic_anchors(rows) or rows
        return self._anchors[group]


class _Runs:
    """The rows of the runs a PerfDB reads and the points they reduce to."""

    def __init__(self, rows: list[tuple[int, NativeSegmentQuery, float]]) -> None:
        self._rows = rows
        self._points: dict[str, _Points] = {}

    def points(self, repeated: str) -> _Points:
        """Return the points of the rows."""
        if repeated not in self._points:
            self._points[repeated] = _Points(self._rows, repeated=repeated)
        return self._points[repeated]


class DSV41DSparkSegment(Operation):
    """A coordinated TP-group module cost; never add a TP/layer multiplier here."""

    _data_cache: ClassVar[dict] = {}

    def __init__(
        self,
        name: str,
        *,
        shape: Mapping[str, Any],
        analytic_model: NativeSegmentAnalyticModel | None = None,
        repeated_points: str = "latest",
    ) -> None:
        super().__init__(name)
        self._query = NativeSegmentQuery.from_shape(shape)
        self.identity = self._query.to_shape()
        self._work = work_of(self._query)
        if analytic_model is not None and (
            type(analytic_model) is not NativeSegmentAnalyticModel
            or analytic_model.tp_size != self.identity["tp_size"]
        ):
            raise ValueError("native analytic model requires its typed matching TP")
        self.analytic_model = analytic_model
        self.repeated_points = repeated_points

    def steps(self):
        """Return the stages of the segment as its steps, in the order of a layer.

        The geometry of the model is read from its configuration at each call.

        Example:
            a ``decode_tail`` segment of two requests has one step, ``decode_tail``,
            whose work is 32 HBM bytes
        """
        return as_steps(segment_stages(self._query, segment_geometry()))

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        measured_rows.require_database(database)
        cache_key = cls._cache_key(database)
        if cache_key not in cls._data_cache:
            cls._data_cache[cache_key] = _Runs(measured_rows.read_table(database))

    def _query_measured(self, database: PerfDB) -> PerformanceResult:
        """Return the measured or interpolated cost.

        Raises:
            PerfDataNotAvailableError: no stored point answers the query.
        """
        type(self).load_data(database)
        points = (
            type(self)
            ._data_cache[type(self)._cache_key(database)]
            .points(self.repeated_points)
        )
        work = self._work
        if work in points.latency:
            return self._record_query(
                PerformanceResult(points.latency[work], source="silicon"),
                component=OP,
                requested_key=self.identity,
                resolved_key=points.row(work),
                kernel_source="sglang",
                exec_mode=self.identity["exec_mode"],
                resolution="exact",
            )
        facts, place = _place(work)
        found = (
            _surrounding(points.places[facts], place)
            if facts in points.places
            else None
        )
        if found is None:
            raise database.perf_data_not_available(
                OP, "no stored point has the coordinates of the query or surrounds it"
            )
        names = _PREFILL_AXES if work.capture_size is None else _DECODE_AXES
        axes = []
        for axis, name in enumerate(names):
            stored = [_place(anchor)[1][axis] for anchor, _ in found]
            if min(stored) != max(stored):
                axes.append(
                    linear_axis(
                        name,
                        place[axis],
                        min(stored),
                        max(stored),
                        # The share of the anchors above the requested value.
                        math.fsum(
                            share
                            for value, (_, share) in zip(stored, found)
                            if value > place[axis]
                        ),
                    )
                )
        return self._record_query(
            PerformanceResult(
                math.fsum(points.latency[anchor] * share for anchor, share in found),
                source="silicon",
            ),
            component=OP,
            requested_key=self.identity,
            resolved_key=points.row(max(found, key=lambda item: item[1])[0]),
            kernel_source="sglang",
            exec_mode=self.identity["exec_mode"],
            resolution="interpolated",
            axes=tuple(axes),
            row_metadata={
                "anchor_identities": [points.row(anchor) for anchor, _ in found],
                "anchor_weights": [share for _, share in found],
            },
        )

    def query(self, database: PerfDB) -> PerformanceResult:
        try:
            return self._query_measured(database)
        except PerfDataNotAvailableError as error:
            miss = error
        if (
            self.analytic_model is None
            or effective_query_mode(database) == DatabaseMode.SILICON
        ):
            raise miss
        miss_detail = str(miss)
        anchors: Any = ()
        runs = type(self)._data_cache.get(type(self)._cache_key(database))
        if runs is not None:
            anchors = runs.points(self.repeated_points).anchors(
                self._work.tp_size, self._work.segment_kind
            )

        def estimate():
            if self._evidence_active():
                value, metadata = self.analytic_model.estimate(
                    self._query, anchors=anchors
                )
            else:
                value = self.analytic_model._estimate_numeric(
                    self._query, anchors=anchors
                )
                metadata = {}
            return self._record_query(
                PerformanceResult(value, source="sol"),
                component=OP,
                requested_key=self.identity,
                resolved_key=self.identity,
                kernel_source="sglang",
                exec_mode=self.identity["exec_mode"],
                resolution="sol",
                miss_detail=miss_detail,
                row_metadata=metadata,
            )

        return require_silicon_or(database, OP, miss_detail, estimate)
