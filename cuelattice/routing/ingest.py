"""Request ingestion: declared channels/versions must all arrive before solve.

A missing declared channel or version is a completeness failure
(:class:`ChannelsNotReady`), never evidence of dropout.  Dropout is described
exclusively by the per-frame availability matrix in the request.  Report
arrival order and station grouping do not affect the assembled problem.
"""
from dataclasses import dataclass

from .batch import evaluate_routing_batch
from .errors import ChannelsNotReady, ChannelVersionRef
from .recording import RouteRecording
from .types import ChannelBundle, RoutingBatchResult, RoutingRequest, StationReport

@dataclass
class RoutingBatchIngest:
    """Accumulate :class:`StationReport` arrivals for one :class:`RoutingRequest`."""

    request: RoutingRequest
    _deliveries: dict[tuple[str, str], ChannelBundle]
    _station_order: list[str]

    def __init__(self, request: RoutingRequest) -> None:
        self.request = request
        self._deliveries = {}
        self._station_order = []

    # ------------------------------------------------------------- arrivals
    def submit(self, report: StationReport) -> None:
        if report.station not in self._station_order:
            self._station_order.append(report.station)
        for bundle in report.bundles:
            key = (bundle.recording, bundle.channel)
            existing = self._deliveries.get(key)
            if existing is not None:
                if existing != bundle:
                    from ..errors import InputError
                    raise InputError(
                        f"conflicting arrival for {key[0]}/{key[1]}: a different score "
                        "bundle or version was already submitted")
                continue
            self._deliveries[key] = bundle

    def submit_many(self, reports) -> None:
        for report in reports:
            self.submit(report)

    def submit_bundle(self, bundle: ChannelBundle) -> None:
        self.submit(StationReport(bundle.station, (bundle,)))

    # ----------------------------------------------------------- completeness
    def missing_refs(self) -> tuple[ChannelVersionRef, ...]:
        missing: list[ChannelVersionRef] = []
        for ref in self.request.declared_refs():
            bundle = self._deliveries.get(ref.key())
            if (bundle is None or bundle.version != ref.version
                    or bundle.station != ref.station):
                missing.append(ref)
        return tuple(missing)

    def is_ready(self) -> bool:
        return not self.missing_refs()

    def arrived_stations(self) -> tuple[str, ...]:
        return tuple(self._station_order)

    def assemble(self) -> tuple[RouteRecording, ...]:
        missing = self.missing_refs()
        if missing:
            raise ChannelsNotReady(missing)
        recordings: list[RouteRecording] = []
        for request_recording in self.request.recordings:
            bundles = tuple(
                self._deliveries[(request_recording.key, declaration.id)]
                for declaration in request_recording.channels
            )
            recordings.append(RouteRecording(
                key=request_recording.key,
                vocabulary=request_recording.vocabulary,
                bundles=bundles,
                max_switches=request_recording.max_switches,
                target=request_recording.target,
                windows=request_recording.windows,
                availability=request_recording.availability,
                axis=request_recording.axis,
            ))
        return tuple(recordings)

    def evaluate(self, *, reduction: str = "mean", budget=None) -> RoutingBatchResult:
        return evaluate_routing_batch(self.assemble(), reduction=reduction, budget=budget)


def ingest_reports(request: RoutingRequest, reports) -> RoutingBatchIngest:
    ingest = RoutingBatchIngest(request)
    ingest.submit_many(tuple(reports))
    return ingest


def solve_routing_request(request: RoutingRequest, reports=(), *,
                          reduction: str = "mean", budget=None) -> RoutingBatchResult:
    """Convenience entry: ingest all station reports then evaluate the batch."""
    ingest = ingest_reports(request, reports)
    return ingest.evaluate(reduction=reduction, budget=budget)
