"""Single-recording analysis and equal-weight batch evaluation."""
from math import exp, fsum, log

from ..budget import Budget
from ..errors import InputError
from ..reduction import reduction_scale
from .dp import run_dp
from .errors import RoutingBatchError, RoutingError, RoutingFailure
from .prepare import prepare_routing
from .recording import RouteRecording
from .types import (
    ChannelRouting, RoutingAnalysis, RoutingBatchItem, RoutingBatchResult,
    StationBatchGradient, StationSlotGradient,
)


def analyze_routing(recording: RouteRecording, *, budget: Budget | None = None) -> RoutingAnalysis:
    """Compute the negative-log compliance probability and all per-slot answers.

    The compliance model chooses uniformly among the complete routes admitted
    by availability and the switch cap, then weights each route by its
    window-constrained CTC likelihood of the transcript::

        P(compliance) = (1 / |R|) * sum_{r in R} L_r

    The returned ``loss`` is ``-log P(compliance)``.  Gradients are taken with
    respect to the raw frame scores held by each channel's owning endpoint.

    When ``budget`` is given, the joint lattice cell count
    ``T * Q * C * (K_effective + 1)`` is checked against
    ``Budget.sample_cells`` before the DP runs.
    """
    prepared = prepare_routing(recording)
    if budget is not None:
        budget.check_sample(prepared.T * prepared.Q * prepared.C * prepared.Bd)
    outcome = run_dp(prepared)

    route_count = prepared.route_count
    log_route_count = log(route_count)
    log_mass = outcome.log_mass
    log_compliance = log_mass - log_route_count
    try:
        compliance_probability = exp(log_compliance)
    except OverflowError:  # pragma: no cover - log_compliance <= 0 normally
        compliance_probability = 0.0 if log_compliance < 0 else 1.0

    channels = recording.channel_ids
    stations = tuple(bundle.station for bundle in recording.bundles)
    versions = tuple(bundle.version for bundle in recording.bundles)
    C = prepared.C
    T = prepared.T

    channel_routings: list[ChannelRouting] = []
    for c, channel_id in enumerate(channels):
        posterior = tuple(outcome.channel_posteriors[t][c] for t in range(T))
        gradient = tuple(outcome.gradient[c][t] for t in range(T))
        active = tuple(outcome.active_slots[t][c] for t in range(T))
        channel_routings.append(ChannelRouting(
            channel=channel_id, station=stations[c], version=versions[c],
            posterior=posterior, gradient=gradient, active=active,
        ))

    return RoutingAnalysis(
        key=recording.key,
        loss=-log_mass + log_route_count,
        log_compliance_probability=log_compliance,
        compliance_probability=compliance_probability,
        log_route_mass=log_mass,
        route_count=route_count,
        frames=T,
        max_switches=recording.max_switches,
        channels=channels,
        stations=stations,
        versions=versions,
        channel_posteriors=outcome.channel_posteriors,
        gradient=outcome.gradient,
        active_slots=outcome.active_slots,
        channel_routings=tuple(channel_routings),
    )


def score_routing(recording: RouteRecording) -> float:
    """Return only the negative-log compliance probability of one recording."""
    return analyze_routing(recording).loss


def evaluate_routing_batch(recordings, *, reduction: str = "mean",
                           budget: Budget | None = None) -> RoutingBatchResult:
    """Evaluate a batch with equal recording weights (``mean``) or ``sum``.

    Every recording is solved before any result is published.  If one or more
    recordings fail, :class:`RoutingBatchError` carries all failure reports and
    no :class:`RoutingBatchResult` (hence no submittable gradient) is returned.
    """
    items_input = tuple(recordings)
    if not items_input:
        raise InputError("routing batch must contain at least one recording")
    keys = [recording.key for recording in items_input]
    if len(set(keys)) != len(keys):
        raise InputError("routing batch recording keys must be unique")
    scale = reduction_scale(reduction, len(items_input))

    analyses: list[RoutingAnalysis] = []
    failures: list[RoutingFailure] = []
    for recording in items_input:
        try:
            analyses.append(analyze_routing(recording, budget=budget))
        except RoutingError as error:
            failures.append(RoutingFailure(recording.key, error.kind, str(error)))
        except InputError as error:
            failures.append(RoutingFailure(recording.key, "input_error", str(error)))
    if failures:
        raise RoutingBatchError(tuple(failures))

    batch_loss = fsum(analysis.loss for analysis in analyses) * scale

    batch_items: list[RoutingBatchItem] = []
    station_order: list[str] = []
    station_slots: dict[str, list[StationSlotGradient]] = {}

    for analysis in analyses:
        scaled_gradient = tuple(
            tuple(tuple(value * scale for value in row) for row in channel)
            for channel in analysis.gradient
        )
        scaled_channels: list[ChannelRouting] = []
        for c, routing in enumerate(analysis.channel_routings):
            scaled_grad = tuple(tuple(value * scale for value in row)
                                 for row in routing.gradient)
            scaled_channels.append(ChannelRouting(
                channel=routing.channel, station=routing.station, version=routing.version,
                posterior=routing.posterior, gradient=scaled_grad, active=routing.active,
            ))
            station = routing.station
            if station not in station_slots:
                station_slots[station] = []
                station_order.append(station)
            station_slots[station].append(StationSlotGradient(
                station=station, recording=analysis.key, channel=routing.channel,
                version=routing.version, gradient=scaled_grad,
            ))

        batch_items.append(RoutingBatchItem(
            key=analysis.key, loss=analysis.loss,
            channel_posteriors=analysis.channel_posteriors,
            gradient=scaled_gradient, active_slots=analysis.active_slots,
            channel_routings=tuple(scaled_channels),
            channels=analysis.channels, stations=analysis.stations,
            versions=analysis.versions, route_count=analysis.route_count,
        ))

    station_gradients = tuple(
        StationBatchGradient(station=station, slots=tuple(station_slots[station]))
        for station in station_order
    )
    return RoutingBatchResult(
        loss=batch_loss, reduction=reduction, items=tuple(batch_items),
        station_gradients=station_gradients,
    )
