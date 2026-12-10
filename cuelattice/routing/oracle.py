"""Independent brute-force reference for small routing problems.

Every switch-feasible complete route is enumerated (never used by the
production DP).  Each route is evaluated with the single-channel dense CTC
analyser, so the reference path is independently implemented from the joint
lattice.  Route weights are the window-constrained CTC likelihoods and the
uniform route prior supplies the ``1/|R|`` normalisation.
"""
from dataclasses import dataclass
from math import exp, fsum, log

from ..budget import Budget
from ..errors import BudgetExceeded, NoAlignment
from ..logarithms import logsumexp
from ..utterance import Utterance
from .prepare import Prepared, prepare_routing
from .recording import RouteRecording


@dataclass(frozen=True, slots=True)
class RoutingOracleResult:
    loss: float
    log_compliance_probability: float
    log_route_mass: float
    route_count: int
    enumerated_routes: int
    ctc_feasible_routes: int
    channel_posteriors: tuple[tuple[float, ...], ...]
    gradient: tuple[tuple[tuple[float, ...], ...], ...]
    route_channels: tuple[tuple[int, ...], ...]


def iter_route_indices(prepared: Prepared, *, max_routes: int = 100_000):
    """Yield all routes as tuples of canonical channel indices.

    Switch pruning is exact against ``prepared.kmax``.  Raises
    :class:`BudgetExceeded` when the logical route count exceeds ``max_routes``.
    """
    if prepared.route_count > max_routes:
        raise BudgetExceeded(
            f"routing oracle refuses {prepared.route_count} routes (limit {max_routes})")
    T = prepared.T
    if T == 0:
        yield ()
        return

    def walk(t: int, previous: int, used: int, route: list[int]):
        if t == T:
            yield tuple(route)
            return
        for c in prepared.avail[t]:
            next_used = used + (0 if t == 0 or c == previous else 1)
            if next_used <= prepared.kmax:
                route.append(c)
                yield from walk(t + 1, c, next_used, route)
                route.pop()

    yield from walk(0, -1, 0, [])


def enumerate_routing_routes(recording: RouteRecording, *,
                             max_routes: int = 100_000) -> tuple[tuple[str, ...], ...]:
    """Return all compliant route channel-id sequences for tiny recordings."""
    prepared = prepare_routing(recording)
    ids = recording.channel_ids
    return tuple(tuple(ids[c] for c in route)
                 for route in iter_route_indices(prepared, max_routes=max_routes))


def routing_oracle(recording: RouteRecording, *, max_routes: int = 200_000,
                   ctc_budget: Budget = Budget()) -> RoutingOracleResult:
    """Compute loss / posteriors / gradients by explicit route enumeration."""
    prepared = prepare_routing(recording)
    T, C, V = prepared.T, prepared.C, prepared.V
    routes = tuple(iter_route_indices(prepared, max_routes=max_routes))
    route_count = prepared.route_count

    if T == 0:
        if recording.target:
            # Route set has the single empty route but CTC has no solution.
            raise NoAlignment(f"{recording.key}: empty axis cannot emit target")
        return RoutingOracleResult(
            loss=0.0, log_compliance_probability=0.0, log_route_mass=0.0,
            route_count=1, enumerated_routes=1, ctc_feasible_routes=1,
            channel_posteriors=(), gradient=tuple(() for _ in range(C)),
            route_channels=((),),
        )

    log_weights: list[float] = []
    per_route_grad: list[tuple[tuple[float, ...], ...]] = []
    feasible_routes: list[tuple[int, ...]] = []
    for route in routes:
        rows = tuple(recording.bundles[c].scores[t] for t, c in enumerate(route))
        utterance = Utterance(
            f"{recording.key}#oracle", recording.vocabulary, rows,
            recording.target, recording.windows,
        )
        try:
            from ..analysis import analyze
            analysis = analyze(utterance, budget=ctc_budget)
        except NoAlignment:
            continue
        log_weights.append(-analysis.loss)  # log L_r
        per_route_grad.append(analysis.gradient)  # T x V derivative of -log L_r
        feasible_routes.append(route)

    if not log_weights:
        from .errors import TranscriptNoSolution
        raise TranscriptNoSolution(
            f"{recording.key}: every enumerated route fails the transcript/windows")

    log_mass = logsumexp(log_weights)
    weights = [exp(value - log_mass) for value in log_weights]
    weight_sum = fsum(weights)
    weights = [value / weight_sum for value in weights]

    post = [[0.0] * C for _ in range(T)]
    gradient = [[[0.0] * V for _ in range(T)] for _ in range(C)]
    for weight, route, route_grad in zip(weights, feasible_routes, per_route_grad, strict=True):
        for t, c in enumerate(route):
            post[t][c] += weight
            grad_row = gradient[c][t]
            source_row = route_grad[t]
            for k in range(V):
                grad_row[k] += weight * source_row[k]

    log_compliance = log_mass - log(route_count)
    return RoutingOracleResult(
        loss=-log_mass + log(route_count),
        log_compliance_probability=log_compliance,
        log_route_mass=log_mass,
        route_count=route_count,
        enumerated_routes=len(routes),
        ctc_feasible_routes=len(feasible_routes),
        channel_posteriors=tuple(tuple(row) for row in post),
        gradient=tuple(tuple(tuple(row) for row in channel) for channel in gradient),
        route_channels=tuple(feasible_routes),
    )
