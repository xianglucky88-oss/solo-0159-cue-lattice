"""Bind a routing recording to the combined CTC x channel x switch lattice."""
from dataclasses import dataclass

from ..graph import Graph, build_graph
from ..logarithms import ZERO
from ..normalization import log_softmax
from ..windows import index_windows
from .errors import NoCompleteRoute, TranscriptNoSolution
from .recording import RouteRecording


@dataclass(frozen=True, slots=True)
class Prepared:
    recording: RouteRecording
    graph: Graph
    logp: tuple[tuple[tuple[float, ...], ...], ...]   # C x T x V log probabilities
    prob: tuple[tuple[tuple[float, ...], ...], ...]   # C x T x V probabilities
    avail: tuple[tuple[int, ...], ...]                # T x available channel indices
    avail_mask: tuple[tuple[bool, ...], ...]           # T x C
    state_allowed: tuple[tuple[bool, ...], ...]        # T x Q window mask
    kmax: int                                          # effective switch dimension
    route_counts: tuple[tuple[tuple[int, ...], ...], ...]  # T x C x (kmax+1)
    route_count: int

    @property
    def T(self) -> int:
        return len(self.avail)

    @property
    def C(self) -> int:
        return len(self.recording.bundles)

    @property
    def V(self) -> int:
        return self.recording.vocabulary.size

    @property
    def Q(self) -> int:
        return len(self.graph.classes)

    @property
    def Bd(self) -> int:
        return self.kmax + 1

    def slot_index(self, q: int, c: int, b: int) -> int:
        return ((q * self.C + c) * self.Bd + b)

    @property
    def stride(self) -> int:
        return self.Q * self.C * self.Bd


def prepare_routing(recording: RouteRecording) -> Prepared:
    """Validate, normalise and count routing-feasible complete selections."""
    vocabulary = recording.vocabulary
    target = recording.target
    frames = recording.frames
    channels = recording.channel_ids
    C = len(channels)
    blank = vocabulary.blank

    graph = build_graph(target, blank)
    windows = index_windows(recording.windows, len(target), frames)

    logp: list[tuple[tuple[float, ...], ...]] = []
    prob: list[tuple[tuple[float, ...], ...]] = []
    for bundle in recording.bundles:
        # Copy into plain Python floats so downstream log-domain math is stable
        # and accepts array-like scalar types as well as built-in numbers.
        clean_rows = tuple(tuple(float(value) for value in row) for row in bundle.scores)
        channel_logp = tuple(log_softmax(row) for row in clean_rows)
        logp.append(channel_logp)
        prob.append(tuple(tuple(_exp_safe(value) for value in row) for row in channel_logp))
    logp_tuple = tuple(logp)
    prob_tuple = tuple(prob)

    if recording.availability is None:
        avail = tuple(tuple(range(C)) for _ in range(frames))
    else:
        index_by_id = {channel: i for i, channel in enumerate(channels)}
        avail = tuple(tuple(index_by_id[channel] for channel in row)
                      for row in recording.availability)
    avail_mask = tuple(tuple(c in row for c in range(C)) for row in avail)

    # The switch dimension never needs more than T-1 transitions.
    kmax = min(recording.max_switches, max(0, frames - 1))

    state_allowed = tuple(
        tuple(_allowed(state, frame, windows) for state in range(len(graph.classes)))
        for frame in range(frames)
    )

    route_counts, route_count = count_routes(avail, C, kmax, frames)
    if route_count == 0:
        raise NoCompleteRoute(f"{recording.key}: {diagnose_no_route(avail, route_count, recording.max_switches, frames)}")

    return Prepared(
        recording=recording, graph=graph, logp=logp_tuple, prob=prob_tuple,
        avail=avail, avail_mask=avail_mask, state_allowed=state_allowed,
        kmax=kmax, route_counts=route_counts, route_count=route_count,
    )


def _exp_safe(log_value: float) -> float:
    # log_softmax values are finite for validated scores; exp never overflows
    # because the maximum shifted log-probability is exactly 0.
    from math import exp
    return exp(log_value)


def _allowed(state: int, frame: int, windows: dict) -> bool:
    if state % 2 == 0:
        return True
    window = windows.get(state // 2)
    return window is None or window.start <= frame < window.stop


def count_routes(avail: tuple[tuple[int, ...], ...], C: int, kmax: int,
                 frames: int) -> tuple[tuple[tuple[int, ...], ...], int]:
    """Exact number of complete routes with at most ``kmax`` switches.

    Returns the per-frame count tables (frame, channel, used-switches) and the
    total.  Zero frames means the single empty selection.
    """
    if frames == 0:
        return (), 1

    width = kmax + 1
    tables: list[tuple[tuple[int, ...], ...]] = []
    first = [[0] * width for _ in range(C)]
    for c in avail[0]:
        first[c][0] = 1
    tables.append(tuple(tuple(row) for row in first))

    for t in range(1, frames):
        previous = tables[-1]
        current = [[0] * width for _ in range(C)]
        previous_channels = avail[t - 1]
        for c in avail[t]:
            for b in range(width):
                total = previous[c][b] if c in previous_channels else 0
                if b >= 1:
                    total += sum(previous[cp][b - 1] for cp in previous_channels if cp != c)
                current[c][b] = total
        tables.append(tuple(tuple(row) for row in current))

    last = tables[-1]
    total = sum(last[c][b] for c in avail[-1] for b in range(width))
    return tuple(tables), total


def diagnose_no_route(avail: tuple[tuple[int, ...], ...], route_count: int,
                       declared_cap: int, frames: int) -> str:
    """Human-readable reason used in :class:`NoCompleteRoute`."""
    for t, channels in enumerate(avail):
        if not channels:
            return f"frame {t} has no available channel"
    # Minimum switches required by the availability sequence.
    if frames:
        infinity = 10**9
        C = max((max(row, default=-1) for row in avail), default=-1) + 1
        min_switch = [infinity] * C
        for c in avail[0]:
            min_switch[c] = 0
        for t in range(1, frames):
            next_min = [infinity] * C
            for c in avail[t]:
                best = infinity
                for cp in avail[t - 1]:
                    candidate = min_switch[cp] + (cp != c)
                    if candidate < best:
                        best = candidate
                next_min[c] = best
            min_switch = next_min
        required = min(min_switch[c] for c in avail[-1])
        if required > declared_cap:
            return (f"availability requires at least {required} switch(es) but the "
                    f"whole-segment cap is {declared_cap}")
    return f"no complete channel selection under switch cap {declared_cap}"


def ensure_transcript_solution(prepared: Prepared, log_mass: float) -> None:
    if log_mass == ZERO:
        target = prepared.recording.target
        raise TranscriptNoSolution(
            f"{prepared.recording.key}: a complete route exists but CTC folding cannot "
            f"produce target {target} within the declared windows"
        )
