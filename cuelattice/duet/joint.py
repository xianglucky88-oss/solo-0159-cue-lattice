"""Joint start distribution of two transcription positions.

Each complete CTC path contributes exactly one pair of start frames, one for
each annotated position.  The computation is a single forward dynamic program
whose coordinate tag is the earlier position's start frame; the later
position's first-entry readout yields every joint cell.  No path list is ever
materialized and the work is proportional to the lattice times the number of
live start coordinates (bounded by the returned cell support).
"""
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import exp

from ..errors import InputError
from ..logarithms import ZERO, logsumexp
from .end import WorkerEnd
from .lattice import Lattice, backward_table, build_lattice, forward_table


@dataclass(frozen=True, slots=True)
class JointCell:
    """One joint start cell in the caller's position axis order."""

    frame_a: int
    frame_b: int
    time_a_ns: int
    time_b_ns: int
    log_mass: float
    log_probability: float

    @property
    def probability(self) -> float:
        return exp(self.log_probability)

    @property
    def time_key(self) -> tuple[int, int]:
        return (self.time_a_ns, self.time_b_ns)


@dataclass(frozen=True, slots=True)
class JointStartDistribution:
    """Normalized joint start distribution of one worker end."""

    recording_id: str
    version: str
    role: str
    positions: tuple[int, int]
    labels: tuple[int, int]
    left_ns: tuple[int, ...]
    log_mass: float
    cells: tuple[JointCell, ...]
    time_log: dict[tuple[int, int], float] = field(default_factory=dict)

    @property
    def probability_mass(self) -> float:
        return sum(cell.probability for cell in self.cells)

    def time_log_probability(self, time_key: tuple[int, int]) -> float:
        return self.time_log.get(time_key, ZERO)

    def time_probability(self, time_key: tuple[int, int]) -> float:
        value = self.time_log.get(time_key, ZERO)
        return 0.0 if value == ZERO else exp(value)

    def matrix(self) -> tuple[tuple[float, ...], ...]:
        """Dense probability matrix indexed by the requested frame axes."""
        frames = len(self.left_ns)
        matrix = [[0.0] * frames for _ in range(frames)]
        for cell in self.cells:
            matrix[cell.frame_a][cell.frame_b] = cell.probability
        return tuple(tuple(row) for row in matrix)

    def log_matrix(self) -> tuple[tuple[float, ...], ...]:
        frames = len(self.left_ns)
        matrix = [[ZERO] * frames for _ in range(frames)]
        for cell in self.cells:
            matrix[cell.frame_a][cell.frame_b] = cell.log_probability
        return tuple(tuple(row) for row in matrix)


@dataclass(slots=True)
class JointDP:
    """Internal DP bundle retaining messages for the adjoint gradient."""

    end: WorkerEnd
    positions: tuple[int, int]
    p: int
    q: int
    lattice: Lattice
    forward: tuple[tuple[float, ...], ...]
    backward: tuple[tuple[float, ...], ...]
    log_mass: float
    cells: dict[tuple[int, int], float]
    tagged: tuple[tuple[dict[int, float], ...], ...]
    pstart: tuple[float, ...]
    q_entry: dict[int, dict[int, float]]


def coerce_positions(positions: Sequence[int]) -> tuple[int, int]:
    if isinstance(positions, (str, bytes)) or not isinstance(positions, Sequence):
        raise InputError("joint query needs exactly two integer transcription positions")
    if len(positions) != 2 or any(type(position) is not int for position in positions):
        raise InputError("joint query needs exactly two integer transcription positions")
    return (positions[0], positions[1])


def validate_positions(target_length: int, positions: Sequence[int]) -> tuple[int, int]:
    first, second = coerce_positions(positions)
    if not (0 <= first < target_length and 0 <= second < target_length):
        raise InputError("joint query positions must refer to existing target positions")
    if first == second:
        raise InputError("the two annotated word slots must be distinct transcription positions")
    return first, second


def _entry_origins(graph, state: int) -> tuple[int, ...]:
    return tuple(origin for origin in graph.predecessors[state] if origin != state)


def run_joint_dp(end: WorkerEnd, positions: Sequence[int]) -> JointDP:
    positions = coerce_positions(positions)
    first, second = validate_positions(len(end.target), positions)
    p, q = sorted((first, second))
    lattice = build_lattice(end)
    graph = lattice.graph
    frames = lattice.frames
    forward, log_mass = forward_table(lattice)
    backward = backward_table(lattice)

    sp = 2 * p + 1
    sq = 2 * q + 1
    origins_p = _entry_origins(graph, sp)
    origins_q = _entry_origins(graph, sq)
    weights = lattice.weights

    # First-entry mass of position p at every candidate frame.
    pstart = [ZERO] * frames
    for frame in range(frames):
        if frame == 0:
            pstart[0] = forward[0][sp]
            continue
        entry = logsumexp(forward[frame - 1][origin] for origin in origins_p)
        if weights[frame][sp] != ZERO and entry != ZERO:
            pstart[frame] = weights[frame][sp] + entry

    # Tagged forward tables: tagged[frame][state] = {p-start frame: log mass}.
    tagged: list[tuple[dict[int, float], ...]] = []
    previous: list[dict[int, float]] = [{} for _ in range(sq + 1)]
    q_entry: dict[int, dict[int, float]] = {}

    for frame in range(frames):
        wf = weights[frame]

        # Read the first-entry event of q at this frame from T_{frame-1}.
        if frame >= 1:
            readout: dict[int, float] = {}
            coordinate_sets = [previous[origin] for origin in origins_q]
            coordinates = set()
            for table in coordinate_sets:
                coordinates.update(table)
            if wf[sq] != ZERO:
                for coordinate in coordinates:
                    entry = logsumexp(table.get(coordinate, ZERO) for table in coordinate_sets)
                    if entry != ZERO:
                        readout[coordinate] = wf[sq] + entry
            if readout:
                q_entry[frame] = readout

        current: list[dict[int, float]] = [{} for _ in range(sq + 1)]
        for state in range(sq + 1):
            if state == sp:
                output: dict[int, float] = {}
                emission = wf[sp]
                if emission != ZERO:
                    for coordinate, mass in previous[sp].items():
                        output[coordinate] = emission + mass
                injection = pstart[frame]
                if injection != ZERO:
                    output[frame] = injection
                current[sp] = output
                continue

            output = current[state]
            predecessors = graph.predecessors[state]
            coordinate_union: set[int] = set()
            for origin in predecessors:
                if origin <= sq:
                    coordinate_union.update(previous[origin])
            emission = wf[state]
            if emission == ZERO:
                continue
            for coordinate in coordinate_union:
                entry = logsumexp(previous[origin].get(coordinate, ZERO)
                                  for origin in predecessors if origin <= sq)
                if entry != ZERO:
                    output[coordinate] = emission + entry

        tagged.append(tuple(current))
        previous = current

    # Assemble canonical cells keyed by (p-start frame, q-start frame).
    cells: dict[tuple[int, int], float] = {}
    for b, readout in q_entry.items():
        suffix = backward[b][sq]
        if suffix == ZERO:
            continue
        for a, entry_mass in readout.items():
            if entry_mass == ZERO:
                continue
            cells[(a, b)] = entry_mass + suffix

    if not cells:
        from ..errors import NoAlignment

        raise NoAlignment(
            f"{end.recording_id}/{end.version}: the two positions have no joint legal start"
        )

    return JointDP(end, positions, p, q, lattice, forward, backward, log_mass,
                   cells, tuple(tagged), tuple(pstart), q_entry)


def _orientation_frames(dp: JointDP, a_canonical_p: int, b_canonical_q: int
                        ) -> tuple[int, int]:
    first, second = dp.positions
    if (first, second) == (dp.p, dp.q):
        return a_canonical_p, b_canonical_q
    return b_canonical_q, a_canonical_p


def distribution_from_dp(dp: JointDP, *, role: str = "") -> JointStartDistribution:
    end = dp.end
    cells: list[JointCell] = []
    time_log: dict[tuple[int, int], float] = {}
    for (a_p, b_q), mass in dp.cells.items():
        frame_a, frame_b = _orientation_frames(dp, a_p, b_q)
        time_key = (end.left_ns[frame_a], end.left_ns[frame_b])
        log_probability = mass - dp.log_mass
        cells.append(JointCell(frame_a, frame_b, time_key[0], time_key[1],
                               mass, log_probability))
        time_log[time_key] = logsumexp((time_log.get(time_key, ZERO), log_probability))
    cells.sort(key=lambda cell: (cell.frame_a, cell.frame_b))
    return JointStartDistribution(end.recording_id, end.version, role or end.role,
                                  dp.positions,
                                  (end.target[dp.positions[0]], end.target[dp.positions[1]]),
                                  end.left_ns, dp.log_mass, tuple(cells), time_log)


def joint_start_distribution(end: WorkerEnd, position_a: int, position_b: int,
                             *, role: str = "") -> JointStartDistribution:
    """Public single-end joint start distribution for two transcription slots."""
    dp = run_joint_dp(end, (position_a, position_b))
    return distribution_from_dp(dp, role=role)
