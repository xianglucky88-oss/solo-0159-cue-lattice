"""Deterministic finite-state rule graphs over CTC-collapsed label sequences.

A rule graph is a deterministic finite state machine whose alphabet is the
non-blank vocabulary classes.  It is applied to the sequence obtained by
merging adjacent equal raw frame labels and dropping the blank class.  A
transition that the graph does not recognise sends the rule to an implicit
permanent rejecting (dead) state: such a sequence can never be accepted by
that rule.

The graph is stored canonically as per-state sorted ``(label, next_state)``
edges plus an explicit start state and accepting set.  Several convenient
construction shapes are accepted by :class:`RuleGraph` so callers can pass
dict-of-dicts, edge triples or dense rows.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from hashlib import sha256
from typing import Any

from ..errors import InputError

Label = int | str
StateId = int

_DEAD = -1


def _state_id(value: Any, what: str) -> int:
    if type(value) is not int or isinstance(value, bool):
        raise InputError(f"rule graph {what} must be an integer state id")
    if value < 0:
        raise InputError(f"rule graph {what} must be non-negative")
    return value


def _label_key(label: Label) -> tuple[int, Any]:
    if type(label) is int and not isinstance(label, bool):
        return (0, label)
    if isinstance(label, str):
        return (1, label)
    raise InputError("rule graph transition labels must be integer class indices or class names")


class CompiledGraph:
    """A :class:`RuleGraph` bound to one vocabulary (integer label alphabet)."""

    __slots__ = ("graph", "maps", "start", "accepting", "state_count", "rule_ref")

    def __init__(self, graph: "RuleGraph", maps: tuple[dict[int, int], ...],
                 start: int, accepting: frozenset[int], state_count: int,
                 rule_ref: Any = None) -> None:
        self.graph = graph
        self.maps = maps
        self.start = start
        self.accepting = accepting
        self.state_count = state_count
        self.rule_ref = rule_ref

    def step(self, state: int, label: int) -> int:
        if state == _DEAD:
            return _DEAD
        return self.maps[state].get(label, _DEAD)

    def accepts_sequence(self, sequence: Iterable[int]) -> bool:
        state = self.start
        for label in sequence:
            state = self.step(state, label)
            if state == _DEAD:
                return False
        return state in self.accepting


class RuleGraph:
    """Immutable deterministic rule graph.

    Construction forms (``transitions`` first positional argument):

    * ``{state: {label: next_state}}`` mapping rows;
    * ``{state: [(label, next_state), ...]}`` pair rows;
    * ``[(src, label, dst), ...]`` edge triples;
    * ``[{label: dst, ...}, ...]`` per-state mapping rows indexed by state;
    * a dense row ``[dst_for_label_0, dst_for_label_1, ...]`` (``None``/-1
      marks an unknown transition) inside a state mapping;
    * another :class:`RuleGraph`.

    Accepting states are given with ``accepting`` (or ``accept`` /
    ``finals`` / ``final``); the start state defaults to ``0``.
    """

    __slots__ = (
        "name", "start", "accepting", "state_count", "rows", "maps",
        "fingerprint", "canonical",
    )

    def __init__(self, transitions: Any = (), *, start: int = 0,
                 accepting: Iterable[int] | int | None = None,
                 accept: Iterable[int] | int | None = None,
                 finals: Iterable[int] | int | None = None,
                 final: Iterable[int] | int | None = None,
                 states: int | None = None, state_count: int | None = None,
                 num_states: int | None = None, name: str = "") -> None:
        if not isinstance(name, str):
            raise InputError("rule graph name must be a string")
        start_id = _state_id(start, "start state")

        accept_raw = accepting if accepting is not None else (
            accept if accept is not None else (finals if finals is not None else final))
        accept_set = self._coerce_accepting(accept_raw)

        explicit_count = states if states is not None else (
            state_count if state_count is not None else num_states)
        if explicit_count is not None:
            if type(explicit_count) is not int or isinstance(explicit_count, bool) or explicit_count < 1:
                raise InputError("rule graph state count must be a positive integer")

        edges = self._coerce_edges(transitions)
        max_id = max((start_id, *accept_set, *(src for src, _, _ in edges),
                      *(dst for _, _, dst in edges)), default=0)
        count = explicit_count if explicit_count is not None else max_id + 1
        if start_id >= count or any(s >= count for s in accept_set):
            raise InputError("rule graph start/accepting state outside the declared state count")
        for src, _, dst in edges:
            if src >= count or dst >= count:
                raise InputError("rule graph edge references a state outside the state count")

        maps: list[dict[Label, int]] = [{} for _ in range(count)]
        for src, label, dst in edges:
            existing = maps[src].get(label)
            if existing is not None and existing != dst:
                raise InputError(
                    f"rule graph is not deterministic: state {src} label {label!r} "
                    f"maps to both {existing} and {dst}")
            maps[src][label] = dst

        rows = tuple(
            tuple(sorted(((label, dst) for label, dst in row.items()),
                         key=lambda item: _label_key(item[0])))
            for row in maps
        )
        canonical_edges = tuple(
            (src, label, dst) for src, row in enumerate(rows) for label, dst in row
        )
        canonical = {
            "start": start_id,
            "accepting": sorted(accept_set),
            "edges": [[src, label, dst] for src, label, dst in canonical_edges],
        }
        fingerprint = sha256(
            json.dumps(canonical, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "start", start_id)
        object.__setattr__(self, "accepting", frozenset(accept_set))
        object.__setattr__(self, "state_count", count)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "maps", tuple(maps))
        object.__setattr__(self, "fingerprint", fingerprint)
        object.__setattr__(self, "canonical", canonical)

    # -- construction helpers -------------------------------------------------

    @staticmethod
    def _coerce_accepting(raw: Any) -> set[int]:
        if raw is None:
            return set()
        if type(raw) is int and not isinstance(raw, bool):
            return {_state_id(raw, "accepting state")}
        if isinstance(raw, str):
            raise InputError("accepting states must be integer state ids")
        try:
            items = tuple(raw)
        except TypeError as error:
            raise InputError("accepting states must be an integer or iterable of integers") from error
        return {_state_id(value, "accepting state") for value in items}

    @staticmethod
    def _coerce_edges(transitions: Any) -> tuple[tuple[int, Label, int], ...]:
        if transitions is None:
            return ()
        if isinstance(transitions, RuleGraph):
            return tuple((src, label, dst) for src, row in enumerate(transitions.rows)
                         for label, dst in row)
        if isinstance(transitions, Mapping):
            edges: list[tuple[int, Label, int]] = []
            for src, row in transitions.items():
                src_id = _state_id(src, "transition source")
                edges.extend(RuleGraph._coerce_row(src_id, row))
            return tuple(edges)
        if isinstance(transitions, (list, tuple)) and transitions and all(
                isinstance(row, Mapping) for row in transitions):
            edges = []
            for src, row in enumerate(transitions):
                edges.extend(RuleGraph._coerce_row(src, row))
            return tuple(edges)
        try:
            raw_edges = tuple(transitions)
        except TypeError as error:
            raise InputError("rule graph transitions must be a mapping or edge iterable") from error
        edges = []
        for edge in raw_edges:
            if isinstance(edge, Mapping):
                raise InputError("mapping rows must be keyed by source state")
            if not isinstance(edge, (list, tuple)) or len(edge) != 3:
                raise InputError("rule graph edges must be (source, label, destination) triples")
            src, label, dst = edge
            edges.append((_state_id(src, "transition source"),
                          RuleGraph._coerce_label(label),
                          _state_id(dst, "transition destination")))
        return tuple(edges)

    @staticmethod
    def _coerce_row(src: int, row: Any) -> list[tuple[int, Label, int]]:
        if isinstance(row, Mapping):
            return [(src, RuleGraph._coerce_label(label), _state_id(dst, "transition destination"))
                    for label, dst in row.items()]
        if isinstance(row, (list, tuple)) and row and all(
                isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in row):
            return [(src, RuleGraph._coerce_label(label), _state_id(dst, "transition destination"))
                    for label, dst in row]
        # Dense row: position is the label index, value is the destination.
        result = []
        for label, dst in enumerate(row):
            if dst is None or dst == -1:
                continue
            result.append((src, label, _state_id(dst, "transition destination")))
        return result

    @staticmethod
    def _coerce_label(label: Any) -> Label:
        if type(label) is int and not isinstance(label, bool) and label >= 0:
            return label
        if isinstance(label, str) and label:
            return label
        raise InputError("rule graph labels must be non-negative integer indices or nonempty names")

    @classmethod
    def from_edges(cls, edges: Iterable[tuple[int, int, int]], *, start: int = 0,
                   accepting: Iterable[int] | int = (), states: int | None = None,
                   name: str = "") -> "RuleGraph":
        """Build a graph from ``(source, label, destination)`` triples."""
        return cls(tuple(edges), start=start, accepting=accepting, states=states, name=name)

    @classmethod
    def from_dict(cls, table: Mapping[int, Mapping[Label, int]], *, start: int = 0,
                  accepting: Iterable[int] | int = (), states: int | None = None,
                  name: str = "") -> "RuleGraph":
        """Build a graph from a ``{state: {label: next_state}}`` table."""
        return cls(table, start=start, accepting=accepting, states=states, name=name)

    @classmethod
    def from_matrix(cls, matrix: SequenceLike, *, start: int = 0,
                    accepting: Iterable[int] | int = (), name: str = "") -> "RuleGraph":
        """Build a graph from a dense ``[state][label]`` destination matrix.

        ``-1`` (or ``None``) entries are unknown/rejecting transitions.
        """
        rows = tuple(dict((label, dst) for label, dst in enumerate(row) if dst not in (None, -1))
                     for row in matrix)
        return cls(rows, start=start, accepting=accepting, name=name)

    # -- behaviour ------------------------------------------------------------

    def transition(self, state: int, label: Label) -> int | None:
        """Return the next state, or ``None`` for an unknown transition."""
        if type(state) is not int or state < 0 or state >= self.state_count:
            return None
        return self.maps[state].get(label)

    step = transition

    def accepts_sequence(self, sequence: Iterable[Label]) -> bool:
        """Walk ``sequence``; unknown transitions and non-accepting ends reject."""
        state = self.start
        for label in sequence:
            nxt = self.transition(state, label)
            if nxt is None:
                return False
            state = nxt
        return state in self.accepting

    matches = accepts_sequence
    accept_sequence = accepts_sequence

    def bind(self, vocabulary: Any, rule_ref: Any = None) -> CompiledGraph:
        """Resolve string labels against ``vocabulary`` and validate the alphabet."""
        maps: list[dict[int, int]] = []
        for src, row in enumerate(self.maps):
            compiled: dict[int, int] = {}
            for label, dst in row.items():
                if isinstance(label, str):
                    try:
                        index = vocabulary.names.index(label)
                    except (ValueError, AttributeError) as error:
                        raise InputError(
                            f"rule graph {self.name or '?'} uses unknown class name {label!r}") from error
                else:
                    index = label
                if type(index) is not int or index < 0 or index >= vocabulary.size:
                    raise InputError("rule graph label is outside the vocabulary")
                if index == vocabulary.blank:
                    raise InputError("rule graphs act on collapsed non-blank labels; "
                                     "blank transitions are not part of a rule graph")
                compiled[index] = dst
            maps.append(compiled)
        return CompiledGraph(self, tuple(maps), self.start, frozenset(self.accepting),
                             self.state_count, rule_ref)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "start": self.start,
            "accepting": sorted(self.accepting),
            "transitions": {
                str(src): {str(label): dst for label, dst in row}
                for src, row in enumerate(self.rows) if row
            },
        }

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RuleGraph):
            return self.fingerprint == other.fingerprint
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.fingerprint)

    def __repr__(self) -> str:
        return (f"RuleGraph(states={self.state_count}, start={self.start}, "
                f"accepting={sorted(self.accepting)}, edges={sum(len(r) for r in self.rows)}"
                f"{', name=' + repr(self.name) if self.name else ''})")


# Type alias kept local to avoid importing collections.abc.Sequence at runtime oddities.
try:
    from collections.abc import Sequence as SequenceLike
except ImportError:  # pragma: no cover
    SequenceLike = Iterable  # type: ignore[assignment]


def build_rule_graph(transitions: Any = (), *, start: int = 0,
                     accepting: Iterable[int] | int = (), **kwargs: Any) -> RuleGraph:
    """Functional constructor alias for :class:`RuleGraph`."""
    return RuleGraph(transitions, start=start, accepting=accepting, **kwargs)


def compile_rule_graph(graph: RuleGraph, vocabulary: Any, rule_ref: Any = None) -> CompiledGraph:
    """Bind a :class:`RuleGraph` to a vocabulary."""
    if isinstance(graph, CompiledGraph):
        return graph
    return graph.bind(vocabulary, rule_ref)
