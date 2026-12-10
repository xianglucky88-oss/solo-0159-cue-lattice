"""Station-maintained, versioned rule registry.

A rule is addressed by ``(station, rule_id, version)``.  Each recording
declares the complete set of rule identities and versions it applies.  The
registry collects submissions with the following lineage rules:

* an exact key submitted again with identical graph content is collected
  once (a ``duplicate`` outcome);
* the same key with different content is a content conflict and is reported
  (and raises :class:`RuleConflictError` from :meth:`RuleRegistry.submit`);
* a submission or declaration whose version is older than the newest known
  version of the same ``(station, rule_id)`` is flagged as outdated while the
  exact pinned version remains resolvable.

Bulk ingestion returns a :class:`RegistryReport` instead of raising so a
station batch can point out every problem at once.
"""
from __future__ import annotations

from collections.abc import Sequence as SequenceLike
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ..errors import InputError, RuleConflictError
from .graph import RuleGraph

DEFAULT_STATION = "default"


def canon_version(version: Any) -> Any:
    """Normalise version spellings so ``1``, ``"1"`` and ``"v1"`` agree."""
    if type(version) is int and not isinstance(version, bool):
        return version
    if isinstance(version, str):
        text = version.strip()
        if text[:1].lower() == "v" and text[1:].isdigit():
            return int(text[1:])
        if text.isdigit():
            return int(text)
        return text
    raise InputError("rule version must be an integer or a version string")


def version_order_key(version: Any) -> tuple[int, Any]:
    canonical = canon_version(version)
    if isinstance(canonical, int):
        return (0, canonical)
    return (1, str(canonical))


def _looks_like_version(value: Any) -> bool:
    if type(value) is int and not isinstance(value, bool):
        return True
    if isinstance(value, str):
        text = value.strip()
        return text.isdigit() or (text[:1].lower() == "v" and text[1:].isdigit())
    return False


class RuleRef:
    """A declaration of one applicable rule identity and version.

    Accepts ``RuleRef("rule", "v1")``, ``RuleRef("station", "rule", 1)``,
    keyword aliases (``identity=``, ``name=``, ``id=``, ``ver=``,
    ``station_id=`` ...), mappings and ``(station, rule_id, version)`` tuples.
    """

    __slots__ = ("rule_id", "version", "station")

    def __init__(self, rule_id: Any = None, version: Any = None, station: str | None = None,
                 *, identity: Any = None, name: Any = None, rule: Any = None,
                 id: Any = None, ver: Any = None, version_text: Any = None,
                 station_id: Any = None, site: Any = None, group: Any = None,
                 ref: "RuleRef | Mapping[str, Any] | tuple[Any, ...] | None" = None) -> None:
        # Allow RuleRef(other_ref) / RuleRef(mapping) / RuleRef((...)) as first arg.
        if ref is not None and rule_id is None and version is None:
            rule_id = ref
        if isinstance(rule_id, RuleRef):
            object.__setattr__(self, "rule_id", rule_id.rule_id)
            object.__setattr__(self, "version", rule_id.version)
            object.__setattr__(self, "station", rule_id.station)
            return
        if isinstance(rule_id, Mapping):
            return self._init_from_mapping(rule_id)
        if isinstance(rule_id, (tuple, list)):
            return self._init_from_sequence(rule_id)

        rid = rule_id if rule_id is not None else (identity if identity is not None
                                                   else (name if name is not None
                                                         else (rule if rule is not None else id)))
        ver = version if version is not None else (ver if ver is not None else version_text)
        sta = station if station is not None else (station_id if station_id is not None
                                                    else (site if site is not None else group))
        # Three positional arguments may be either
        # (rule_id, version, station) or (station, rule_id, version).  Detect
        # the station-first ordering when the third bound value looks like a
        # version and the second does not.
        if (_looks_like_version(sta) and not _looks_like_version(ver)
                and isinstance(rid, str) and isinstance(sta, (int, str))):
            rid, ver, sta = ver, sta, rid
        if rid is None or not isinstance(rid, str) or not rid:
            raise InputError("rule identity must be a nonempty string")
        if ver is None:
            raise InputError("rule version is required")
        canon_version(ver)  # validates
        if sta is None:
            sta = DEFAULT_STATION
        if not isinstance(sta, str) or not sta:
            raise InputError("station must be a nonempty string")
        object.__setattr__(self, "rule_id", rid)
        object.__setattr__(self, "version", ver)
        object.__setattr__(self, "station", sta)

    def _init_from_mapping(self, data: Mapping[str, Any]) -> None:
        rid = data.get("rule_id", data.get("identity", data.get("name", data.get("id"))))
        ver = data.get("version", data.get("ver", data.get("revision")))
        sta = data.get("station", data.get("station_id", data.get("site", DEFAULT_STATION)))
        if rid is None or ver is None:
            raise InputError("rule reference mapping needs rule_id and version")
        canon_version(ver)
        object.__setattr__(self, "rule_id", str(rid))
        object.__setattr__(self, "version", ver)
        object.__setattr__(self, "station", str(sta or DEFAULT_STATION))

    def _init_from_sequence(self, data: SequenceLike) -> None:
        if len(data) == 2:
            rid, ver = data
            sta = DEFAULT_STATION
        elif len(data) == 3:
            sta, rid, ver = data
        else:
            raise InputError("rule reference tuple must be (rule_id, version) "
                             "or (station, rule_id, version)")
        canon_version(ver)
        object.__setattr__(self, "rule_id", str(rid))
        object.__setattr__(self, "version", ver)
        object.__setattr__(self, "station", str(sta or DEFAULT_STATION))

    @property
    def identity(self) -> str:
        return self.rule_id

    @property
    def key(self) -> tuple[str, str, Any]:
        return (self.station, self.rule_id, canon_version(self.version))

    @property
    def display(self) -> str:
        return f"{self.station}/{self.rule_id}@{self.version}"

    def with_station(self, station: str | None) -> "RuleRef":
        if not station:
            return self
        return RuleRef(self.rule_id, self.version, station)

    def __str__(self) -> str:
        return self.display

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RuleRef):
            return self.key == other.key
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.key)


class VersionedRule:
    """A submitted rule: identity/version reference plus its graph content.

    Common forms::

        VersionedRule(ref, graph)
        VersionedRule("greeting", "v1", graph, station="main")
        VersionedRule(ref=RuleRef(...), graph=graph)
        VersionedRule({"rule_id": "greeting", "version": 1, "graph": graph})
    """

    __slots__ = ("ref", "graph", "content", "submitted_at")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        content = kwargs.pop("content", None)
        submitted_at = kwargs.pop("submitted_at", 0)
        ref = kwargs.pop("ref", None)
        graph = kwargs.pop("graph", None)
        station_kw = (kwargs.pop("station", None) or kwargs.pop("station_id", None)
                      or kwargs.pop("site", None) or kwargs.pop("group", None))

        if args:
            first = args[0]
            if isinstance(first, RuleRef):
                if ref is None:
                    ref = first
                if graph is None:
                    for arg in args[1:]:
                        if isinstance(arg, RuleGraph):
                            graph = arg
                            break
            elif isinstance(first, VersionedRule):
                ref = ref or first.ref
                graph = graph or first.graph
                content = content or first.content
                submitted_at = submitted_at or first.submitted_at
            elif isinstance(first, Mapping):
                if ref is None:
                    ref = RuleRef(first)
                if graph is None:
                    graph = first.get("graph")
                content = content or first.get("content")
            else:
                rid = first
                ver = args[1] if len(args) > 1 and not isinstance(args[1], RuleGraph) else None
                if graph is None:
                    for arg in args[1:]:
                        if isinstance(arg, RuleGraph):
                            graph = arg
                            break
                if ref is None:
                    alias = {k: v for k, v in kwargs.items()
                             if k in ("identity", "name", "rule", "id", "ver",
                                       "version_text")}
                    ref = RuleRef(rid, ver, station_kw, **alias)

        if ref is None:
            rid = kwargs.pop("rule_id", kwargs.pop("identity", kwargs.pop("name",
                                                             kwargs.pop("id", None))))
            ver = kwargs.pop("version", kwargs.pop("ver", kwargs.pop("version_text", None)))
            if rid is not None:
                ref = RuleRef(rid, ver, station_kw)
        if graph is None:
            raise InputError("VersionedRule requires a RuleGraph instance")
        if not isinstance(ref, RuleRef):
            ref = RuleRef(ref)
        if not isinstance(graph, RuleGraph):
            raise InputError("VersionedRule requires a RuleGraph instance")
        self.ref = ref
        self.graph = graph
        self.content = content
        self.submitted_at = submitted_at

    @property
    def station(self) -> str:
        return self.ref.station

    @property
    def rule_id(self) -> str:
        return self.ref.rule_id

    @property
    def version(self) -> Any:
        return self.ref.version

    @property
    def key(self) -> tuple[str, str, Any]:
        return self.ref.key

    @property
    def fingerprint(self) -> str:
        return self.graph.fingerprint

    def __repr__(self) -> str:
        return f"VersionedRule({self.ref.display}, {self.graph!r})"


Rule = VersionedRule
RuleDefinition = VersionedRule
RuleSubmission = VersionedRule


@dataclass(frozen=True, slots=True)
class MissingRule:
    """A rule declaration that no registry entry can satisfy."""

    recording_key: str
    ref: RuleRef

    @property
    def display(self) -> str:
        return f"recording {self.recording_key!r} needs {self.ref.display}"


@dataclass(frozen=True, slots=True)
class OutdatedRule:
    """A resolved rule whose exact version is older than the newest known."""

    recording_key: str | None
    ref: RuleRef
    latest_version: Any

    @property
    def display(self) -> str:
        owner = f"recording {self.recording_key!r} " if self.recording_key else "submission "
        return f"{owner}uses old version {self.ref.display} (latest {self.latest_version})"


@dataclass(frozen=True, slots=True)
class SubmissionOutcome:
    """Result of a single :meth:`RuleRegistry.submit` call."""

    status: str  # "accepted" | "duplicate" | "outdated" | "conflict"
    rule: VersionedRule
    previous_latest: Any = None
    error: RuleConflictError | None = None

    @property
    def accepted(self) -> bool:
        return self.status in ("accepted", "outdated")

    @property
    def duplicate(self) -> bool:
        return self.status == "duplicate"

    @property
    def outdated(self) -> bool:
        return self.status == "outdated"

    @property
    def conflict(self) -> bool:
        return self.status == "conflict"


@dataclass(slots=True)
class RegistryReport:
    """Bulk ingestion / completeness report."""

    accepted: list[VersionedRule] = field(default_factory=list)
    duplicates: list[VersionedRule] = field(default_factory=list)
    conflicts: list[RuleConflictError] = field(default_factory=list)
    outdated: list[OutdatedRule] = field(default_factory=list)
    missing: list[MissingRule] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.conflicts and not self.missing

    def summary(self) -> dict[str, int]:
        return {
            "accepted": len(self.accepted),
            "duplicates": len(self.duplicates),
            "conflicts": len(self.conflicts),
            "outdated": len(self.outdated),
            "missing": len(self.missing),
        }


class RuleRegistry:
    """In-memory, station-scoped versioned rule store."""

    def __init__(self, *, default_station: str = DEFAULT_STATION) -> None:
        if not isinstance(default_station, str) or not default_station:
            raise InputError("default station must be a nonempty string")
        self._default_station = default_station
        self._entries: dict[tuple[str, str, Any], VersionedRule] = {}
        self._order: dict[tuple[str, str], list[Any]] = {}
        self._sequence = 0

    # -- submission -----------------------------------------------------------

    def submit(self, rule: VersionedRule | RuleGraph | Mapping[str, Any] | Any,
               *, station: str | None = None, rule_id: str | None = None,
               version: Any = None, graph: RuleGraph | None = None,
               raise_on_conflict: bool = True) -> SubmissionOutcome | None:
        """Collect one rule submission.

        Returns a :class:`SubmissionOutcome` for accepted/duplicate/outdated
        submissions.  Content conflicts raise :class:`RuleConflictError` by
        default (or return ``None`` after recording nothing when
        ``raise_on_conflict=False``).
        """
        entry = self._coerce_rule(rule, station=station, rule_id=rule_id,
                                  version=version, graph=graph)
        # A ref left at the sentinel default station is interpreted against
        # this registry's configured default station, matching lookup logic.
        if entry.ref.station == DEFAULT_STATION and self._default_station != DEFAULT_STATION:
            entry = VersionedRule(
                ref=entry.ref.with_station(self._default_station),
                graph=entry.graph, content=entry.content, submitted_at=entry.submitted_at)
        key = entry.key
        existing = self._entries.get(key)
        if existing is not None:
            if existing.fingerprint == entry.fingerprint:
                return SubmissionOutcome("duplicate", existing)
            error = RuleConflictError(
                f"rule {entry.ref.display} already exists with different content",
                identity=entry.ref.display, existing=existing.graph, incoming=entry.graph)
            if raise_on_conflict:
                raise error
            return SubmissionOutcome("conflict", entry, error=error)
        self._sequence += 1
        entry = VersionedRule(ref=entry.ref, graph=entry.graph, content=entry.content,
                              submitted_at=self._sequence)
        self._entries[key] = entry
        versions = self._order.setdefault((entry.station, entry.rule_id), [])
        canon = canon_version(entry.version)
        if canon not in versions:
            versions.append(canon)
            versions.sort(key=version_order_key)
        latest = self.latest_version(entry.station, entry.rule_id)
        status = "accepted"
        previous_latest = None
        if latest is not None and canon_version(latest) > canon:
            status = "outdated"
            previous_latest = latest
        return SubmissionOutcome(status, entry, previous_latest)

    register = submit
    add = submit
    put = submit
    ingest_one = submit
    submit_rule = submit
    register_rule = submit
    add_rule = submit

    def ingest(self, rules: Iterable[VersionedRule | Any]) -> RegistryReport:
        """Submit many rules, collecting every conflict/outdated/duplicate."""
        report = RegistryReport()
        for raw in rules:
            outcome = self.submit(raw, raise_on_conflict=False)
            if outcome is None:  # pragma: no cover - defensive
                continue
            if outcome.status == "duplicate":
                report.duplicates.append(outcome.rule)
            elif outcome.status == "conflict":
                if outcome.error is not None:
                    report.conflicts.append(outcome.error)
            else:
                report.accepted.append(outcome.rule)
                if outcome.outdated:
                    report.outdated.append(OutdatedRule(
                        None, outcome.rule.ref, outcome.previous_latest))
        return report

    # -- lookup ---------------------------------------------------------------

    def _resolve_ref(self, ref: RuleRef | Any, station: str | None = None) -> RuleRef:
        if isinstance(ref, RuleRef):
            resolved = ref
        else:
            resolved = RuleRef(ref)
        if station and resolved.station == DEFAULT_STATION and self._default_station != DEFAULT_STATION:
            # Explicit station on the recording overrides the ref's default.
            return resolved.with_station(station)
        if resolved.station == DEFAULT_STATION and self._default_station != DEFAULT_STATION:
            return resolved.with_station(self._default_station)
        return resolved

    def get(self, ref: RuleRef | Any, station: str | None = None) -> VersionedRule:
        resolved = self._resolve_ref(ref, station)
        entry = self._entries.get(resolved.key)
        if entry is None:
            raise KeyError(resolved.display)
        return entry

    def resolve(self, ref: RuleRef | Any, station: str | None = None) -> RuleGraph | None:
        try:
            return self.get(ref, station).graph
        except KeyError:
            return None

    def has(self, ref: RuleRef | Any, station: str | None = None) -> bool:
        return self.resolve(ref, station) is not None

    def missing(self, refs: Iterable[RuleRef | Any], *, station: str | None = None) -> tuple[RuleRef, ...]:
        """Return the declared refs that have no exact registered version."""
        missing = []
        for raw in refs:
            ref = self._resolve_ref(raw, station)
            if ref.key not in self._entries:
                missing.append(ref)
        return tuple(missing)

    @staticmethod
    def _declared_ref(raw_ref: Any) -> RuleRef | None:
        """Coerce a declaration item to a RuleRef.

        Returns ``None`` for self-contained content items (bare graphs or
        full VersionedRule submissions), which do not need registry lookup.
        """
        if isinstance(raw_ref, RuleRef):
            return raw_ref
        if isinstance(raw_ref, VersionedRule):
            return None
        if isinstance(raw_ref, RuleGraph):
            return None
        if isinstance(raw_ref, Mapping):
            if isinstance(raw_ref.get("ref"), RuleRef):
                return raw_ref["ref"]
            if any(k in raw_ref for k in ("rule_id", "identity", "name", "id")):
                return RuleRef(raw_ref)
            return None
        if isinstance(raw_ref, (tuple, list)):
            return RuleRef(raw_ref)
        return RuleRef(raw_ref)

    def missing_for(self, recordings: Iterable[Any]) -> tuple[MissingRule, ...]:
        """Return ``MissingRule`` items for every pure RuleRef declaration."""
        result: list[MissingRule] = []
        for recording in recordings:
            key = getattr(recording, "key", None)
            station = getattr(recording, "station", None)
            for raw_ref in getattr(recording, "rules", ()):
                declared = self._declared_ref(raw_ref)
                if declared is None:
                    continue
                ref = self._resolve_ref(declared, station)
                if ref.key not in self._entries:
                    result.append(MissingRule(str(key), ref))
        return tuple(result)

    query_missing = missing_for
    find_missing = missing_for
    missing_rules = missing_for

    def outdated_for(self, recordings: Iterable[Any]) -> tuple[OutdatedRule, ...]:
        result: list[OutdatedRule] = []
        for recording in recordings:
            key = getattr(recording, "key", None)
            station = getattr(recording, "station", None)
            for raw_ref in getattr(recording, "rules", ()):
                declared = self._declared_ref(raw_ref)
                if declared is None:
                    continue
                ref = self._resolve_ref(declared, station)
                entry = self._entries.get(ref.key)
                if entry is None:
                    continue
                latest = self.latest_version(ref.station, ref.rule_id)
                if latest is not None and canon_version(latest) > canon_version(ref.version):
                    result.append(OutdatedRule(str(key), ref, latest))
        return tuple(result)

    def versions(self, station: str, rule_id: str) -> tuple[Any, ...]:
        return tuple(self._order.get((station, rule_id), ()))

    def latest_version(self, station: str, rule_id: str) -> Any | None:
        versions = self._order.get((station, rule_id))
        return versions[-1] if versions else None

    def rules(self) -> tuple[VersionedRule, ...]:
        return tuple(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)

    # -- coercion -------------------------------------------------------------

    def _coerce_rule(self, rule: Any, *, station: str | None, rule_id: str | None,
                     version: Any, graph: RuleGraph | None) -> VersionedRule:
        if isinstance(rule, VersionedRule):
            return rule
        if isinstance(rule, RuleGraph):
            if rule_id is None or version is None:
                raise InputError("submitting a bare RuleGraph requires rule_id and version")
            ref = RuleRef(rule_id, version, station or self._default_station)
            return VersionedRule(ref=ref, graph=rule)
        if isinstance(rule, RuleRef):
            if graph is None:
                raise InputError("a RuleRef submission needs a graph")
            return VersionedRule(ref=rule, graph=graph)
        if isinstance(rule, Mapping):
            data = dict(rule)
            ref_data = data.get("ref")
            if isinstance(ref_data, RuleRef):
                ref = ref_data
            elif ref_data is not None:
                ref = RuleRef(ref_data)
            else:
                ref = RuleRef(
                    data.get("rule_id", data.get("identity", data.get("name", rule_id))),
                    data.get("version", version),
                    data.get("station", station or self._default_station),
                    identity=data.get("identity"), name=data.get("name"), id=data.get("id"),
                    ver=data.get("ver"), station_id=data.get("station_id"),
                )
            graph_value = data.get("graph", graph)
            if not isinstance(graph_value, RuleGraph):
                raise InputError("rule mapping must contain a RuleGraph under 'graph'")
            return VersionedRule(ref=ref, graph=graph_value, content=data.get("content"))
        raise InputError("rule submission must be a VersionedRule, RuleGraph or mapping")


def check_complete(registry: RuleRegistry, recordings: Iterable[Any]) -> None:
    """Raise :class:`RulesIncomplete` listing every missing declaration."""
    missing = registry.missing_for(recordings)
    if missing:
        from ..errors import RulesIncomplete
        raise RulesIncomplete(missing)
