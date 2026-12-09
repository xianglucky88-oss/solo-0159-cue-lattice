"""Joint start, stop and duration queries for a fixed target occurrence."""
from dataclasses import dataclass
from math import exp

from ..budget import Budget
from ..errors import InputError
from ..logarithms import logsumexp
from ..packed.geometry import DEFAULT_PROBE_LIMIT
from ..packed.messages import forward_trace
from ..packed.prepared import prepare_packed
from ..utterance import Utterance
from .boundaries import boundaries
from .intervals import Interval, assemble_intervals


@dataclass(frozen=True, slots=True)
class TimingDistribution:
    position: int
    label: int
    loss: float
    intervals: tuple[Interval, ...]

    def log_probability(self, *, start: range | None = None, stop: range | None = None,
                        duration: range | None = None) -> float:
        for band in (start, stop, duration):
            if band is not None and (not isinstance(band, range) or band.step != 1):
                raise InputError("timing query bands must be ascending unit-step ranges")
        values = (span.log_probability for span in self.intervals
                  if (start is None or span.start in start)
                  and (stop is None or span.stop in stop)
                  and (duration is None or span.stop - span.start in duration))
        return min(0.0, logsumexp(values))

    def probability(self, *, start: range | None = None, stop: range | None = None,
                    duration: range | None = None) -> float:
        return exp(self.log_probability(start=start, stop=stop, duration=duration))


def timing_distribution(sample: Utterance, position: int, *, budget: Budget = Budget(),
                        probe_limit: int = DEFAULT_PROBE_LIMIT, interval_limit: int = 100_000) -> TimingDistribution:
    if type(position) is not int or not 0 <= position < len(sample.target):
        raise InputError("timing requires a valid target position")
    if type(interval_limit) is not int or interval_limit < 1:
        raise InputError("interval limit must be a positive integer")
    prepared = prepare_packed(sample, budget, probe_limit)
    trace = forward_trace(prepared)
    points = boundaries(prepared, trace, 2 * position + 1)
    return TimingDistribution(position, sample.target[position], -trace.log_mass,
                              assemble_intervals(points, trace.log_mass, interval_limit))
