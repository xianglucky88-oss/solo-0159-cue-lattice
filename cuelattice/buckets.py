"""Order physical execution by effective length, with deterministic buckets."""


def frame_buckets(lengths: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    buckets: dict[int, list[int]] = {}
    for position, length in enumerate(lengths):
        bucket = (length - 1).bit_length() if length else -1
        buckets.setdefault(bucket, []).append(position)
    return tuple(tuple(buckets[key]) for key in sorted(buckets))
