"""JSON-friendly request parsing for the routing CLI and external callers.

The schema mirrors the Python dataclasses::

    {
      "reduction": "mean",
      "recordings": [
        {
          "key": "rec-1",
          "vocabulary": {"names": ["blank", "a", "b"], "blank": 0},
          "channels": [{"id": "c0", "station": "s1", "version": "v1"}],
          "availability": [["c0", "c1"], ["c0"]],
          "max_switches": 2,
          "target": [1, 2],
          "windows": [[0, 0, 3], [1, 4, 6]],
          "axis": [0.0, 0.05, ...],
          "bundles": [{"channel": "c0", "station": "s1", "version": "v1",
                       "scores": [[...], ...]}]
        }
      ],
      "reports": [
        {"station": "s1", "bundles": [
          {"recording": "rec-1", "channel": "c0", "version": "v1", "scores": [...]}
        ]}
      ]
    }

Either ``channels`` declarations plus top-level ``reports`` (arrival model) or
inline ``bundles`` per recording (assembled model) may be supplied.
"""
from __future__ import annotations

import json
from typing import Any

from ..vocabulary import Vocabulary
from .batch import evaluate_routing_batch
from .ingest import RoutingBatchIngest
from .recording import RouteRecording
from .types import (
    ChannelBundle, ChannelDeclaration, RecordingRequest, RoutingBatchResult,
    RoutingRequest, StationReport,
)


def vocabulary_from_dict(value: Any) -> Vocabulary:
    if isinstance(value, Vocabulary):
        return value
    if isinstance(value, str):
        return Vocabulary((value,))
    if isinstance(value, (list, tuple)):
        return Vocabulary(tuple(str(name) for name in value))
    if isinstance(value, dict):
        names = value.get("names") or value.get("classes") or value.get("labels")
        if not isinstance(names, (list, tuple)) or not names:
            raise ValueError("vocabulary needs a nonempty 'names' list")
        blank = int(value.get("blank", 0))
        return Vocabulary(tuple(str(name) for name in names), blank=blank)
    raise ValueError("unsupported vocabulary specification")


def _channel_declaration(item: dict[str, Any], recording_key: str) -> ChannelDeclaration:
    if "id" in item or "channel" in item:
        channel_id = str(item.get("id") or item.get("channel"))
    else:
        raise ValueError(f"recording {recording_key}: channel declaration needs 'id'")
    station = str(item.get("station", item.get("endpoint", channel_id)))
    version = item.get("version", item.get("rev", "v1"))
    if version is None:
        version = "v1"
    return ChannelDeclaration(id=channel_id, station=station, version=version)


def _bundle_from_dict(item: dict[str, Any], recording_key: str | None = None,
                      default_station: str | None = None) -> ChannelBundle:
    key = str(item.get("recording", recording_key) or "")
    if not key:
        raise ValueError("bundle needs 'recording'")
    channel = str(item.get("channel", item.get("id")))
    station = str(item.get("station", item.get("endpoint", default_station or channel)))
    version = item.get("version", item.get("rev", "v1"))
    scores = item.get("scores", item.get("logits"))
    if scores is None:
        raise ValueError(f"bundle {key}/{channel} needs 'scores'")
    return ChannelBundle.create(
        recording=key, channel=channel, station=station, version=version, scores=scores)


def recording_request_from_dict(data: dict[str, Any]) -> RecordingRequest:
    key = str(data["key"])
    vocabulary = vocabulary_from_dict(data.get("vocabulary", data.get("vocab")))
    windows = data.get("windows", ())
    availability = data.get("availability", data.get("available"))
    axis = data.get("axis", data.get("time_axis", data.get("times")))
    max_switches = int(data.get("max_switches", data.get("switch_limit",
                         data.get("max_switch", 0))))
    target = tuple(int(label) for label in data.get("target", data.get("transcript", ())))

    channel_items = data.get("channels")
    inline_bundles = data.get("bundles", data.get("score_bundles"))
    if channel_items is None and inline_bundles:
        channel_items = [
            {"id": bundle.get("channel", bundle.get("id")),
             "station": bundle.get("station", bundle.get("endpoint")),
             "version": bundle.get("version", bundle.get("rev", "v1"))}
            for bundle in inline_bundles
        ]
    if channel_items is None:
        raise ValueError(f"recording {key}: provide 'channels' declarations or inline 'bundles'")
    channels = tuple(_channel_declaration(item, key) if isinstance(item, dict)
                     else ChannelDeclaration(id=str(item), station=str(item), version="v1")
                     for item in channel_items)
    return RecordingRequest(
        key=key, vocabulary=vocabulary, channels=channels, max_switches=max_switches,
        target=target, windows=tuple(windows), availability=availability, axis=axis,
    )


def station_report_from_dict(data: dict[str, Any]) -> StationReport:
    station = str(data.get("station", data.get("endpoint", "station")))
    bundles = tuple(_bundle_from_dict(item, default_station=station)
                    for item in data.get("bundles", ()))
    return StationReport(station=station, bundles=bundles)


def parse_payload(payload: str | bytes | dict[str, Any]) -> tuple[RoutingBatchIngest | tuple[RouteRecording, ...], str]:
    """Parse a JSON payload into either an ingest or an assembled recording tuple."""
    if isinstance(payload, (str, bytes)):
        data = json.loads(payload)
    else:
        data = payload
    if not isinstance(data, dict):
        raise ValueError("routing payload must be a JSON object")
    reduction = str(data.get("reduction", "mean"))
    recording_dicts = data.get("recordings")
    if recording_dicts is None and "key" in data:
        recording_dicts = [data]
    if not isinstance(recording_dicts, (list, tuple)) or not recording_dicts:
        raise ValueError("payload needs a nonempty 'recordings' list")

    inline_recordings: list[RouteRecording] = []
    request_recordings: list[RecordingRequest] = []
    for raw in recording_dicts:
        req = recording_request_from_dict(raw)
        inline = raw.get("bundles", raw.get("score_bundles"))
        if inline is not None:
            bundles = tuple(_bundle_from_dict(item, req.key) for item in inline)
            inline_recordings.append(RouteRecording(
                key=req.key, vocabulary=req.vocabulary, bundles=bundles,
                max_switches=req.max_switches, target=req.target, windows=req.windows,
                availability=req.availability, axis=req.axis,
            ))
        else:
            request_recordings.append(req)

    reports = [station_report_from_dict(item) for item in data.get("reports", ())]

    if inline_recordings and not request_recordings:
        # Assembled recordings already carry their score bundles; station
        # reports in the payload are redundant attribution metadata here.
        return tuple(inline_recordings), reduction
    if inline_recordings and request_recordings:
        raise ValueError("mixing inline bundles and declaration-only recordings is not supported")
    request = RoutingRequest(tuple(request_recordings))
    ingest = RoutingBatchIngest(request)
    ingest.submit_many(reports)
    return ingest, reduction


def run_payload(payload: str | bytes | dict[str, Any]) -> RoutingBatchResult:
    parsed, reduction = parse_payload(payload)
    if isinstance(parsed, RoutingBatchIngest):
        return parsed.evaluate(reduction=reduction)
    return evaluate_routing_batch(parsed, reduction=reduction)
