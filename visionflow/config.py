"""Declarative pipeline configuration.

A run is fully described by a YAML file: where the frames come from, which
detector and tracker to use, which lines and zones to watch, and what to write
out. That keeps deployment changes -- a new camera, a moved zone, a different
threshold -- out of the code.

Unknown keys are rejected rather than ignored. A silently misspelled
``confidance:`` that leaves the threshold at its default is the kind of bug that
only shows up in the numbers a week later.
"""

from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

__all__ = [
    "Config",
    "SourceConfig",
    "DetectorConfig",
    "TrackerConfig",
    "AnalyticsConfig",
    "LineConfig",
    "ZoneConfig",
    "SpeedConfig",
    "HeatMapConfig",
    "TrajectoryConfig",
    "OutputConfig",
    "VisualizationConfig",
    "ConfigError",
]


class ConfigError(ValueError):
    """Raised for malformed configuration, with a hint where one is available."""


def _build(cls, data: Optional[Dict[str, Any]], path: str = ""):
    """Instantiate a dataclass from a mapping, rejecting unknown keys."""
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'}: expected a mapping, got {type(data).__name__}")

    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        key = sorted(unknown)[0]
        close = difflib.get_close_matches(key, known, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        location = f"{path}." if path else ""
        raise ConfigError(
            f"unknown option {location}{key}{hint}. "
            f"Valid options here: {', '.join(sorted(known))}"
        )
    return cls(**data)


@dataclass
class SourceConfig:
    """Where frames come from.

    ``path`` accepts a file, a directory of images, a camera index such as
    ``"0"``, an ``rtsp://`` URL, or ``"demo"`` for the built-in synthetic scene.
    """

    path: str = "demo"
    stride: int = 1
    start_frame: int = 0
    max_frames: Optional[int] = None
    fps: Optional[float] = None  # overrides the source's reported frame rate


@dataclass
class DetectorConfig:
    """Which model finds the objects.

    ``classes`` accepts names (``person``) or indices (``0``); names are
    resolved against the model's own label space when the pipeline is built.
    """

    backend: str = "yolo"  # yolo | onnx | synthetic
    weights: str = "yolov8n.pt"
    device: Optional[str] = None
    image_size: int = 640
    confidence: float = 0.3
    iou: float = 0.7
    classes: Optional[List[Union[str, int]]] = None
    half: bool = False
    max_detections: int = 300
    min_box_area: Optional[float] = None
    max_box_area: Optional[float] = None


@dataclass
class TrackerConfig:
    """ByteTrack settings. See :class:`~visionflow.tracking.ByteTrack`."""

    enabled: bool = True
    track_activation_threshold: float = 0.25
    low_detection_threshold: float = 0.1
    minimum_matching_threshold: float = 0.8
    lost_track_buffer: int = 30
    minimum_consecutive_frames: int = 1
    per_class: bool = False


@dataclass
class LineConfig:
    """A counting line."""

    start: Sequence[float]
    end: Sequence[float]
    name: str = "line"
    classes: Optional[List[Union[str, int]]] = None
    flip: bool = False
    require_within_segment: bool = True


@dataclass
class ZoneConfig:
    """A monitored polygon."""

    polygon: Sequence[Sequence[float]]
    name: str = "zone"
    anchor: str = "bottom_center"
    classes: Optional[List[Union[str, int]]] = None
    max_occupancy: Optional[int] = None
    dwell_alert_seconds: Optional[float] = None
    exit_grace_frames: int = 5


@dataclass
class SpeedConfig:
    """Ground-plane speed estimation.

    ``source_points`` are four image points on the ground, in order, and
    ``target_size`` is the real-world ``[width, height]`` of that quadrilateral
    in metres. For a top-down camera you can skip both and give
    ``metres_per_pixel`` instead.
    """

    enabled: bool = False
    source_points: Optional[Sequence[Sequence[float]]] = None
    target_size: Optional[Sequence[float]] = None
    metres_per_pixel: Optional[float] = None
    window: int = 10
    speed_limit_kmh: Optional[float] = None
    min_samples: int = 3


@dataclass
class HeatMapConfig:
    enabled: bool = False
    radius: int = 32
    decay: float = 1.0
    anchor: str = "bottom_center"
    opacity: float = 0.45
    classes: Optional[List[Union[str, int]]] = None


@dataclass
class TrajectoryConfig:
    enabled: bool = True
    max_length: int = 48
    anchor: str = "bottom_center"


@dataclass
class AnalyticsConfig:
    lines: List[LineConfig] = field(default_factory=list)
    zones: List[ZoneConfig] = field(default_factory=list)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    heatmap: HeatMapConfig = field(default_factory=HeatMapConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    count_objects: bool = True


@dataclass
class OutputConfig:
    """Where results go. Any field left ``None`` disables that output."""

    video: Optional[str] = None
    jsonl: Optional[str] = None
    csv: Optional[str] = None
    display: bool = False
    codec: str = "mp4v"
    include_detections: bool = True
    display_scale: float = 1.0


@dataclass
class VisualizationConfig:
    """What gets drawn on the annotated frames."""

    enabled: bool = True
    boxes: bool = True
    labels: bool = True
    traces: bool = True
    zones: bool = True
    lines: bool = True
    heatmap: bool = False
    stats_panel: bool = True
    show_confidence: bool = True
    show_class: bool = True
    show_track_id: bool = True
    show_speed: bool = True
    color_by: str = "track"  # track | class
    box_thickness: int = 2
    corner_length: int = 0
    fill_opacity: float = 0.0
    trace_length: int = 40
    font_scale: float = 0.45


@dataclass
class Config:
    """A complete pipeline description."""

    source: SourceConfig = field(default_factory=SourceConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    log_level: str = "INFO"

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Config":
        data = dict(data or {})

        top_level = {f.name for f in fields(cls)}
        unknown = set(data) - top_level
        if unknown:
            key = sorted(unknown)[0]
            close = difflib.get_close_matches(key, top_level, n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise ConfigError(
                f"unknown top-level section {key!r}{hint}. "
                f"Valid sections: {', '.join(sorted(top_level))}"
            )

        analytics_raw = dict(data.get("analytics") or {})
        lines = [
            _build(LineConfig, item, f"analytics.lines[{i}]")
            for i, item in enumerate(analytics_raw.pop("lines", []) or [])
        ]
        zones = [
            _build(ZoneConfig, item, f"analytics.zones[{i}]")
            for i, item in enumerate(analytics_raw.pop("zones", []) or [])
        ]
        speed = _build(SpeedConfig, analytics_raw.pop("speed", None), "analytics.speed")
        heatmap = _build(
            HeatMapConfig, analytics_raw.pop("heatmap", None), "analytics.heatmap"
        )
        trajectory = _build(
            TrajectoryConfig, analytics_raw.pop("trajectory", None), "analytics.trajectory"
        )

        analytics = _build(AnalyticsConfig, analytics_raw or None, "analytics")
        analytics.lines = lines
        analytics.zones = zones
        analytics.speed = speed
        analytics.heatmap = heatmap
        analytics.trajectory = trajectory

        config = cls(
            source=_build(SourceConfig, data.get("source"), "source"),
            detector=_build(DetectorConfig, data.get("detector"), "detector"),
            tracker=_build(TrackerConfig, data.get("tracker"), "tracker"),
            analytics=analytics,
            output=_build(OutputConfig, data.get("output"), "output"),
            visualization=_build(
                VisualizationConfig, data.get("visualization"), "visualization"
            ),
            log_level=data.get("log_level", "INFO"),
        )
        config.validate()
        return config

    @classmethod
    def load(cls, path) -> "Config":
        """Read a YAML (or JSON) config file."""
        import yaml

        path = Path(path)
        if not path.exists():
            raise ConfigError(f"config file not found: {path}")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path}: invalid YAML -- {exc}") from exc
        try:
            return cls.from_dict(data)
        except ConfigError as exc:
            raise ConfigError(f"{path}: {exc}") from None

    # ------------------------------------------------------------- validation
    def validate(self) -> None:
        """Check the invariants that would otherwise fail deep inside a run."""
        detector = self.detector
        if detector.backend not in {"yolo", "onnx", "synthetic"}:
            raise ConfigError(
                f"detector.backend must be one of yolo, onnx, synthetic -- "
                f"got {detector.backend!r}"
            )
        if not 0.0 <= detector.confidence <= 1.0:
            raise ConfigError(f"detector.confidence must be in [0, 1], got {detector.confidence}")
        if detector.image_size <= 0:
            raise ConfigError("detector.image_size must be positive")

        if self.source.stride < 1:
            raise ConfigError("source.stride must be at least 1")

        tracker = self.tracker
        if not 0.0 <= tracker.low_detection_threshold <= tracker.track_activation_threshold <= 1.0:
            raise ConfigError(
                "expected 0 <= tracker.low_detection_threshold <= "
                "tracker.track_activation_threshold <= 1"
            )

        for line in self.analytics.lines:
            for name, point in (("start", line.start), ("end", line.end)):
                if len(point) != 2:
                    raise ConfigError(
                        f"analytics line {line.name!r}: {name} must be [x, y], got {point!r}"
                    )
            if list(line.start) == list(line.end):
                raise ConfigError(
                    f"analytics line {line.name!r}: start and end must differ"
                )

        for zone in self.analytics.zones:
            if len(zone.polygon) < 3:
                raise ConfigError(
                    f"analytics zone {zone.name!r}: a polygon needs at least 3 points, "
                    f"got {len(zone.polygon)}"
                )
            if any(len(point) != 2 for point in zone.polygon):
                raise ConfigError(
                    f"analytics zone {zone.name!r}: every polygon point must be [x, y]"
                )

        speed = self.analytics.speed
        if speed.enabled:
            has_homography = speed.source_points is not None and speed.target_size is not None
            if not has_homography and speed.metres_per_pixel is None:
                raise ConfigError(
                    "analytics.speed: give either source_points + target_size, "
                    "or metres_per_pixel"
                )
            if speed.source_points is not None and len(speed.source_points) != 4:
                raise ConfigError(
                    f"analytics.speed.source_points needs exactly 4 points, "
                    f"got {len(speed.source_points)}"
                )

        if self.visualization.color_by not in {"track", "class"}:
            raise ConfigError(
                f"visualization.color_by must be 'track' or 'class', "
                f"got {self.visualization.color_by!r}"
            )

    # ----------------------------------------------------------------- output
    def to_dict(self) -> Dict[str, Any]:
        """Plain nested dicts, suitable for dumping back to YAML."""
        return asdict(self)

    def save(self, path) -> None:
        """Write this config to a YAML file."""
        import yaml

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def merge_overrides(self, overrides: Dict[str, Any]) -> "Config":
        """Apply ``{"detector.confidence": 0.5}`` style overrides from the CLI."""
        data = self.to_dict()
        for dotted, value in overrides.items():
            if value is None:
                continue
            target = data
            parts = dotted.split(".")
            for part in parts[:-1]:
                if part not in target or not isinstance(target[part], dict):
                    raise ConfigError(f"cannot override {dotted!r}: no section {part!r}")
                target = target[part]
            target[parts[-1]] = value
        return Config.from_dict(data)
