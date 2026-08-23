"""The pipeline: detect, track, analyse, render, write.

One :class:`Pipeline` owns a detector, a tracker, a list of analyzers and a
renderer, wired together from a :class:`~visionflow.config.Config`. The
per-frame path is deliberately small and synchronous -- it is easy to reason
about, and profiling it (see :attr:`Pipeline.timer`) tells you exactly which
stage costs what.

Typical use::

    pipeline = Pipeline.from_config(Config.load("configs/traffic.yaml"))
    summary = pipeline.run()
    print(summary.line_counts)

Or a frame at a time, when you are embedding it in something else::

    for index, timestamp, frame in source:
        result = pipeline.process(frame, index, timestamp)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..analytics.base import Analyzer
from ..analytics.counter import ObjectCounter
from ..analytics.heatmap import HeatMap
from ..analytics.line_counter import LineZone
from ..analytics.speed import SpeedEstimator, ViewTransformer
from ..analytics.trajectory import TrackHistory
from ..analytics.zone import PolygonZone
from ..config import Config
from ..detection.base import BaseDetector
from ..io.sink import EventCSVSink, MultiSink, Sink, VideoSink
from ..io.source import FrameSource, create_source
from ..tracking.base import BaseTracker
from ..tracking.byte_tracker import ByteTrack
from ..utils.fps import FPSMonitor, StageTimer
from ..utils.logging import get_logger
from ..viz.renderer import Renderer
from .types import Event, FrameResult

__all__ = ["Pipeline", "RunSummary"]

log = get_logger("pipeline")


@dataclass
class RunSummary:
    """What a completed run produced."""

    frames: int = 0
    elapsed_seconds: float = 0.0
    average_fps: float = 0.0
    detections: int = 0
    unique_objects: int = 0
    events: int = 0
    line_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    zone_counts: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    class_counts: Dict[str, int] = field(default_factory=dict)
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    outputs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frames": self.frames,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "average_fps": round(self.average_fps, 1),
            "detections": self.detections,
            "unique_objects": self.unique_objects,
            "events": self.events,
            "line_counts": self.line_counts,
            "zone_counts": self.zone_counts,
            "class_counts": self.class_counts,
            "stage_timings_ms": self.stage_timings_ms,
            "outputs": self.outputs,
        }


def build_detector(config: Config) -> BaseDetector:
    """Instantiate the detector named by ``config.detector.backend``."""
    cfg = config.detector
    common = {
        "confidence_threshold": cfg.confidence,
        "min_box_area": cfg.min_box_area,
        "max_box_area": cfg.max_box_area,
    }

    if cfg.backend == "yolo":
        from ..detection.yolo import YOLODetector

        return YOLODetector(
            weights=cfg.weights,
            device=cfg.device,
            image_size=cfg.image_size,
            iou_threshold=cfg.iou,
            half=cfg.half,
            max_detections=cfg.max_detections,
            **common,
        )

    if cfg.backend == "onnx":
        from ..detection.onnx_detector import ONNXDetector

        return ONNXDetector(
            weights=cfg.weights,
            image_size=cfg.image_size,
            iou_threshold=cfg.iou,
            **common,
        )

    if cfg.backend == "synthetic":
        from ..detection.synthetic import SyntheticDetector

        return SyntheticDetector(**common)

    raise ValueError(f"unknown detector backend {cfg.backend!r}")


class Pipeline:
    """Detection, tracking and analytics over a frame stream.

    Args:
        config: the run description.
        detector: override the detector built from the config. Handy for tests
            and for embedding a model you already have loaded.
        tracker: override the tracker.
        source: override the frame source.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        detector: Optional[BaseDetector] = None,
        tracker: Optional[BaseTracker] = None,
        source: Optional[FrameSource] = None,
    ) -> None:
        self.config = config or Config()
        self.detector = detector or build_detector(self.config)
        self.source = source
        self._owns_source = source is None

        if self.source is None:
            self.source = self._build_source()

        # A strided source shows the tracker fewer frames per second, so its
        # motion model and lost-track buffer have to be told the real rate.
        self.fps = float(
            self.config.source.fps
            or getattr(self.source, "effective_fps", None)
            or self.source.fps
        )

        self.detector.classes = self.detector.resolve_classes(self.config.detector.classes)
        self.tracker = tracker if tracker is not None else self._build_tracker()

        self.lines: List[LineZone] = []
        self.zones: List[PolygonZone] = []
        self.heatmap: Optional[HeatMap] = None
        self.speed: Optional[SpeedEstimator] = None
        self.history: Optional[TrackHistory] = None
        self.counter: Optional[ObjectCounter] = None
        self.analyzers: List[Analyzer] = []
        self._build_analytics()

        self.renderer = Renderer(
            self.config.visualization, label_fn=self.detector.label_of
        )
        self.fps_monitor = FPSMonitor()
        self.timer = StageTimer()

        self.frames_processed = 0
        self.total_detections = 0
        self.all_events: List[Event] = []

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, config: Config, **overrides) -> "Pipeline":
        return cls(config=config, **overrides)

    def _build_source(self) -> FrameSource:
        cfg = self.config.source
        return create_source(
            cfg.path,
            stride=cfg.stride,
            start_frame=cfg.start_frame,
            max_frames=cfg.max_frames,
            fps=cfg.fps or 30.0,
        )

    def _build_tracker(self) -> Optional[BaseTracker]:
        cfg = self.config.tracker
        if not cfg.enabled:
            return None
        return ByteTrack(
            track_activation_threshold=cfg.track_activation_threshold,
            low_detection_threshold=cfg.low_detection_threshold,
            minimum_matching_threshold=cfg.minimum_matching_threshold,
            lost_track_buffer=cfg.lost_track_buffer,
            frame_rate=self.fps,
            minimum_consecutive_frames=cfg.minimum_consecutive_frames,
            per_class=cfg.per_class,
        )

    def _build_analytics(self) -> None:
        cfg = self.config.analytics
        resolve = self.detector.resolve_classes

        for line_cfg in cfg.lines:
            self.lines.append(
                LineZone(
                    start=line_cfg.start,
                    end=line_cfg.end,
                    name=line_cfg.name,
                    classes=resolve(line_cfg.classes),
                    flip=line_cfg.flip,
                    require_within_segment=line_cfg.require_within_segment,
                )
            )

        for zone_cfg in cfg.zones:
            self.zones.append(
                PolygonZone(
                    polygon=zone_cfg.polygon,
                    name=zone_cfg.name,
                    anchor=zone_cfg.anchor,
                    classes=resolve(zone_cfg.classes),
                    max_occupancy=zone_cfg.max_occupancy,
                    dwell_alert_seconds=zone_cfg.dwell_alert_seconds,
                    exit_grace_frames=zone_cfg.exit_grace_frames,
                )
            )

        if cfg.trajectory.enabled:
            self.history = TrackHistory(
                max_length=cfg.trajectory.max_length, anchor=cfg.trajectory.anchor
            )

        if cfg.heatmap.enabled:
            self.heatmap = HeatMap(
                width=self.source.width,
                height=self.source.height,
                radius=cfg.heatmap.radius,
                anchor=cfg.heatmap.anchor,
                decay=cfg.heatmap.decay,
                classes=resolve(cfg.heatmap.classes),
            )

        if cfg.speed.enabled:
            transformer = None
            if cfg.speed.source_points is not None and cfg.speed.target_size is not None:
                width_m, height_m = cfg.speed.target_size
                transformer = ViewTransformer.from_rectangle(
                    cfg.speed.source_points, float(width_m), float(height_m)
                )
            self.speed = SpeedEstimator(
                fps=self.fps,
                transformer=transformer,
                metres_per_pixel=cfg.speed.metres_per_pixel,
                window=cfg.speed.window,
                speed_limit_kmh=cfg.speed.speed_limit_kmh,
                min_samples=cfg.speed.min_samples,
            )

        if cfg.count_objects:
            self.counter = ObjectCounter(label_fn=self.detector.label_of)

        # Order matters only in that history and speed feed the renderer.
        ordered = (
            self.history,
            self.speed,
            *self.lines,
            *self.zones,
            self.heatmap,
            self.counter,
        )
        self.analyzers = [a for a in ordered if a is not None]

    # ------------------------------------------------------------ per frame
    def process(
        self, frame: np.ndarray, frame_index: int, timestamp: float
    ) -> FrameResult:
        """Run one frame through detection, tracking and every analyzer."""
        with self.timer("detect"):
            detections = self.detector(frame)

        with self.timer("track"):
            if self.tracker is not None:
                detections = self.tracker.update(detections)

        events: List[Event] = []
        with self.timer("analyze"):
            for analyzer in self.analyzers:
                events.extend(analyzer.update(detections, frame_index, timestamp))

        self.frames_processed += 1
        self.total_detections += len(detections)
        self.all_events.extend(events)
        self.fps_monitor.tick()

        return FrameResult(
            frame_index=frame_index,
            timestamp=timestamp,
            detections=detections,
            events=events,
            stats=self._frame_stats(),
        )

    def annotate(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Draw the overlay for a processed frame."""
        with self.timer("render"):
            return self.renderer.render(
                frame,
                result,
                lines=self.lines,
                zones=self.zones,
                heatmap=self.heatmap,
                speeds=self.speed.speeds if self.speed else None,
                paths=self.history.paths() if self.history else None,
                stats=self.hud_lines(),
            )

    def _frame_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {"fps": round(self.fps_monitor.fps, 1)}
        if self.counter is not None:
            stats["current"] = self.counter.current_total
            stats["unique"] = self.counter.unique_total
        if self.lines:
            stats["lines"] = {
                line.name: {"in": line.in_count, "out": line.out_count}
                for line in self.lines
            }
        if self.zones:
            stats["zones"] = {
                zone.name: {
                    "occupancy": zone.current_count,
                    "unique": zone.unique_count,
                }
                for zone in self.zones
            }
        return stats

    def hud_lines(self) -> List[Tuple[str, str]]:
        """The ``(label, value)`` rows shown in the corner stats panel."""
        rows: List[Tuple[str, str]] = [("FPS", f"{self.fps_monitor.fps:.1f}")]

        if self.counter is not None:
            rows.append(("Objects", str(self.counter.current_total)))
            rows.append(("Unique", str(self.counter.unique_total)))
            for name, count in list(self.counter.current_summary().items())[:4]:
                rows.append((f"  {name}", str(count)))

        for line in self.lines:
            rows.append((line.name, f"{line.in_count} in / {line.out_count} out"))

        for zone in self.zones:
            value = str(zone.current_count)
            if zone.max_occupancy:
                value += f"/{zone.max_occupancy}"
            rows.append((zone.name, value))

        if self.speed is not None:
            stats = self.speed.stats()
            if stats["tracked"]:
                rows.append(("Avg speed", f"{stats['average_kmh']:.0f} km/h"))
            if stats["violations"]:
                rows.append(("Over limit", str(stats["violations"])))

        return rows

    # ----------------------------------------------------------------- run
    def run(
        self,
        sinks: Optional[Sequence[Sink]] = None,
        on_frame: Optional[Callable[[FrameResult, Optional[np.ndarray]], None]] = None,
        progress: bool = False,
    ) -> RunSummary:
        """Process the whole source, writing to ``sinks``.

        Args:
            sinks: outputs to write to. When omitted they are built from
                ``config.output``.
            on_frame: called with ``(result, annotated_frame)`` per frame, for
                embedding the pipeline in a larger application.
            progress: log a one-line progress update every 30 frames.
        """
        sink = MultiSink(sinks if sinks is not None else self._build_sinks())
        needs_annotation = self._needs_annotation(sink, on_frame)

        log.info("source: %s", self.source.describe())
        log.info("detector: %s", type(self.detector).__name__)

        started = self.fps_monitor.elapsed
        try:
            for frame_index, timestamp, frame in self.source:
                result = self.process(frame, frame_index, timestamp)

                annotated = self.annotate(frame, result) if needs_annotation else None
                sink.write(result, annotated)
                if on_frame is not None:
                    on_frame(result, annotated)

                if progress and self.frames_processed % 30 == 0:
                    self._log_progress()
                if sink.should_stop:
                    log.info("stopped by user")
                    break
        except KeyboardInterrupt:
            log.info("interrupted -- finishing up")
        finally:
            sink.close()
            if self._owns_source:
                self.source.close()

        return self.summary(elapsed=self.fps_monitor.elapsed - started, sink=sink)

    def _needs_annotation(self, sink: MultiSink, on_frame) -> bool:
        """Skip the render pass entirely when nothing will consume the pixels."""
        if not self.config.visualization.enabled:
            return False
        return sink.consumes_frames or on_frame is not None

    def _build_sinks(self) -> List[Sink]:
        from ..io.sink import DisplaySink, JSONLSink

        cfg = self.config.output
        sinks: List[Sink] = []
        if cfg.video:
            sinks.append(VideoSink(cfg.video, fps=self.fps, codec=cfg.codec))
        if cfg.jsonl:
            sinks.append(
                JSONLSink(
                    cfg.jsonl,
                    include_detections=cfg.include_detections,
                    label_fn=self.detector.label_of,
                )
            )
        if cfg.csv:
            sinks.append(EventCSVSink(cfg.csv))
        if cfg.display:
            sinks.append(DisplaySink(scale=cfg.display_scale))
        return sinks

    def _log_progress(self) -> None:
        total = self.source.frame_count
        position = (
            f"{self.frames_processed}/{total}" if total else str(self.frames_processed)
        )
        counts = ""
        if self.counter is not None:
            counts = f"  objects {self.counter.current_total}"
        log.info(
            "frame %s  %.1f FPS%s", position, self.fps_monitor.fps, counts
        )

    # ------------------------------------------------------------- reporting
    def summary(self, elapsed: Optional[float] = None, sink=None) -> RunSummary:
        """Aggregate everything the run produced."""
        summary = RunSummary(
            frames=self.frames_processed,
            elapsed_seconds=elapsed if elapsed is not None else self.fps_monitor.elapsed,
            average_fps=self.fps_monitor.average_fps,
            detections=self.total_detections,
            events=len(self.all_events),
            stage_timings_ms=self.timer.summary(),
        )

        if self.counter is not None:
            summary.unique_objects = self.counter.unique_total
            summary.class_counts = self.counter.unique_summary()

        summary.line_counts = {
            line.name: {
                "in": line.in_count,
                "out": line.out_count,
                "net": line.net_count,
            }
            for line in self.lines
        }
        summary.zone_counts = {zone.name: zone.stats() for zone in self.zones}

        cfg = self.config.output
        summary.outputs = [p for p in (cfg.video, cfg.jsonl, cfg.csv) if p]
        return summary

    def reset(self) -> None:
        """Clear all accumulated state, keeping the loaded models."""
        if self.tracker is not None:
            self.tracker.reset()
        for analyzer in self.analyzers:
            analyzer.reset()
        self.fps_monitor.reset()
        self.timer.reset()
        self.frames_processed = 0
        self.total_detections = 0
        self.all_events.clear()

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"Pipeline(detector={type(self.detector).__name__}, "
            f"tracker={type(self.tracker).__name__ if self.tracker else None}, "
            f"analyzers={len(self.analyzers)})"
        )
