"""Tests for frame sources and result sinks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from visionflow.core.types import Detections, Event, FrameResult
from visionflow.io.sink import EventCSVSink, JSONLSink, MultiSink, Sink, VideoSink
from visionflow.io.source import (
    ImageFolderSource,
    SyntheticSource,
    VideoSource,
    create_source,
)
from visionflow.utils.scene import SyntheticScene

cv2 = pytest.importorskip("cv2")


@pytest.fixture
def result() -> FrameResult:
    detections = Detections(
        xyxy=np.array([[10, 10, 50, 90]], dtype=np.float32),
        confidence=np.array([0.87], dtype=np.float32),
        class_id=np.array([2], dtype=np.int32),
        tracker_id=np.array([7], dtype=np.int32),
    )
    event = Event(
        kind="line_crossing",
        frame_index=3,
        timestamp=0.1,
        tracker_id=7,
        class_id=2,
        label="gate",
        payload={"direction": "in", "in_count": 1, "out_count": 0},
    )
    return FrameResult(
        frame_index=3,
        timestamp=0.1,
        detections=detections,
        events=[event],
        stats={"fps": 30.0},
    )


def make_video(path: Path, frames: int = 10, size=(160, 120)) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, size
    )
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), i * 10 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


# --------------------------------------------------------------------- source
def test_synthetic_source_yields_the_requested_frames():
    source = SyntheticSource(scene=SyntheticScene(num_frames=20), max_frames=5)
    frames = list(source)
    assert len(frames) == 5
    index, timestamp, frame = frames[2]
    assert index == 2
    assert timestamp == pytest.approx(2 / 30.0)
    assert frame.shape == (source.height, source.width, 3)


def test_synthetic_source_reports_geometry():
    source = SyntheticSource(scene=SyntheticScene(width=640, height=480, num_frames=9))
    assert source.resolution == (640, 480)
    assert "640x480" in source.describe()


def test_video_source_reads_a_file(tmp_path):
    path = make_video(tmp_path / "clip.mp4", frames=10)
    with VideoSource(path) as source:
        assert source.width == 160 and source.height == 120
        assert source.fps == pytest.approx(25.0)
        frames = list(source)
    assert len(frames) == 10


def test_video_source_stride_skips_frames(tmp_path):
    path = make_video(tmp_path / "clip.mp4", frames=10)
    with VideoSource(path, stride=3) as source:
        indices = [index for index, _, _ in source]
        assert indices == [0, 3, 6, 9]
        assert source.effective_fps == pytest.approx(25.0 / 3)


def test_video_source_max_frames(tmp_path):
    path = make_video(tmp_path / "clip.mp4", frames=10)
    with VideoSource(path, max_frames=4) as source:
        assert len(list(source)) == 4


def test_video_source_timestamps_follow_the_media_clock(tmp_path):
    path = make_video(tmp_path / "clip.mp4", frames=5)
    with VideoSource(path) as source:
        timestamps = [t for _, t, _ in source]
    assert timestamps == pytest.approx([i / 25.0 for i in range(5)])


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoSource(tmp_path / "nope.mp4")


def test_image_folder_source(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    for i in range(4):
        cv2.imwrite(str(folder / f"{i:03d}.png"), np.full((60, 80, 3), i * 30, np.uint8))

    source = ImageFolderSource(folder, fps=10.0)
    assert source.frame_count == 4
    assert source.resolution == (80, 60)
    frames = list(source)
    assert len(frames) == 4
    assert frames[1][1] == pytest.approx(0.1)


def test_empty_image_folder_raises(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    with pytest.raises(FileNotFoundError, match="no images"):
        ImageFolderSource(folder)


def test_create_source_dispatches_on_the_spec(tmp_path):
    assert isinstance(create_source("demo", max_frames=3), SyntheticSource)

    folder = tmp_path / "images"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.png"), np.zeros((10, 10, 3), np.uint8))
    assert isinstance(create_source(str(folder)), ImageFolderSource)

    path = make_video(tmp_path / "clip.mp4", frames=3)
    source = create_source(str(path))
    assert isinstance(source, VideoSource)
    source.close()


def test_create_source_rejects_a_missing_path():
    with pytest.raises(FileNotFoundError):
        create_source("no/such/file.mp4")


def test_create_source_passes_through_an_existing_source():
    source = SyntheticSource(max_frames=2)
    assert create_source(source) is source


def test_numeric_spec_is_treated_as_a_camera_index():
    assert VideoSource._normalise("0") == 0
    assert VideoSource._normalise("clip.mp4") == "clip.mp4"


# ----------------------------------------------------------------------- sink
def test_jsonl_sink_writes_one_record_per_frame(tmp_path, result):
    path = tmp_path / "out.jsonl"
    with JSONLSink(path, label_fn={2: "car"}.get) as sink:
        sink.write(result)
        sink.write(result)

    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record["frame"] == 3
    assert record["detections"][0]["label"] == "car"
    assert record["detections"][0]["id"] == 7
    assert record["events"][0]["direction"] == "in"


def test_jsonl_sink_can_omit_detections(tmp_path, result):
    path = tmp_path / "out.jsonl"
    with JSONLSink(path, include_detections=False) as sink:
        sink.write(result)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert "detections" not in record
    assert record["events"]


def test_jsonl_sink_honours_min_confidence(tmp_path, result):
    path = tmp_path / "out.jsonl"
    with JSONLSink(path, min_confidence=0.95) as sink:
        sink.write(result)
    assert json.loads(path.read_text(encoding="utf-8"))["detections"] == []


def test_csv_sink_writes_a_row_per_event(tmp_path, result):
    path = tmp_path / "events.csv"
    with EventCSVSink(path) as sink:
        sink.write(result)
        sink.write(FrameResult(4, 0.13, Detections.empty()))  # no events, no row

    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("kind,frame_index")
    assert "line_crossing" in lines[1]
    assert ",in," in lines[1]


def test_csv_sink_ignores_unknown_payload_keys(tmp_path):
    path = tmp_path / "events.csv"
    result = FrameResult(
        0,
        0.0,
        Detections.empty(),
        events=[Event("custom", 0, 0.0, payload={"not_a_column": 1})],
    )
    with EventCSVSink(path) as sink:
        sink.write(result)
    assert "custom" in path.read_text(encoding="utf-8")


def test_video_sink_writes_a_playable_file(tmp_path, result):
    path = tmp_path / "out.mp4"
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    with VideoSink(path, fps=25.0) as sink:
        for _ in range(6):
            sink.write(result, frame)
        assert sink.frames_written == 6

    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
    capture.release()


def test_video_sink_ignores_frameless_writes(tmp_path, result):
    path = tmp_path / "out.mp4"
    sink = VideoSink(path)
    sink.write(result, None)
    sink.close()
    assert sink.frames_written == 0


def test_video_sink_creates_parent_directories(tmp_path, result):
    path = tmp_path / "nested" / "deeper" / "out.mp4"
    VideoSink(path).close()
    assert path.parent.is_dir()


def test_multisink_fans_out_and_closes_everything(tmp_path, result):
    jsonl = JSONLSink(tmp_path / "a.jsonl")
    csv_sink = EventCSVSink(tmp_path / "b.csv")
    multi = MultiSink([jsonl, csv_sink, None])

    assert len(multi) == 2
    multi.write(result)
    multi.close()

    assert jsonl.records_written == 1
    assert csv_sink.rows_written == 1


def test_multisink_reports_frame_demand(tmp_path, result):
    assert not MultiSink([JSONLSink(tmp_path / "a.jsonl")]).consumes_frames
    assert MultiSink([VideoSink(tmp_path / "a.mp4")]).consumes_frames


def test_multisink_should_stop_is_false_by_default(tmp_path):
    assert not MultiSink([JSONLSink(tmp_path / "a.jsonl")]).should_stop


def test_multisink_closes_the_rest_when_one_fails(tmp_path, result):
    class Exploding(Sink):
        def write(self, result, frame=None):
            pass

        def close(self):
            raise RuntimeError("boom")

    jsonl = JSONLSink(tmp_path / "a.jsonl")
    multi = MultiSink([Exploding(), jsonl])
    with pytest.raises(RuntimeError, match="boom"):
        multi.close()
    assert jsonl._file.closed
