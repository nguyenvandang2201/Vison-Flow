"""Tests for the command line interface."""

from __future__ import annotations

import json

import pytest

from visionflow.cli import _parse_classes, build_parser, main

pytest.importorskip("cv2")


def run(argv, capsys):
    code = main(argv)
    return code, capsys.readouterr()


# --------------------------------------------------------------------- parser
def test_a_command_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_unknown_command_exits():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["fly"])


def test_version_flag_exits_cleanly():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--version"])
    assert exc.value.code == 0


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        ("", None),
        ("person", ["person"]),
        ("person,car", ["person", "car"]),
        (" person , car ", ["person", "car"]),
    ],
)
def test_parse_classes(value, expected):
    assert _parse_classes(value) == expected


# ----------------------------------------------------------------------- info
def test_info_reports_versions(capsys):
    code, captured = run(["info"], capsys)
    assert code == 0
    assert "VisionFlow" in captured.out
    assert "NumPy" in captured.out


def test_info_validates_a_config(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("detector:\n  backend: synthetic\n", encoding="utf-8")
    code, captured = run(["info", "-c", str(config)], capsys)
    assert code == 0
    assert "is valid" in captured.out


def test_info_reports_a_broken_config(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("detector:\n  backend: wat\n", encoding="utf-8")
    code, _ = run(["info", "-c", str(config)], capsys)
    assert code == 2


# ----------------------------------------------------------------------- init
def test_init_writes_a_config(tmp_path, capsys):
    path = tmp_path / "new.yaml"
    code, _ = run(["init", str(path)], capsys)
    assert code == 0
    assert path.exists()

    from visionflow.config import Config

    assert Config.load(path).source.path == "demo"


def test_init_refuses_to_overwrite(tmp_path, capsys):
    path = tmp_path / "new.yaml"
    path.write_text("source: {}", encoding="utf-8")
    code, _ = run(["init", str(path)], capsys)
    assert code == 1


def test_init_force_overwrites(tmp_path, capsys):
    path = tmp_path / "new.yaml"
    path.write_text("source: {}", encoding="utf-8")
    code, _ = run(["init", str(path), "--force", "--source", "clip.mp4"], capsys)
    assert code == 0

    from visionflow.config import Config

    assert Config.load(path).source.path == "clip.mp4"


# ----------------------------------------------------------------------- demo
def test_demo_runs_and_writes_a_video(tmp_path, capsys):
    output = tmp_path / "demo.mp4"
    code, captured = run(
        ["demo", "--frames", "30", "--actors", "3", "--width", "480",
         "--height", "360", "-o", str(output), "-q"],
        capsys,
    )
    assert code == 0
    assert output.exists() and output.stat().st_size > 0
    assert "frames" in captured.out


def test_demo_json_summary_is_parseable(tmp_path, capsys):
    code, captured = run(
        ["demo", "--frames", "20", "--actors", "2", "--width", "320", "--height", "240",
         "-o", str(tmp_path / "d.mp4"), "--json", "-q"],
        capsys,
    )
    assert code == 0
    summary = json.loads(captured.out)
    assert summary["frames"] == 20
    assert "line_counts" in summary


def test_demo_writes_events_and_records(tmp_path, capsys):
    csv_path = tmp_path / "e.csv"
    jsonl = tmp_path / "r.jsonl"
    code, _ = run(
        ["demo", "--frames", "40", "--actors", "4", "--width", "480", "--height", "360",
         "-o", str(tmp_path / "d.mp4"), "--csv", str(csv_path), "--jsonl", str(jsonl), "-q"],
        capsys,
    )
    assert code == 0
    assert csv_path.read_text(encoding="utf-8").startswith("kind,frame_index")
    assert len(jsonl.read_text(encoding="utf-8").strip().splitlines()) == 40


def test_demo_with_a_heatmap(tmp_path, capsys):
    code, _ = run(
        ["demo", "--frames", "20", "--actors", "2", "--width", "320", "--height", "240",
         "-o", str(tmp_path / "d.mp4"), "--heatmap", "-q"],
        capsys,
    )
    assert code == 0


# ------------------------------------------------------------------------ run
def test_run_with_a_config(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text(
        "source:\n"
        "  path: demo\n"
        "  max_frames: 20\n"
        "detector:\n"
        "  backend: synthetic\n"
        "  confidence: 0.1\n"
        f"output:\n"
        f"  jsonl: {(tmp_path / 'out.jsonl').as_posix()}\n",
        encoding="utf-8",
    )
    code, captured = run(["run", "-c", str(config), "-q"], capsys)
    assert code == 0
    assert (tmp_path / "out.jsonl").exists()
    assert "frames" in captured.out


def test_run_flags_override_the_config(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text(
        "source:\n  path: demo\n  max_frames: 100\n"
        "detector:\n  backend: yolo\n",
        encoding="utf-8",
    )
    jsonl = tmp_path / "out.jsonl"
    code, _ = run(
        ["run", "-c", str(config), "--backend", "synthetic", "--max-frames", "15",
         "--jsonl", str(jsonl), "-q"],
        capsys,
    )
    assert code == 0
    assert len(jsonl.read_text(encoding="utf-8").strip().splitlines()) == 15


def test_run_reports_a_bad_config(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("detector:\n  confidance: 0.5\n", encoding="utf-8")
    code, _ = run(["run", "-c", str(config)], capsys)
    assert code == 2


def test_run_warns_when_no_output_is_configured(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text(
        "source:\n  path: demo\n  max_frames: 5\n"
        "detector:\n  backend: synthetic\n",
        encoding="utf-8",
    )
    code, captured = run(["run", "-c", str(config), "-q"], capsys)
    assert code == 0
    assert "no outputs configured" in captured.err


def test_run_reports_a_missing_source(tmp_path, capsys):
    code, _ = run(["run", "--backend", "synthetic", "-s", "no/such/clip.mp4"], capsys)
    assert code == 1


def test_run_class_filter_is_applied(tmp_path, capsys):
    jsonl = tmp_path / "out.jsonl"
    code, _ = run(
        ["run", "--backend", "synthetic", "-s", "demo", "--max-frames", "20",
         "--classes", "person", "--jsonl", str(jsonl), "-q"],
        capsys,
    )
    assert code == 0
    records = [json.loads(line) for line in jsonl.read_text().splitlines()]
    class_ids = {d["class_id"] for r in records for d in r.get("detections", [])}
    assert class_ids <= {0}
