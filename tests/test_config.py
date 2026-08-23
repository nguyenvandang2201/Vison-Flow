"""Tests for configuration loading and validation."""

from __future__ import annotations

import pytest

from visionflow.config import Config, ConfigError

MINIMAL = {
    "source": {"path": "demo"},
    "detector": {"backend": "synthetic"},
}


def write(tmp_path, text: str):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ defaults
def test_empty_config_uses_defaults():
    config = Config.from_dict({})
    assert config.source.path == "demo"
    assert config.detector.backend == "yolo"
    assert config.tracker.enabled is True
    assert config.analytics.lines == []


def test_none_config_is_accepted():
    assert Config.from_dict(None).detector.backend == "yolo"


def test_partial_sections_keep_other_defaults():
    config = Config.from_dict({"detector": {"confidence": 0.6}})
    assert config.detector.confidence == 0.6
    assert config.detector.image_size == 640


# ------------------------------------------------------------------- parsing
def test_lines_and_zones_are_parsed():
    config = Config.from_dict(
        {
            **MINIMAL,
            "analytics": {
                "lines": [{"name": "gate", "start": [0, 100], "end": [200, 100]}],
                "zones": [
                    {"name": "lobby", "polygon": [[0, 0], [10, 0], [10, 10]]}
                ],
            },
        }
    )
    assert config.analytics.lines[0].name == "gate"
    assert config.analytics.zones[0].anchor == "bottom_center"


def test_nested_analytics_sections_are_parsed():
    config = Config.from_dict(
        {
            **MINIMAL,
            "analytics": {
                "heatmap": {"enabled": True, "radius": 50},
                "speed": {"enabled": True, "metres_per_pixel": 0.05},
                "trajectory": {"max_length": 12},
            },
        }
    )
    assert config.analytics.heatmap.radius == 50
    assert config.analytics.speed.metres_per_pixel == 0.05
    assert config.analytics.trajectory.max_length == 12


def test_yaml_roundtrip(tmp_path):
    config = Config.from_dict(
        {
            **MINIMAL,
            "analytics": {
                "lines": [{"name": "gate", "start": [0, 100], "end": [200, 100]}]
            },
        }
    )
    path = tmp_path / "out.yaml"
    config.save(path)
    reloaded = Config.load(path)
    assert reloaded.analytics.lines[0].name == "gate"
    assert reloaded.to_dict() == config.to_dict()


def test_load_reports_a_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        Config.load("does/not/exist.yaml")


def test_load_reports_bad_yaml(tmp_path):
    path = write(tmp_path, "detector: {unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        Config.load(path)


def test_load_prefixes_errors_with_the_filename(tmp_path):
    path = write(tmp_path, "detector:\n  confidance: 0.5\n")
    with pytest.raises(ConfigError, match="config.yaml"):
        Config.load(path)


# ------------------------------------------------------------- unknown fields
def test_a_misspelled_key_is_rejected_with_a_suggestion():
    with pytest.raises(ConfigError, match="did you mean 'confidence'"):
        Config.from_dict({"detector": {"confidance": 0.5}})


def test_a_misspelled_section_is_rejected():
    with pytest.raises(ConfigError, match="unknown top-level section"):
        Config.from_dict({"detektor": {}})


def test_an_unknown_key_without_a_close_match_still_lists_the_valid_ones():
    with pytest.raises(ConfigError, match="Valid options here"):
        Config.from_dict({"source": {"wibble": 1}})


def test_unknown_keys_inside_a_line_are_rejected():
    with pytest.raises(ConfigError, match="analytics.lines"):
        Config.from_dict(
            {"analytics": {"lines": [{"start": [0, 0], "end": [1, 1], "colour": "red"}]}}
        )


# ---------------------------------------------------------------- validation
def test_unknown_backend_is_rejected():
    with pytest.raises(ConfigError, match="detector.backend"):
        Config.from_dict({"detector": {"backend": "yolov99"}})


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_confidence_outside_zero_to_one_is_rejected(value):
    with pytest.raises(ConfigError, match="confidence"):
        Config.from_dict({"detector": {"confidence": value}})


def test_zero_stride_is_rejected():
    with pytest.raises(ConfigError, match="stride"):
        Config.from_dict({"source": {"stride": 0}})


def test_inverted_tracker_thresholds_are_rejected():
    with pytest.raises(ConfigError, match="low_detection_threshold"):
        Config.from_dict(
            {
                "tracker": {
                    "track_activation_threshold": 0.1,
                    "low_detection_threshold": 0.5,
                }
            }
        )


def test_a_line_with_identical_endpoints_is_rejected():
    with pytest.raises(ConfigError, match="must differ"):
        Config.from_dict(
            {"analytics": {"lines": [{"start": [10, 10], "end": [10, 10]}]}}
        )


def test_a_malformed_line_point_is_rejected():
    with pytest.raises(ConfigError, match="\\[x, y\\]"):
        Config.from_dict({"analytics": {"lines": [{"start": [10], "end": [20, 20]}]}})


def test_a_zone_with_too_few_points_is_rejected():
    with pytest.raises(ConfigError, match="at least 3 points"):
        Config.from_dict({"analytics": {"zones": [{"polygon": [[0, 0], [1, 1]]}]}})


def test_speed_without_a_scale_is_rejected():
    with pytest.raises(ConfigError, match="metres_per_pixel"):
        Config.from_dict({"analytics": {"speed": {"enabled": True}}})


def test_speed_with_the_wrong_number_of_source_points_is_rejected():
    with pytest.raises(ConfigError, match="exactly 4 points"):
        Config.from_dict(
            {
                "analytics": {
                    "speed": {
                        "enabled": True,
                        "source_points": [[0, 0], [1, 0], [1, 1]],
                        "target_size": [10, 10],
                    }
                }
            }
        )


def test_speed_with_a_homography_is_accepted():
    config = Config.from_dict(
        {
            "analytics": {
                "speed": {
                    "enabled": True,
                    "source_points": [[0, 0], [1, 0], [1, 1], [0, 1]],
                    "target_size": [10, 20],
                }
            }
        }
    )
    assert config.analytics.speed.enabled


def test_invalid_color_by_is_rejected():
    with pytest.raises(ConfigError, match="color_by"):
        Config.from_dict({"visualization": {"color_by": "rainbow"}})


# ----------------------------------------------------------------- overrides
def test_overrides_apply_to_nested_fields():
    config = Config.from_dict(MINIMAL).merge_overrides(
        {"detector.confidence": 0.75, "source.path": "clip.mp4"}
    )
    assert config.detector.confidence == 0.75
    assert config.source.path == "clip.mp4"


def test_overrides_ignore_none_values():
    config = Config.from_dict(MINIMAL).merge_overrides({"detector.confidence": None})
    assert config.detector.confidence == 0.3


def test_overrides_are_validated():
    with pytest.raises(ConfigError, match="confidence"):
        Config.from_dict(MINIMAL).merge_overrides({"detector.confidence": 9.0})


def test_override_of_an_unknown_section_is_rejected():
    with pytest.raises(ConfigError, match="no section"):
        Config.from_dict(MINIMAL).merge_overrides({"nope.thing": 1})


def test_overrides_do_not_mutate_the_original():
    config = Config.from_dict(MINIMAL)
    config.merge_overrides({"detector.confidence": 0.9})
    assert config.detector.confidence == 0.3
