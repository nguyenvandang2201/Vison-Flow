"""Tests for the FPS monitor, stage timer and logging setup."""

from __future__ import annotations

import io
import logging
import time

import pytest

from visionflow.utils.fps import FPSMonitor, StageTimer
from visionflow.utils.logging import get_logger, setup_logging


# ------------------------------------------------------------------ FPSMonitor
def test_fps_is_zero_before_two_ticks():
    monitor = FPSMonitor()
    assert monitor.fps == 0.0
    monitor.tick()
    assert monitor.fps == 0.0


def test_fps_reflects_the_tick_rate():
    monitor = FPSMonitor(window=10)
    for _ in range(5):
        monitor.tick()
        time.sleep(0.01)
    assert 50 < monitor.fps < 200


def test_frames_counts_every_tick():
    monitor = FPSMonitor(window=3)
    for _ in range(10):
        monitor.tick()
    assert monitor.frames == 10


def test_window_bounds_the_rolling_sample():
    monitor = FPSMonitor(window=4)
    for _ in range(20):
        monitor.tick()
    assert len(monitor._ticks) == 4


def test_average_fps_covers_the_whole_run():
    monitor = FPSMonitor()
    for _ in range(3):
        monitor.tick()
        time.sleep(0.005)
    assert monitor.average_fps > 0


def test_reset_clears_the_monitor():
    monitor = FPSMonitor()
    monitor.tick()
    monitor.tick()
    monitor.reset()
    assert monitor.frames == 0
    assert monitor.fps == 0.0
    assert monitor.elapsed == 0.0


# ------------------------------------------------------------------ StageTimer
def test_timer_records_a_stage():
    timer = StageTimer()
    with timer("detect"):
        time.sleep(0.01)
    assert timer.counts["detect"] == 1
    assert timer.average_ms("detect") >= 8


def test_timer_averages_repeated_calls():
    timer = StageTimer()
    for _ in range(3):
        with timer("track"):
            time.sleep(0.005)
    assert timer.counts["track"] == 3
    assert 3 <= timer.average_ms("track") < 100


def test_average_of_an_unrecorded_stage_is_zero():
    assert StageTimer().average_ms("nothing") == 0.0


def test_summary_is_sorted_slowest_first():
    timer = StageTimer()
    with timer("fast"):
        pass
    with timer("slow"):
        time.sleep(0.02)
    assert list(timer.summary()) == ["slow", "fast"]


def test_timer_reset():
    timer = StageTimer()
    with timer("detect"):
        pass
    timer.reset()
    assert timer.summary() == {}


def test_timer_records_even_when_the_block_raises():
    timer = StageTimer()
    with pytest.raises(ValueError), timer("detect"):
        raise ValueError("boom")
    assert timer.counts["detect"] == 1


# --------------------------------------------------------------------- logging
def test_setup_logging_returns_a_configured_logger():
    stream = io.StringIO()
    logger = setup_logging("INFO", stream=stream)
    logger.info("hello")
    assert "hello" in stream.getvalue()


def test_setup_logging_is_idempotent():
    stream = io.StringIO()
    setup_logging("INFO", stream=stream)
    logger = setup_logging("INFO", stream=stream)
    logger.info("once")
    assert stream.getvalue().count("once") == 1


def test_level_filters_messages():
    stream = io.StringIO()
    logger = setup_logging("WARNING", stream=stream)
    logger.debug("quiet")
    logger.warning("loud")
    assert "quiet" not in stream.getvalue()
    assert "loud" in stream.getvalue()


def test_non_info_levels_are_prefixed():
    stream = io.StringIO()
    logger = setup_logging("DEBUG", stream=stream)
    logger.warning("careful")
    logger.info("plain")
    output = stream.getvalue()
    assert "warning: careful" in output
    assert output.splitlines()[-1] == "plain"


def test_get_logger_is_namespaced():
    assert get_logger("pipeline").name == "visionflow.pipeline"
    assert get_logger().name == "visionflow"


def test_child_loggers_inherit_the_handler():
    stream = io.StringIO()
    setup_logging("INFO", stream=stream)
    get_logger("pipeline").info("from a child")
    assert "from a child" in stream.getvalue()


@pytest.fixture(autouse=True)
def _restore_logging():
    yield
    logging.getLogger("visionflow").handlers.clear()
