# Analytics

Reference for each analyzer: what it measures, what it needs, and where it goes wrong.

Every analyzer implements the same three methods — `update(detections, frame_index, timestamp)` returning events, `stats()` returning running totals, and `reset()`. The pipeline runs them in order and collects whatever they emit. Adding your own is a matter of subclassing `Analyzer` and appending it to `pipeline.analyzers`; see [`examples/custom_analyzer.py`](../examples/custom_analyzer.py).

Analyzers that need identity — everything except raw occupancy — silently do nothing for untracked detections. If your counts are all zero, check that `tracker.enabled` is true.

---

## LineZone — directional counting

```yaml
analytics:
  lines:
    - name: front door
      start: [420, 130]
      end: [900, 130]
      classes: [person]        # optional
      flip: false
      require_within_segment: true
```

**Direction.** An object counts as `in` when it crosses towards the side 90° clockwise from `start → end`. For a line drawn left to right, that is downwards in the frame; for one drawn top to bottom, towards the right. Swap the endpoints or set `flip: true` to reverse it.

**Why it does not double-count.** The naive approach watches the box centre and counts on every side change, so an object that stops on the line and wobbles gets counted repeatedly. `LineZone` instead tracks which side all four box corners are on, and registers a crossing only when every corner agrees it has flipped. A box straddling the line is "undecided" and keeps whatever side it last committed to.

You can change which anchors must agree via `triggering_anchors`. Using a single anchor is faster and more sensitive, but reintroduces the flicker problem.

**Segment limits.** By default a crossing only counts if it happens between the endpoints. Set `require_within_segment: false` to treat the line as infinite — useful when the line spans a road that continues past the frame edge.

**Events:** `line_crossing` with `direction`, `in_count`, `out_count`.

---

## PolygonZone — region monitoring

```yaml
analytics:
  zones:
    - name: checkout queue
      polygon: [[120, 480], [640, 480], [640, 900], [120, 900]]
      anchor: bottom_center
      max_occupancy: 6
      dwell_alert_seconds: 300
      exit_grace_frames: 5
```

A zone answers three different questions that demos usually conflate:

- **Occupancy** — how many objects are inside right now. Stateless; works without a tracker.
- **Unique visitors** — how many distinct objects have ever been inside. Needs tracker ids.
- **Dwell** — how long each one stayed. Needs tracker ids.

**Anchor choice is the decision that matters.** `bottom_center` puts an object in whichever region its feet are in, which is what you want for ground-plane occupancy — a tall person standing just outside the zone should not count merely because their head overhangs it. Use `center` for overhead cameras where there is no ground plane in view.

**`exit_grace_frames`** is how long an object may be missing before its visit is closed. Without it, a one-frame detector dropout near the zone edge ends the visit and starts a new one, inflating unique counts and halving dwell times. Five frames is a sensible default; raise it for crowded scenes.

**Capacity alerts** fire once on crossing above `max_occupancy` and once on returning below it — not every frame while over. Set `max_occupancy: 0` to alert on any presence at all, which is the pattern for restricted areas.

**Events:** `zone_enter`, `zone_exit`, `zone_dwell`, `zone_capacity`.

---

## SpeedEstimator — real-world speed

```yaml
analytics:
  speed:
    enabled: true
    source_points: [[720, 430], [1180, 430], [1520, 760], [420, 760]]
    target_size: [12.0, 40.0]   # metres
    speed_limit_kmh: 60
    window: 10
```

Pixels per frame is not a speed. An object near the camera covers far more pixels per second than the same object at the far end of the road, so a pixel-based figure is a measure of distance-from-camera as much as of speed.

The estimator maps image points onto a bird's-eye view through a homography, then differentiates position in metres. You supply four points that lie **on the ground plane** and form a shape whose real dimensions you know. On a road, lane markings are the usual reference: lane widths are standardised and dashed markings have a fixed pitch.

For a genuinely top-down camera, skip the homography and give `metres_per_pixel` instead.

**Calibration is where this goes wrong.** Four points that are not actually coplanar with the ground, or a mismeasured patch, make every reading wrong by the same factor — with no symptom other than implausible numbers. [`examples/speed_estimation.py`](../examples/speed_estimation.py) prints a calibration check; run it and confirm the corners land where they should before trusting any output.

**`window`** is how many past positions to smooth over. Longer is steadier but lags harder under acceleration. Ten frames at 30 FPS is a third of a second, which suits road traffic.

Readings above `max_plausible_kmh` (default 300) are discarded rather than reported: near the horizon, one pixel of box jitter maps to many metres, and an unfiltered estimator will happily claim a parked car is doing 900 km/h.

**Events:** `speed_violation`, emitted once per track.

---

## HeatMap — spatial density

```yaml
analytics:
  heatmap:
    enabled: true
    radius: 36
    decay: 1.0
    anchor: bottom_center
```

Each frame, every object deposits a small Gaussian splat at its anchor into a float accumulator. The splat is precomputed once and pasted by slicing, so the cost per object is one small array add rather than a full-frame operation.

**`decay`** decides what the map means:

- `1.0` — a session total. "Where did people go today." This is the store-layout report.
- `0.99`–`0.999` — a rolling window with a memory of a few hundred frames. "Where is it busy right now." This is the live congestion view.

**`radius`** should roughly match apparent object size. Too small and the map is a scatter of dots; too large and everything blurs into one blob.

`hotspots(top_k, cell)` returns the busiest cells as `(x, y, intensity)`, which is more useful than the image when you want numbers rather than a picture.

Emits no events — it is a picture and a set of statistics.

---

## TrackHistory — trajectories

```yaml
analytics:
  trajectory:
    enabled: true
    max_length: 48
    anchor: bottom_center
```

Records where each track has been. The trail renderer reads it, and so can you:

```python
pipeline.history.path(tracker_id)              # (K, 2) points, oldest first
pipeline.history.distance_travelled(tracker_id)  # total path length, pixels
pipeline.history.direction(tracker_id)         # 'N', 'NE', 'E', ...
```

`direction` negates the vertical component before computing the bearing, so `N` means up the frame rather than down it, and returns `None` for an object that has barely moved — a compass reading off two pixels of jitter is noise, not information.

Emits no events.

---

## ObjectCounter — whole-frame tallies

```yaml
analytics:
  count_objects: true
```

Counts objects currently visible and unique objects seen so far, broken down by class. This is what feeds the "8 person / 3 car" block in the overlay and `RunSummary.class_counts`.

`min_frames` requires a track to be seen that many times before it counts towards the unique total, which filters out one-frame false positives that the tracker's own probation let through.

**Events:** `object_first_seen`, only when `emit_events=True` — on a busy scene this is one event per object and can dominate the log.

---

## Reading the output

Events land in `events.csv`, one row each, and in `results.jsonl` alongside the per-frame detections. Running totals are in `RunSummary`:

```python
summary = pipeline.run()

summary.line_counts    # {'front door': {'in': 412, 'out': 389, 'net': 23}}
summary.zone_counts    # {'queue': {'occupancy': 3, 'unique': 88, 'peak_occupancy': 9, ...}}
summary.class_counts   # {'person': 431}
```

For live handling — alerting, a dashboard, writing to a database — use the `on_frame` callback or drive `pipeline.process()` yourself and read `result.events` as they arrive.
