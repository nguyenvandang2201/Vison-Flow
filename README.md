# VisionFlow

Real-time computer vision pipeline for object detection, tracking, counting, zone monitoring and video analytics, built on YOLO and ByteTrack.

Point it at a video file, a webcam or an RTSP stream, describe what you want to measure in a YAML file, and it produces annotated video plus structured counts: how many objects crossed each line, who entered which zone and for how long, how fast they were moving, and where the busy areas are.

![Annotated frame showing tracked objects, a counting line, a monitored zone and the stats panel](docs/assets/preview.png)

---

## What it does

| | |
|---|---|
| **Detection** | YOLO via Ultralytics, or any exported `.onnx` model through ONNX Runtime. Class filters, confidence and size gates apply identically to both. |
| **Tracking** | A from-scratch [ByteTrack](#why-bytetrack) with a constant-velocity Kalman filter, so objects keep the same id through occlusions and weak detections. |
| **Line counting** | Directional in/out counts across any line segment, with multi-anchor hysteresis so an object loitering on the line is never counted twice. |
| **Zone monitoring** | Occupancy, unique visitors, per-visit dwell time, capacity alerts and enter/exit events for arbitrary polygons. |
| **Speed** | Real km/h from a ground-plane homography, not meaningless pixels-per-frame. |
| **Heatmaps** | Gaussian density accumulation with optional decay, for "where do people actually go" reports. |
| **Output** | Annotated MP4, per-frame JSON Lines, and an events CSV you can open in a spreadsheet. |

Everything runs on NumPy and OpenCV. SciPy, Ultralytics and ONNX Runtime are optional — the tracker ships its own Hungarian solver, so a NumPy-only install tracks just fine.

---

## Install

```bash
pip install -e .              # core: numpy, opencv, pyyaml
pip install -e ".[yolo]"      # + Ultralytics YOLO
pip install -e ".[onnx]"      # + ONNX Runtime
pip install -e ".[dev]"       # + pytest, ruff, mypy
```

Check what the environment has:

```bash
visionflow info
```

---

## Quickstart

### See it work, with no weights and no video

```bash
visionflow demo --output outputs/demo.mp4
```

This runs the entire pipeline against a built-in synthetic scene — moving objects with known ground truth, deliberately noisy detections, and periodic dropouts to exercise the tracker's occlusion handling. It needs no model download and no GPU, which also makes it the fastest way to check an install.

### Run it on real video

```bash
# Straight from the command line
visionflow run --source street.mp4 --weights yolov8n.pt --output outputs/annotated.mp4

# From a config file, which is where anything non-trivial belongs
visionflow run --config configs/examples/traffic.yaml

# A live camera, with a preview window
visionflow run --source 0 --classes person --show
```

### Draw the zones instead of typing coordinates

```bash
visionflow zones --source street.mp4 --output configs/street.yaml
```

Opens one frame, lets you click polygons and lines onto it, and writes them into a config the pipeline can run. `z`/`l` switch between zone and line mode, `enter` finishes a shape, `s` saves.

---

## Configuration

A run is fully described by one YAML file. `configs/default.yaml` documents every option; `configs/examples/` has three worked setups — [traffic](configs/examples/traffic.yaml), [retail](configs/examples/retail.yaml) and [security](configs/examples/security.yaml).

```yaml
source:
  path: street.mp4
  stride: 1                    # process every Nth frame

detector:
  backend: yolo
  weights: yolov8m.pt
  device: cuda
  confidence: 0.35
  classes: [car, bus, truck]   # names or indices

tracker:
  lost_track_buffer: 45        # frames a track survives an occlusion
  per_class: true              # a van never inherits a motorbike's id

analytics:
  lines:
    - name: northbound
      start: [80, 620]
      end: [900, 620]
  zones:
    - name: junction
      polygon: [[700, 400], [1250, 400], [1500, 780], [520, 780]]
      anchor: bottom_center
      dwell_alert_seconds: 25
  speed:
    enabled: true
    source_points: [[720, 430], [1180, 430], [1520, 760], [420, 760]]
    target_size: [12.0, 40.0]  # metres
    speed_limit_kmh: 60

output:
  video: outputs/traffic.mp4
  csv: outputs/events.csv
```

Unknown keys are **rejected, not ignored**:

```
$ visionflow run -c broken.yaml
error: broken.yaml: unknown option detector.confidance (did you mean 'confidence'?)
```

A silently misspelled key that leaves a threshold at its default is a bug you discover a week later, in the numbers.

Command-line flags override individual fields for one-off changes:

```bash
visionflow run -c configs/examples/traffic.yaml --source other.mp4 --confidence 0.5 --max-frames 500
```

Validate without processing anything:

```bash
visionflow info -c configs/examples/traffic.yaml
```

---

## Python API

```python
from visionflow import Config, Pipeline

pipeline = Pipeline.from_config(Config.load("configs/examples/retail.yaml"))
summary = pipeline.run()

print(summary.line_counts)     # {'front door': {'in': 412, 'out': 389, 'net': 23}}
print(summary.class_counts)    # {'person': 431}
print(summary.stage_timings_ms)  # {'detect': 18.4, 'render': 3.1, 'track': 0.9, ...}
```

Frame by frame, when you are embedding it in something larger:

```python
for frame_index, timestamp, frame in pipeline.source:
    result = pipeline.process(frame, frame_index, timestamp)

    for event in result.events:
        if event.kind == "zone_capacity":
            alert(event.label, event.payload["occupancy"])

    annotated = pipeline.annotate(frame, result)
```

The components work standalone too:

```python
from visionflow import ByteTrack, Detections, LineZone, PolygonZone

tracker = ByteTrack(lost_track_buffer=45)
tracked = tracker.update(Detections(xyxy=boxes, confidence=scores, class_id=classes))

line = LineZone(start=(0, 400), end=(1280, 400))
crossed_in, crossed_out = line.trigger(tracked)
```

See [`examples/`](examples/) for a [quickstart](examples/quickstart.py), a [custom analyzer](examples/custom_analyzer.py), and [speed calibration](examples/speed_estimation.py).

Deeper reference: [docs/tracking.md](docs/tracking.md) covers the tracker and its tuning knobs; [docs/analytics.md](docs/analytics.md) covers each analyzer and where it goes wrong.

---

## How it works

```
source ──▶ detector ──▶ tracker ──▶ analyzers ──▶ renderer ──▶ sinks
 video      YOLO /       ByteTrack   lines           overlay     mp4
 camera     ONNX /                   zones                       jsonl
 rtsp       synthetic                speed                       csv
 images                              heatmap                     window
```

Every stage speaks one type: `Detections`, a batched NumPy container of boxes, scores, class ids and tracker ids. Keeping the batch flat rather than using a list of per-object objects is what keeps the analytics stage vectorised.

### Why ByteTrack

Most trackers throw away low-confidence detections before association. But a box the detector scores poorly is usually not noise — it is an object that is briefly occluded or motion-blurred, and discarding it is exactly what causes an id switch.

ByteTrack associates twice per frame:

1. **High-confidence detections** are matched against every live track, using `1 - IoU` cost fused with detection confidence.
2. **Whatever tracks are still unmatched** get a second chance against the *low*-confidence detections — which is what recovers an object mid-occlusion.

Only leftovers from the first pass can start a new track, so the weak boxes rescue existing identities without polluting the track set. Between frames, each track is advanced by a Kalman filter over `(cx, cy, aspect, height)`; modelling height rather than area keeps the noise scale proportional to apparent object size, so a distant car and a nearby one are both tracked with sensible uncertainty.

New tracks spend one frame on probation before being reported, which suppresses single-frame false positives. Lost tracks are kept for `lost_track_buffer` frames — scaled by the source frame rate, so the buffer means the same amount of *time* on a 15 FPS stream and a 60 FPS one.

### Counting without double-counting

The naive line counter watches the box centre and counts whenever it changes side. Every object that stops on the line and wobbles then gets counted repeatedly.

Instead, `LineZone` tracks which side **all four box corners** are on, and only registers a crossing when every one of them agrees it has flipped. An object straddling the line stays "undecided" and keeps whatever side it last committed to.

Direction convention: an object counts as `in` when it crosses towards the side 90° clockwise from `start → end`. For a line drawn left to right that is downwards in the frame. Swap the endpoints or set `flip: true` to reverse it.

### Speed that means something

Pixels per frame is not a speed: an object near the camera covers far more pixels per second than the same object at the far end of the road. `SpeedEstimator` first maps image points onto a bird's-eye view through a homography built from four ground-plane points whose real spacing you know, then differentiates position in metres.

Calibration is the part that goes wrong. Get the four points wrong and every reading is off by the same factor, with no symptom other than implausible numbers. `examples/speed_estimation.py` prints a calibration check you can sanity-test before trusting the output.

---

## Output

**Annotated video** — boxes coloured stably per track, captions, motion trails, zone and line overlays, and a stats panel with live throughput and counts.

**`events.csv`** — one row per analytics event, nothing else:

```csv
kind,frame_index,timestamp,tracker_id,class_id,label,direction,in_count,out_count,occupancy,dwell_seconds,speed_kmh,state
line_crossing,54,1.8,8,7,midline,in,1,0,,,,
zone_enter,17,0.567,6,0,watch area,,,,1,0.0,,
zone_capacity,88,2.933,-1,-1,watch area,,,,4,,,exceeded
speed_violation,143,4.767,12,2,speed,,,,,,72.4,
```

**`results.jsonl`** — one JSON object per frame, streamable while the run is still going:

```json
{"frame":55,"timestamp":1.833,"objects":8,"stats":{"fps":91.9,"current":8,"unique":8},"detections":[{"id":1,"class_id":7,"label":"truck","confidence":0.2,"bbox":[651.2,213.4,798.1,293.0]}]}
```

**`RunSummary`** — returned by `pipeline.run()`, with per-line counts, per-zone stats, unique counts by class and per-stage timings.

---

## Performance

`RunSummary.stage_timings_ms` reports mean milliseconds per stage, so you can see where the budget goes rather than guessing:

```
timing      detect 18.40ms  render 3.12ms  track 0.87ms  analyze 0.31ms
```

Detection dominates on real video. Practical levers, roughly in order of effect:

- **A smaller model.** `yolov8n` over `yolov8m` is several times faster.
- **`stride: 2`.** Halves the work. The tracker is told about the change, so the motion model and lost-track buffer stay correct.
- **`image_size: 480`.** Quadratic in cost, and often fine for large objects.
- **`half: true`** on a GPU.
- **Drop the video output.** The render pass is skipped entirely when no sink wants pixels, so an analytics-only run costs nothing to draw.
- **`buffer_size: 1`** is set automatically for live sources, so an RTSP stream stays on the newest frame instead of falling behind into a backlog.

---

## Development

```bash
pip install -e ".[dev]"
pytest                        # 371 tests, ~4s, no weights or GPU needed
ruff check .
```

The test suite runs against the synthetic scene, which has known ground-truth identities — so tracking quality is asserted, not eyeballed: `test_tracks_the_synthetic_scene_without_id_switches` fails if a regression introduces even one id switch.

```
visionflow/
├── core/          Detections, geometry, the Pipeline orchestrator
├── detection/     YOLO, ONNX and synthetic backends behind one interface
├── tracking/      ByteTrack, Kalman filter, Hungarian assignment
├── analytics/     lines, zones, speed, heatmap, trajectories, counters
├── io/            video/camera/stream/folder sources; video/JSONL/CSV sinks
├── viz/           palette, annotators, renderer
└── utils/         FPS and stage timers, logging, synthetic scene, zone editor
```

---

## License

MIT — see [LICENSE](LICENSE).

ByteTrack is described in [*ByteTrack: Multi-Object Tracking by Associating Every Detection Box*](https://arxiv.org/abs/2110.06864) (Zhang et al., ECCV 2022). The implementation here is written from the paper against this project's own data types.
