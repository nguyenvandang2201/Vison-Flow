# Tracking

How the tracker works, and how to tune it when it misbehaves.

## The problem

A detector has no memory. Run it on frame 100 and frame 101 and you get two unrelated sets of boxes. Everything downstream — counting, dwell time, speed — needs to know that box #3 on frame 100 and box #7 on frame 101 are the same car. That is the tracker's only job: assign an id and keep it.

Two failure modes matter:

- **Id switch** — one object is given a new id partway through, so it is counted twice.
- **Id swap** — two objects exchange ids as they pass each other, so both trajectories become nonsense.

Both come from the same root cause: the association step running out of evidence, usually because the detector briefly stopped producing a box.

## ByteTrack

Most trackers filter detections by confidence and then associate what survives. ByteTrack's observation is that this throws away exactly the information needed to survive an occlusion. When a pedestrian walks behind a pillar, the detector does not stop seeing them — it sees them with low confidence. Discarding that box is what breaks the track.

So the association runs twice per frame:

**Pass 1 — high-confidence detections against every live track.**
Cost is `1 - IoU`, fused with detection confidence so a high-IoU match with a shaky box costs more than the same overlap with a confident one. Solved as a minimum-cost assignment, with matches above `minimum_matching_threshold` rejected.

**Pass 2 — the tracks still unmatched, against the low-confidence detections.**
A fixed IoU threshold of 0.5, no score fusion — the scores here are meaningless by construction. This is the pass that recovers objects mid-occlusion.

**Unconfirmed tracks** — those born on the previous frame — get one more chance against whatever high-confidence detections are left. If they do not match, they are deleted. This is what stops a single-frame false positive from becoming a track.

**New tracks** are only ever spawned from high-confidence detections left over after pass 1. The weak boxes rescue existing identities; they never create new ones.

## Motion model

Between frames each track is advanced by a Kalman filter over an 8-dimensional state:

```
(cx, cy, a, h, vcx, vcy, va, vh)
```

where `a` is the box aspect ratio `w / h`. Measurements are the `(cx, cy, a, h)` half.

Modelling **height** rather than area is the detail that matters. Process and observation noise are scaled by `h`, so uncertainty is proportional to apparent object size: a car 40 pixels tall at the end of the road is allowed to move a few pixels per frame, while one 400 pixels tall in the foreground is allowed to move ten times that. A single fixed noise scale would either lose the distant car or scatter ids across the near one.

A lost track keeps coasting on its last velocity, but its height velocity is zeroed — a track with no evidence should not keep growing or shrinking, which would eventually make its predicted box match anything.

## The assignment solver

Association is a rectangular minimum-cost assignment problem. `scipy.optimize.linear_sum_assignment` is used when SciPy is installed. When it is not, [`matching._hungarian`](../visionflow/tracking/matching.py) runs the same shortest-augmenting-path algorithm in NumPy, so the tracker has no hard SciPy dependency.

Both paths are tested against each other across a range of matrix shapes, so the fallback is not a second-class citizen.

## Tuning

| Symptom | Try |
|---|---|
| Objects get new ids after passing behind something | Raise `lost_track_buffer`. It is measured in frames at the source frame rate, so 45 is 1.5 seconds at 30 FPS. |
| Ids swap when two objects cross | Enable `per_class: true` if they differ in class. Otherwise lower `minimum_matching_threshold` so a doubtful match is rejected rather than made wrongly. |
| Flickering one-frame tracks in the counts | Raise `minimum_consecutive_frames` to 3–4. A track is not reported until it has been matched that many times. |
| Objects are never tracked at all | Lower `track_activation_threshold`. Nothing below it can start a track, no matter how many frames it persists. |
| Tracks jump onto the wrong object across the frame | Lower `minimum_matching_threshold` (towards 0.5). The default of 0.8 accepts matches down to 20% IoU, which is generous. |
| Slow, crowded scenes | Nothing here — association is already the cheapest stage. Look at `stage_timings_ms`; it will be the detector. |

`low_detection_threshold` sets the floor for pass 2. Below it, boxes are discarded entirely. Lowering it to 0.05 recovers more through heavy occlusion at the cost of occasionally dragging a track onto background clutter.

## Frame rate and stride

`lost_track_buffer` is scaled by the source frame rate on construction:

```python
max_time_lost = frame_rate / 30 * lost_track_buffer
```

so a buffer of 30 means "one second" whether the source is 15 FPS or 60 FPS. When `source.stride` is set, the pipeline passes the *effective* frame rate — the post-stride one — so the buffer still means the same amount of wall-clock time.

## Verifying it

The synthetic scene has known ground-truth identities, so tracking quality can be asserted rather than eyeballed:

```python
def test_tracks_the_synthetic_scene_without_id_switches():
    ...
    switches = sum(len(ids) - 1 for ids in actor_to_ids.values())
    assert switches == 0
```

If a change to the association logic costs even one identity, that test fails. That is the safety net for the whole tracking subsystem — keep it green.
