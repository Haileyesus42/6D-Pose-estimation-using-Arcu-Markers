# 6D Pose Estimation with ArUco Markers

Real-time 6-DoF pose estimation of a single ArUco marker from a webcam feed, using OpenCV.

The script detects a marker of known physical size, solves its pose with `solvePnP`, and overlays the marker's coordinate frame — position (X/Y/Z in metres), distance from the camera, and roll/pitch/yaw — directly on the video.

---

## What it does

For a marker of a known real-world size it recovers:

- **Translation** — the marker's 3D position relative to the camera, in millimetres internally and displayed in metres.
- **Rotation** — the rotation vector decomposed into roll, pitch, and yaw in degrees.
- **Distance** — Euclidean distance from the camera to the marker.

The overlay draws the marker outline, a labelled coordinate frame (red X, green Y, blue Z, white origin), and a status line for every detected marker. If the tracked ID is not in view, the frame reports that instead of failing silently.

## Requirements

- Python 3.9+
- OpenCV with the ArUco module — `opencv-contrib-python`, not plain `opencv-python`:

```bash
pip install opencv-contrib-python numpy
```

## Run

```bash
python main.py
```

Press `q` to quit. The default camera is device `0` at 1280×720.

## Configuration

Edit the constants at the top of `main.py`:

| Constant | Default | Meaning |
|---|---|---|
| `MARKER_SIZE_MM` | `100` | Physical side length of the printed marker, in millimetres |
| `DICTIONARY` | `DICT_6X6_250` | ArUco dictionary the marker was generated from |
| `MARKER_ID_TO_TRACK` | `42` | Only this ID is annotated; all markers are still outlined |

## Camera calibration matters

The script ships with a **placeholder intrinsics matrix** (focal length 1000, principal point at 640×360, zero lens distortion). Distance and orientation will be approximate until you replace it with your own camera's parameters.

Estimate them once per camera with an OpenCV ChArUco calibration, then paste the resulting `camera_matrix` and `dist_coeffs` into the corresponding block. Without a real calibration, expect scale error to grow with distance from the frame centre.

## Notes

- Pose is only as accurate as `MARKER_SIZE_MM` — measure the printed marker, including any border you may have trimmed.
- ArUco pose is stable up to roughly 3–5 m for a 100 mm marker at 720p; beyond that, corner-detection noise dominates.
- The 6×6 dictionary is used because it tolerates partial occlusion and motion blur better than the smaller 4×4 families.

## License

MIT — see [LICENSE](LICENSE).
