# Hand2Act — fixed stereo RGB extension

This file supplements the repository's existing `README.md`; do not replace the original monocular instructions.

Current priority (2026-11-30): validate one D415 using the
[RGB monocular quickstart](README.md#d415-rgb-단안-경로), then resume stereo comparison.
Visible live mono simulation waits for a stable hand and Space to start; prolonged
hand loss pauses it. The quickstart also covers the separately generated official
NERO single-arm scene (`configs/mono_d415_nero.yaml`); WeGo CAD assets remain absent.
macOS mono simulation also opens a separate RGB preview process with landmarks
and shared start/pause/quit keys; `--no-camera-preview` hides only that window.
NERO defaults to position-only control; add `--set teleop.rot_scale=0.5` for the
next relative-orientation trial. With a control frame, the NERO view now uses
a first-person eye position with the right arm reaching into the desk; this virtual
layout is recorded separately from physical camera/robot calibration.
NERO input axes now also align RGB-right to viewer-right while preserving table
height. `--method palm-fist --compare-methods` adds an open whole-hand plane
reference/palm-center pose and full-fist grasp alongside the original pinch path;
see the mono quickstart for labeled comparison capture and the comparison CLI.

**Goal:** Two fixed RealSense color cameras (D435i + D415) → calibrated 3D hand/EE pose → MuJoCo/real robot teleoperation → synchronized robot wrist/base RGB + measured joints + commanded actions. ChArUco is used for one-time calibration and validation, not necessarily during normal runtime. The initial milestone is **camera/intrinsic validation**, not full teleoperation.

## Files
- `AGENTS.md`: compact Codex operating rules; automatically read at task start.
- `docs/PROJECT_GUIDE.md`: architecture, interface conventions, calibration, milestones.
- `docs/PROGRESS.md`: current verified status, open issues and next task; Codex edits this each session.
- `prompts/FIRST_CODEX_PROMPT.md`: initial M0–M1 task prompt.

## Windows PowerShell quickstart
```powershell
git clone https://github.com/MIMI-MINSOO/Hand2Act.git
cd Hand2Act
git switch -c feat/stereo-calibration
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
codex
```
Use an available Python version compatible with the installed packages if 3.11 is unavailable. Copy this starter pack **into the repo root** before starting Codex. Record failed commands as failures, not successful checks.

## macOS ARM64 validation sequence

The 2026-11-30 audit on `fc25092` verified Python 3.12.16/arm64,
`pyrealsense2-macosx 2.56.5` import, ChArUco APIs and **49 passed, 9 skipped**.
SDK enumeration initially returned **zero devices in the agent process**. Later,
the isolated SDK 2.59.2 build and user-run USB 3.2 capture verified D415 RGB streaming
at 29.77 FPS with no frame gaps; see the current mono quickstart and progress report.
Previous Windows measurements below are
historical evidence; a moved rig requires new extrinsics and fresh validation.

The installed [community macOS wheels](https://github.com/cansik/pyrealsense2-macosx)
support Apple Silicon/Python 3.12 and expose the same `pyrealsense2` import.
[Official macOS guidance](https://dev.realsenseai.com/installation/macos-installation-for-realsense-sdk/)
describes incomplete SDK support and elevated USB access for many libusb tools.
Import success alone is insufficient. Begin with ordinary-user enumeration in a
local terminal; if devices remain absent, check cables, USB topology and access
errors before deciding whether elevated access or a source build is needed.
Do not use a default `rs.pipeline().start()` example: it may enable depth.

Use the existing `.venv` for this audit. `requirements.txt` currently requests
`pyrealsense2` unconditionally; a future small dependency change should select
`pyrealsense2` on Windows/Linux and `pyrealsense2-macosx` on Darwin. That change
has **not** been made or validated as a clean installation.

Run the following from the repository root in zsh/bash. Every attempt gets a new
ignored directory, including enumeration-only attempts; never reuse old outputs.

```sh
H2A_RUN="macos_arm64_$(date +%Y%m%d_%H%M%S)"
H2A_ROOT="results/$H2A_RUN"
mkdir -p results
mkdir "$H2A_ROOT"
git rev-parse HEAD > "$H2A_ROOT/commit.txt"
uv pip freeze --python .venv/bin/python > "$H2A_ROOT/packages.txt"
.venv/bin/python -m handdata.apps.realsense_probe \
  --list-only --out-dir "$H2A_ROOT/enumeration"
```

Proceed only when both devices have accessible serials and color profiles.
Set the serial variables from this new report, binding D435i to cam0 and D415 to
cam1. The commands below assume **confirmed** 640x480@30 support:

```sh
H2A_CAM0="REPLACE_WITH_D435I_SERIAL"
H2A_CAM1="REPLACE_WITH_D415_SERIAL"
.venv/bin/python -m handdata.apps.realsense_probe \
  --serial "$H2A_CAM0" --serial "$H2A_CAM1" \
  --width 640 --height 480 --fps 30 --duration 10 \
  --out-dir "$H2A_ROOT/probe"
test -e configs/stereo.yaml || cp configs/stereo.example.yaml configs/stereo.yaml
```

Inspect `probe_report.json`: the probe can fall back to another common profile.
Stop and revise the profile/config/filenames if it differs. A suggested initial
30 Hz streaming gate is each camera >=28 FPS, no timeout and no frame-number
drops; record host interval median/p95/jitter and timestamp domains as well.
This sequential-read probe does not measure inter-camera exposure sync.

Before board capture, edit the ignored `configs/stereo.yaml`: set these serials,
width/height/FPS, intrinsic paths to
`results/<run>/probe/intrinsics_color_<serial>_640x480_30.json`, and extrinsics to
`results/<run>/stereo_extrinsics.json`. Confirm actual board dictionary, layout,
legacy pattern, measured board/square/marker lengths and flatness before setting
the verification flags. Historical 5x7/40 mm/24 mm values are a reference.
Audit supported/current exposure, auto-exposure, white-balance and any focus
controls; fix the capture policy and record the settings. Existing CLIs do not
set or persist these sensor options. If a manual lock is required, a small
change applying it inside each capture pipeline is a prerequisite.
Archive the final config (the copy is provenance, not a runnable config path):

```sh
cp -n configs/stereo.yaml "$H2A_ROOT/config_snapshot.yaml"
```

Acquire 20-30 diverse **stationary-board** intrinsic views, then validate each
camera's factory RGB K/distortion. `s`/space saves, `q` exits. Cover image edges,
distances and rigidly supported heights/tilts. Wait for motion to settle;
blur/motion/gap warnings do not block saving. Require >=12 detected corners per
camera for intrinsic validation (capture itself only requires >=8 common IDs).

```sh
.venv/bin/python -m handdata.apps.stereo_capture \
  --config configs/stereo.yaml --out "$H2A_ROOT/raw/intrinsic"
.venv/bin/python -m handdata.calib.intrinsics \
  --config configs/stereo.yaml --images "$H2A_ROOT/raw/intrinsic/pair_*/cam0.png" \
  --stride 1 \
  --validate-factory "$H2A_ROOT/probe/intrinsics_color_${H2A_CAM0}_640x480_30.json" \
  --report "$H2A_ROOT/cam0_factory_validation.json"
.venv/bin/python -m handdata.calib.intrinsics \
  --config configs/stereo.yaml --images "$H2A_ROOT/raw/intrinsic/pair_*/cam1.png" \
  --stride 1 \
  --validate-factory "$H2A_ROOT/probe/intrinsics_color_${H2A_CAM1}_640x480_30.json" \
  --report "$H2A_ROOT/cam1_factory_validation.json"
```

`--stride 1` is essential for image sets; the intrinsic CLI otherwise samples
every tenth image and requires >=8 usable views. Suggested initial screening at
640x480: corner median <=1 px and p95 <=2 px in each camera with diverse coverage.
These are proposed experiment gates, not existing automatic acceptance rules or
proof of 3D accuracy. Investigate failures before considering an independent
`--save-refit` comparison; never overwrite factory intrinsics or invent RMS.

After M1 passes, capture about 30 new stereo calibration pairs and 8-10 separate
holdout pairs, keeping cameras fixed and the board stationary within each pair:

```sh
.venv/bin/python -m handdata.apps.stereo_capture \
  --config configs/stereo.yaml --out "$H2A_ROOT/raw/stereo_calibration"
.venv/bin/python -m handdata.apps.stereo_capture \
  --config configs/stereo.yaml --out "$H2A_ROOT/raw/stereo_holdout"
.venv/bin/python -m handdata.calib.stereo_extrinsics \
  --config configs/stereo.yaml --pairs "$H2A_ROOT/raw/stereo_calibration" \
  --holdout-pairs "$H2A_ROOT/raw/stereo_holdout" \
  --out "$H2A_ROOT/stereo_extrinsics.json" \
  --report "$H2A_ROOT/stereo_validation.json"
```

Review usable/inlier/rejected counts, held-out reprojection median/p95, neighbouring
corner-distance errors (mm), and baseline against an independent physical
measurement. Suggested initial screening: holdout reprojection p95 <=3 px and
corner-distance p95 <=2 mm for the historical 40 mm squares. Also check R and
positive depth before accepting M2. The current calibration report does **not**
include explicit epipolar or positive-depth statistics; these require a separate
audit. File creation alone does not complete M2 or validate the whole workspace.

Only after new calibration passes, restore the MediaPipe model and verify actual
hand detections before M3/M4. `stereo_sync_eval --capture-seconds` records and
then immediately replays, so it also needs the model and extrinsics. Each command
below is a separate, bounded trial; repeat static/dynamic with fresh filenames:

```sh
.venv/bin/python -c 'from handdata.core.tracker import ensure_model; ensure_model("assets/hand_landmarker.task")'
.venv/bin/python -m pytest tests/test_quicktest.py -q -rs
.venv/bin/python -m handdata.apps.stereo_sync_eval \
  --config configs/stereo.yaml --capture-seconds 10 \
  --data "$H2A_ROOT/sync_static_01.npz" --experiment static \
  --out "$H2A_ROOT/sync_static_01.json"
.venv/bin/python -m handdata.apps.stereo_sync_eval \
  --config configs/stereo.yaml --capture-seconds 10 \
  --data "$H2A_ROOT/sync_dynamic_01.npz" --experiment dynamic \
  --out "$H2A_ROOT/sync_dynamic_01.json"
.venv/bin/python -m handdata.apps.stereo_live \
  --config configs/stereo.yaml --sync-mode nearest --duration 10 --headless \
  --record-dir "$H2A_ROOT/live_static_01"
```

Compare all sync modes on each identical raw archive: pair-gap median/p95/max,
queue drops, unselected frames/reuse, valid-pose ratio/FPS, static jitter and
dynamic continuity. The prior >=25 valid-pose FPS goal remains unverified.
Common-domain timestamps are not exposure synchronization. Optional sparse LED
trials with `--led-roi0/1 x y w h` report **host-receive** event offset/drift with
frame/exposure/transport uncertainty, not a calibrated exposure clock.
Independent GT is needed for absolute hand-position accuracy. Mono comparisons
via `stereo_eval` additionally require the calibrated hand model.

M5 follows separately: restore the WEGO simulation assets, run
`.venv/bin/python -m pytest tests/test_teleop.py -q -rs`, then validate stereo
pose → retarget/IK integration, frame mapping, limits, stale-input timeout and
E-stop. Existing `teleop` is a monocular MuJoCo path; there is no stereo teleop
CLI to validate yet. Real robot motion is outside this calibration procedure.

## First physical checks
1. Verify printed ChArUco pattern and **measured** square/marker lengths (do not trust the repo default blindly).
2. Probe both RealSense device serials, supported color streams, factory RGB intrinsics and distortion models.
3. Validate factory intrinsics against several board views, preserve images/results.
4. After review, acquire many **stationary-board** pairs and calibrate fixed stereo extrinsics using common ChArUco IDs.

## M0/M1 commands

Create the ignored local config before running stereo commands:

```powershell
Copy-Item configs/stereo.example.yaml configs/stereo.yaml
```

Skip this copy when `configs/stereo.yaml` already exists. Fill in camera serials
and the matching factory intrinsic file paths. The example leaves physical board
verification disabled; confirm the installed board and enter its measured values
in the local config. Raw captures, calibration JSON and local config stay out of Git.

The probe is serial-bound (never numeric camera-index-bound). It lists color
profiles, selects a common profile (preferring 1280x720@30), exports one factory
RGB intrinsic JSON per serial, and records frame number, sensor timestamp/domain,
host `monotonic_ns`, measured rate/jitter and frame-number gaps.

```powershell
.\.venv\Scripts\python.exe -m handdata.apps.realsense_probe --list-only
.\.venv\Scripts\python.exe -m handdata.apps.realsense_probe `
  --serial <D435I_SERIAL> --serial <D415_SERIAL> `
  --duration 10 --capture-count 12 --capture-every 20 `
  --out-dir calib/realsense_probe
```

`configs/stereo.yaml` extends the unchanged `default.yaml` and carries the board
values from `configs/charuco_A4_5x7_40mm.txt`: 5x7 squares, 40 mm square,
24 mm marker and `DICT_6X6_250`. Before validation, measure the printed board
width/height and square/marker lengths, enter them under `board.verification`,
confirm every verification flag, and set `board.physical_verified: true`.
Measured square/marker lengths override the TXT reference when they differ.
Measure the printed board rectangle (expected 200x280 mm), preferably measure
several adjacent squares and divide, then measure marker side length. Do not use
the A4 paper edge (210x297 mm) as the board rectangle.

```powershell
.\.venv\Scripts\python.exe -m handdata.calib.intrinsics `
  --config configs/stereo.yaml `
  --images "calib_raw/cam0/*.png" `
  --stride 1 `
  --validate-factory calib/realsense_probe/intrinsics_color_SERIAL_640x480_30.json `
  --report calib/cam0_factory_validation.json
```

Add `--save-refit calib/cam0_charuco_refit.json` only for an independent
comparison; it never overwrites the factory file. In the previous Windows setup,
both cameras were verified at
640x480@30 after fully closing RealSense Viewer; a residual Viewer process keeps
the UVC interface busy.

## M2/M3 commands

The previous Windows board was verified as 5x7, 40 mm square, 24 mm marker and
200x280 mm; reconfirm the current board before using those values.
Keep the paper flat. Capture about 30 unobstructed calibration
pairs, then 8-10 independent holdout pairs in a different directory
(`s`/space saves, `q` exits):

```powershell
.\.venv\Scripts\python.exe -m handdata.apps.stereo_capture `
  --config configs/stereo.yaml --out calib_raw/stereo_calibration
.\.venv\Scripts\python.exe -m handdata.apps.stereo_capture `
  --config configs/stereo.yaml --out calib_raw/stereo_holdout
.\.venv\Scripts\python.exe -m handdata.calib.stereo_extrinsics `
  --config configs/stereo.yaml `
  --pairs calib_raw/stereo_calibration `
  --holdout-pairs calib_raw/stereo_holdout `
  --out calib/stereo_extrinsics.json --report calib/stereo_validation.json
.\.venv\Scripts\python.exe -m handdata.apps.stereo_live `
  --config configs/stereo.yaml --record-dir data/stereo_live_001
```

Live output is in the D435i/cam0 frame, never robot base. Nearest timestamp
pairing invalidates gaps above `stereo.max_pair_gap_ms`; equal `system_time`
domains do not prove exposure synchronization.

XY translation and in-plane rotation on a flat table are acceptable for an
initial calibration, but weakly constrain out-of-plane behavior. They do not
establish equal accuracy throughout the 3D workspace. If possible, add flat,
rigidly supported captures at other heights and tilts without bending the paper.

`stereo.pair_lookahead_frames=0` is the real-time default. Setting it to `1`
selects over one future frame and can reduce timestamp gap, but adds latency and
may skip many input frames. Keep the setting and selected frame numbers in each
evaluation report.

## Mono vs stereo evaluation

Record each static/dynamic/pinch/occlusion trial with `stereo_live`, then run all
three methods from the same saved images and shared MediaPipe detection cache:

```powershell
.\.venv\Scripts\python.exe -m handdata.apps.stereo_eval `
  --config configs/stereo.yaml `
  --recording data/stereo_live_001 --out results/stereo_live_001 `
  --experiment static --video
```

Use `--segments segments.csv` (`start_frame,end_frame,experiment`) for a mixed
recording and `--reuse-detections` for repeatable reruns. Outputs are
`frames.csv`, `summary.json`, `trajectories.npz`, `comparison.png`, and optional
`comparison.mp4`. Without an independently measured `--gt` NPZ, the report
labels 3D comparisons as stability/consistency/disagreement, never accuracy.
