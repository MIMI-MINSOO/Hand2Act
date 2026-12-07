# Project guide — architecture, calibration and interfaces

This is a **living** technical guide. Codex may update only the relevant sections as implementation is verified. For actual progress and test evidence see `PROGRESS.md`.

## Architecture / milestones
Two fixed RGB cameras (D435i and D415, camera roles determined by serial) → per-camera timestamped frames → stereo pairing/sync → MediaPipe 2D×2 → 3D triangulation → palm frame + pinch → retargeting/filter/IK → MuJoCo → optional real robot. Robot wrist/base RGB plus actual robot feedback and command timestamps form the demonstration dataset. Stereo camera-to-camera calibration **does not** provide robot-base calibration; `T_base_cam0` must be measured independently.

| Stage | Deliverable / acceptance evidence |
|---|---|
| M0 | Existing tests, Git state, detected serials/firmware/RGB modes, physical board specification |
| M1 | Separate factory RGB K/dist/model files, ChArUco validation median/p95 and saved samples |
| M2 | Fixed stereo `T_cam1_cam0`, common-ID matched pairs, held-out epipolar/reprojection errors, baseline sanity |
| M3 | Continuous two-camera capture, raw frames/timestamps, drops/jitter, independently measured clock offset |
| M4 | Stereo 3D hand pose, cheirality/reprojection/angle/bone-length checks, monocular comparison |
| M5 | Simulation first; robot driver, safety and measured end-to-end control delay |
| M6 | Synchronized robot-view RGB, actual state and commanded action, re-loadable dataset |

Later three-person ownership: **A** capture/sync/recording/export, **B** stereo geometry/tracking/evaluation, **C** retargeting/IK/robot/integration. Shared contracts need review. Only implement the current milestone.

## Calibration protocol (M0–M2)
**Board:** Confirm actual printed dictionary, `squares_x`, `squares_y`, `square_length_m`, `marker_length_m`, OpenCV/legacy pattern, print scale and physical flatness. Existing default may refer to 5×7 squares, 35 mm squares, 26 mm markers and `DICT_4X4_50`: **not verified** for this rig. Never infer unspecified marker length/dictionary from a stated 40 mm square size.

For stereo calibration, use `--config configs/stereo.yaml`; it extends the unchanged monocular default and records the TXT reference as 5×7, 40 mm squares, 24 mm markers and `DICT_6X6_250`. Validation remains blocked until board width/height and square/marker lengths are physically measured. Consistent physical measurements are authoritative when they differ from the reference.

**RGB device probe:** Identify both cameras by serial, firmware and supported RGB color modes. Prefer a common resolution/FPS such as 1280×720@30 **only if supported by both**. Run simultaneous color streams, save K, `dist`, model and active resolution/FPS, sensor timestamps/domain, frame numbers and host `monotonic_ns` receive times; measure FPS/intervals/drops. Verify manual exposure/focus/white-balance controls if supported. Do not use depth/IR intrinsic parameters.

**Intrinsic validation:** Capture board views at center/edges and several distances/tilts. Compare observed corners with factory RGB K/dist using a **compatible** distortion model. Report per-view, median and p95 reprojection errors with valid sample counts. Factory calibration RMS is unknown; validation reprojection error is a distinct measurement. If needed, separately compare ChArUco-refitted intrinsics without overwriting factory values.

**Stereo extrinsic:** Board must be stationary for each image pair unless synchronization is independently demonstrated. Capture many diverse paired images and keep calibration (~30) and holdout (8-10) in separate directories. Match **identical ChArUco corner IDs** in both cameras and sorted order, express board points in meters. For supported distortion models, use fixed intrinsics and appropriate OpenCV stereo calibration (`CALIB_FIX_INTRINSIC`). Record transform `T_cam1_cam0`, inverse, serial assignment, board specs, fitted/held-out errors, counts, baseline and raw images. Verify proper R, sensible metric baseline, positive depth and independent held-out images. Do not use raw distorted pixels with normalized-ray projectors. Flat-table XY translation/in-plane rotation is an initial paper-board protocol, not evidence of uniform accuracy throughout the 3D workspace; add rigidly supported height/tilt diversity when possible without bending the board.

**Mono/stereo evaluation:** Save one immutable paired RGB recording, run MediaPipe once per camera, and cache its 2D/world outputs. B1-A and B1-B reuse the existing PnP/hand model; transform B1-B from cam1 to cam0 with `T_cam0_cam1`. B2 triangulates in cam0 from the same 2D cache. Report per-method validity and all-method common-valid subsets separately. Nearest pairing is the online result; offline landmark interpolation is a separate result. Sensor `system_time` is not described as exposure time. Without independent GT, report jitter, bone consistency and method disagreement rather than accuracy.

**Rig freeze:** After mounting, changes in lens focus, cropping, image resolution or physical position may invalidate calibration. Preserve raw calibration samples and verification reports. Large raw data, local hardware overrides and serial-specific configuration should be ignored by Git as appropriate. Existing config loader supports `extends: default.yaml`; keep old monocular defaults stable.

## Data contracts (draft; refine without breaking B1)
- `T_A_B`: transforms **B → A** using homogeneous column vectors. `T_cam1_cam0` transforms cam0 points to cam1. OpenCV camera axes x right / y down / z forward. 3D meters, joints radians, host time monotonic nanoseconds.
- `CameraFrame`: `camera_id`, `serial`, `frame_idx`, `image_bgr[H,W,3]`, `host_received_ns`, `sensor_timestamp` plus `timestamp_domain`, active resolution and capture metadata. No assumption that different sensors share a clock.
- `IntrinsicCalibration`: `serial`, color stream profile, `K`, distortion coefficients **and model**, source (`factory`/`refit`), measured validation statistics. Reuse existing `handdata.core.camera.Intrinsics` format where compatible, store additional provenance in metadata/sidecar. The OpenCV adapter accepts `none` and unmodified Brown-Conrady directly; another RealSense model is accepted only when every distortion coefficient is exactly zero, making it a no-distortion projection while preserving the original model in metadata. Nonzero unsupported models fail explicitly.
- `StereoCalibration`: cam0/cam1 serials, active intrinsic references, `T_cam1_cam0`, inverse, board spec, matched-ID sample counts and fit/held-out statistics. The implementation fixes factory intrinsics, rejects per-pair relative-pose outliers, and refuses metric output while physical board verification is false.
- `StereoPoseEstimate`: 21x3 cam0-frame landmarks with per-joint validity/reason, palm/EE pose, quaternion xyzw, pinch/gripper validity, pair gap and quality flags. Raw pixels are undistorted to normalized rays and triangulated with `[I|0]`, `[R|t]`; `K` is not applied again. **Camera coordinate position is not robot-base position** until `T_base_cam0` is obtained.

## D415 monocular validation path

`apps.mono_realsense` adds a serial-bound, color-only source (`core.realsense_mono`)
and reuses `FrameProcessor`, ruler fitting and `ArmTeleop`/`SimScene`. It never
estimates runtime board pose or uses stereo extrinsics. Active factory color
intrinsics use the existing distortion-model guard; there is no approximate-K
or camera-index fallback. Scale comes from an explicit wrist(0)–middle-MCP(9)
measurement or an explicitly supplied hand model. Camera validity excludes the
expected `NO_BOARD` flag without redefining legacy base-frame `FrameResult.valid`.
Relative simulation uses the existing clutch mapping, not measured `T_base_camera`.
The optional headless/key-callback SimScene parameters preserve default behavior.
On macOS, visible mono simulation runs under mjpython. OpenCV GUI lives in a
separate spawned `CameraPreview` process, keeping its main GUI thread separate
from MuJoCo. The bounded one-frame display queue may drop preview frames without
dropping capture/pose records; both windows feed quit/start/pause keys to the
parent. Preview startup/runtime failures are explicit, shutdown joins/terminates
the child, `--no-camera-preview` retains only MuJoCo, and headless spawns no GUI.
Windows/Linux keep their in-process OpenCV window. Reported processing latency
excludes subsequent preview drawing/IPC, RGB writing and exposure/USB delay. Visible
live simulation requires 15 consecutive valid poses and an explicit Space start;
loss beyond hold_sec pauses it and requires another ready/start cycle. Each start
anchors current hand and simulation poses. Headless/replay/explicit auto-start keep
automatic diagnostic behavior; duration includes waiting before start. The
existing single-hand `accept_other_side` fallback is honored; side mismatch
remains explicitly recorded and does not silently rewrite the detection label.
Each unique ignored run saves timing/provenance, optional RGB and camera poses;
simulation commands/qpos are distinct from measured physical robot state.
Recorded RGB sessions can be replayed with their original capture timestamps and
factory intrinsics, without camera access. Replay compute speed is reported
separately from live FPS/latency; input observations are never overwritten.

An optional fixed `T_control_camera` binds a table-oriented control frame to the
serial/profile/K. Its rotation maps relative translation; its full transform
provides a recorded estimated height. It is not measured `T_base_camera` and is
invalid after moving the camera. No runtime board estimation is added. The demo
fallback assumes an overhead camera. One Euro filters simulation targets, while
camera pose, raw/filtered targets and FK positions remain separately recorded.
Unmeasured low/high/low trials establish software response/qualitative following,
not centimeter accuracy or independent hand-depth ground truth.

`configs/mono_d415_nero.yaml` selects a separate official NERO single-arm scene,
generated by `scripts.build_nero_single` using the existing dual-builder model/TCP
helpers. The assumed base is at z=0.75 m with yaw=pi; home TCP is (0.35, 0, 0.90) m,
pointing down. This does not restore the missing WeGo CAD layout. Source provenance
and model copies stay ignored, existing outputs are refused, and the initial
setting uses pos_scale=1.0/rot_scale=0 (demo arm stays 0.5). Original dual/B1 paths remain.
Relative teleop position: `p = p0 + pos_scale * pos_axis_scale * (R_base_camera @ dhand)`; `pos_axis_scale` is per robot-base axis (default [1, 1, 1]; real bimanual PiPER [1, 1.5, 1]).
Bimanual thumb pause: `teleop.thumb_pause.measure` = `lateral` (3D thumb_lateral, default) or `image` (`palm_fist.thumb_out_2d`: thumb tip outside the index-MCP line in index-to-pinky MCP units, NaN for an edge-on palm); `release_straight` sets the finger-curl limit for resuming (default = `straight`).

With a fixed control frame, the mono NERO app can modify a fresh in-memory MjSpec
for a virtual layout, preserving generated files. The base is placed on the
virtual table, 0.20 m to RGB-right of the optical-axis/table intersection. Its
nominal +X work direction rotates 90 degrees left from RGB horizontal forward,
toward the table interior. The requested final view is first-person: the eye is
0.45 m behind, 0.22 m left and 0.60 m above the virtual arm base, looking horizontally
in the same work direction with 35-degree downward pitch. This puts the right arm
in the lower-right view reaching over the desk. It arranges the NERO robot in a
human-like first-person view; it does not replace NERO kinematics with human anatomy. The fixed virtual
camera uses RGB pinhole focal lengths/principal point; optical x-right/y-down/z-
forward is converted to MuJoCo x-right/y-up/z-backward. Native render-frustum
tests check signs, principal point and focal lengths; separate tests check the
arm heading, right-side base and first-person eye/forward direction. Nonzero lens distortion is
unsupported for this view and fails explicitly. The virtual camera pose differs
from physical D415 pose: this is an arranged workspace view, not image registration
or measured robot extrinsics. Nominal/source and actual display transforms plus
base pose/heading are recorded in `simulation_view`. The same helper also supports
an RGB-aligned view when no arranged-view setting is supplied. Config without a
control frame retains its free viewer. No runtime ChArUco estimation is added.

Mono NERO control and display frames are distinct: `T_control_camera` keeps the
fixed physical table reference. With align_control_to_view, a gravity-preserving
yaw maps physical RGB-right to virtual viewer-right; the resulting
`R_sim_camera_control` drives both relative position and rotation. It is recorded
separately, not misrepresented as measured robot extrinsics. The end-to-end
PnP/target regression checks input-right moves viewer-right, not robot-forward.

`configs/mono_d415_piper.yaml` drives the right PiPER in the shared cube scene with
`--sim --physics`. `camera_view.keep_base` leaves the base where the cubes/table expect
it (front = world +X) and only adds the viewpoint. `gripper_kp: 400` overrides the
in-memory gripper gain (source 40 slips the 0.08 kg cubes). It sets
`hand.input_mirrored: true`: installed mediapipe 1.2.3 reports the actual hand on
unmirrored video, so the default flip swaps left/right.

Optional teleop keys (PiPER config only): `grip_hold` freezes and re-anchors the arm
while the hand opens/closes (palm PnP jumps when knuckles fold); `table_floor` clamps
the TCP target so a pitched finger box clears the table and ratchets the anchor, so
lifting responds at once; `grasp_guide` draws a drop line, green when an object is
between the fingers. Replay steps physics by recorded intervals. Preview keys use
`waitKeyEx` + `normalize_key` so Korean jamo do not alias to digits.

`apps/bimanual_realsense.py` is a separate two-hand app; the single-hand path is
unchanged. `HandAssociator` keeps sides by palm position, needs five equal labels for a
lone start and corrects a track whose label keeps disagreeing. Each `HandChannel` owns
PnP, palm reference, gesture, hold and anchor, and only the affected arm pauses on loss.
Overlapping palm boxes hold both arms. A palm at the image border
holds its arm, and `teleop.max_speed` caps the target speed. Wrist rotation follows yaw only (`rot_mode`,
`max_rot_speed_deg`) and is locked while closed (`rot_lock_closed`), because fist palm
rotation is unreliable; `steady_palm` re-solves the translation from a smoothed palm rotation and skips frames whose
landmarks do not fit (state `reject`); `flip_vote` is off (no benefit on real bimanual sessions); opt-in `ik.position_first_weight` re-solves with a low orientation
weight when position error exceeds 5 mm, because PiPER joint5 stops at +-70 deg. `ThumbPause` (straight fingers, thumb tip lateral
distance/hand length <=.35, resume >=.42, 0.20 s) clutches one arm and its gripper. The
palm reference comes from the hand model (`set_reference`), without plane calibration. `lifting.flip_vote` (opt-in) accumulates the IPPE
reprojection log-ratio to leave a wrong planar solution. `load_control_frame(...,
same_profile=False)` reuses a table frame across resolutions of the same camera.

The optional palm-fist method establishes `T_hand_plane` from the median of 15
valid flat/open 21-landmark samples in the metric palm frame. SVD fits the full
plane; normal sign follows the palm reference, the longitudinal axis follows
wrist-to-middle-MCP, and the origin is the palm center projected onto the plane.
Runtime pose transports this reference with the existing rigid palm PnP, rather
than treating curled fingers as a rigid plane. Grasp closes at mean four-finger
curl >=.30, every finger >=.18 and thumb fold >=.45 held for 0.10 s, and opens at mean
<=.20. The mean is used because back-of-hand fists occlude fingertips and MediaPipe
underestimates ring/pinky curl (about .25-.4). `fist_score` is the mean curl. Pending
gesture/calibration state resets on missing poses; a calibrated reference remains.
The original pinch path and public retarget/lifting APIs remain unchanged.

`--compare-methods` stores both candidate poses, validity, grippers, fist score,
original MediaPipe world/uvz and user phase labels on the same observations.
`compare_mono_methods` excludes pre-reference calibration, compares temporal steps
on common valid frames, estimates hold stability only on labeled >=1 s segments
after a 0.5 s settling exclusion, and reports intended-state agreement. Optional
IK comparison uses the recorded layout/mapping/enable/anchor events after both
methods are ready. The methods share depth/orientation tracking: fixed-reference
rotation changes do not create independent orientation accuracy evidence.
Different TCP origins also prevent interpreting between-method position distance
as accuracy. With no independent reference or labeled repeated trials, winner is
explicitly unset; IK residual and moving-frame step statistics are not hand error.

## Real PiPER bridge (M5; hardware motion untested)
`robot.piper_real` sends the **simulated IK joints** of the configured arm to a physical PiPER through
`piper_sdk` 0.6.x over CAN (`mono_realsense --robot dry|live`, `configs/mono_d415_piper_real.yaml`). It
does not add a camera–robot calibration: hand motion keeps the relative clutch mapping of the simulation.
- Joint mapping: sim rad → deg unchanged. `assets/piper` (agx_arm_urdf) and the Cashier
  `piper_description.urdf` give identical FK rotation (0°); the real controller's flange position matches
  sim FK within 3.6 mm (`can_slave`, 2026-11-30). Gripper `g∈[0,1]` → `g·gripper_open_mm` (0.001 mm units).
- A 200 Hz thread streams `JointCtrl`/`GripperCtrl`. Tracking follows the latest accepted target with
  per-joint speed/acceleration limits; home/rest moves are joint-space lines with min-jerk timing whose path
  is checked with sim FK first (`travel_min_z`), and start only after tracking has decelerated. Late ticks
  are dropped, not caught up; a final per-tick guard refuses to send any command step above the speed limit.
  The controller target is set to the measured pose before and during enable.
- Normal quit (`q`) moves to rest and disables after arrival; Ctrl+C or an exception holds in place and asks
  in the terminal before moving to rest or disabling.
- Rejected targets (workspace box in the robot base frame, IK error, per-frame step, target–measured lag)
  revert the simulated arm to the last sent joints and re-anchor, so sim and robot never diverge silently.
  Abnormal `arm_status`, stale feedback or another program commanding the bus stop or refuse control.
- `dry` connects passively (no frames sent) and never enables; `live` needs a typed `yes`, the manual
  Space gate, and leaves torque on unless the rest pose is reached or the operator confirms.
- Recorded `robot_*` fields keep target, streamed command and measured joints separate; host monotonic ns
  for the robot state is `robot_state_ns`.

## Submission entry points

`scripts/build_submission.py` packages the current `handdata` source, tracked configs, PiPER assets,
MediaPipe task/license, tests, dependency files and selected public observations. The single entry point
is `run_submission.py`: default saved-state simulation playback, `track` for RGB-to-physics, `robot-dry`
for the unchanged real bridge using both Echo drivers (`CAN none`, no transmissions). Physical
`robot-check`/`robot-camera-dry`/`robot-live` modes use Linux SocketCAN; live retains the existing typed
confirmation and manual Space gate. `--plan` opens no devices. File provenance is in the SHA-256 manifest.
The latest real episode lacks RGB PNGs, so re-tracking uses an explicitly labeled older 120-frame clip;
saved-state playback is not re-estimation or real-robot command replay. See `submission/README_FULL.md`.

## Common failure cases
Wrong printed square length silently changes metric scale; mismatched ChArUco IDs corrupt correspondences; unsupported RealSense distortion model corrupts reprojection; moving board with unsynced cameras corrupts stereo extrinsics; resize/crop invalidates K; low corner coverage and blurry views weaken calibration; sensor timestamps across cameras may be incomparable.

## Absolute replay (offline experiment)
`python -m handdata.apps.absolute_replay SESSION --event side:close:open:cube:below ... --out DIR` registers the table and
three cubes from hand-free depth frames, maps the RGB palm to the sim at scale 1.0 (origin = middle cube), and replays it with physics.
Grip frames come from the recorded fist gripper (`--auto side:cube:below`) or are labeled by hand (`--event`); TCP orientation stays at home. `--source depth` is evaluation only. It is not a control path.
