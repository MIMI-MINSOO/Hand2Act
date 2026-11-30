# Hand2Act

머리에 단 카메라(iPhone) 영상에서 맨손을 추적해 **로봇 base 기준 EE 위치·자세(6DoF) + 그리퍼 개폐(1)** 를
metric으로 뽑아 로봇 데이터로 저장하는 파이프라인. [hand-control-robot](https://github.com/advaithdasu/hand-control-robot)
구조를 기준으로 하되, teleop용 상대 매핑을 **PnP lifting 기반 절대 pose**로 바꿈.

```
iPhone(머리) ─▶ MediaPipe 2D 21kp ─▶ 손바닥 PnP (IPPE + LM) ─▶ T_cam_hand
             └▶ ChArUco PnP ─────────────────────────────────▶ T_cam_board
   T_base_ee = T_base_board · T_cam_board⁻¹ · T_cam_hand · (손가락 3D → pinch point, 축 대응)
   gripper   = 엄지–검지 끝 3D 거리, 캘리브레이션 범위로 [0,1] 정규화
```

| | 레퍼런스 (teleop) | 이 프로젝트 (데이터) |
|---|---|---|
| 깊이 | 손 크기 비율 heuristic | 실측 손 모델 + 손바닥 PnP (metric) |
| 손 크기 | 평균 손 | ChArUco 평면 역투영으로 사용자 손 실측 (또는 자) |
| 기준 좌표 | calibration 대비 상대, clutch | 보드 = 로봇 base, 절대 좌표 |
| 카메라 | 고정 | 머리 착용 → 매 프레임 보드 PnP로 ego-motion 상쇄 |
| 필터 | One Euro (causal) | 실시간 One Euro + 오프라인 양방향 Savitzky–Golay |

## 설치

Linux / macOS
```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10–3.12 권장
pip install -r requirements.txt
python -m pytest tests -q                               # 합성 데이터 테스트
```

Windows (PowerShell 5.1은 `&&` 미지원 → 한 줄씩)
```powershell
cd C:\Users\<사용자>\Projects\Hand2Act
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
MediaPipe 모델(`assets/hand_landmarker.task`)은 처음 실행할 때 자동으로 받습니다.

## D415 RGB 단안 경로

`mono_realsense`는 serial로 **color 스트림만** 열고, 활성 profile의 factory
K/distortion과 기존 손 모델/PnP → EE pose → 선택적 상대 MuJoCo 제어를 사용합니다.
stereo extrinsic, 런타임 보드 pose, 실제 로봇 드라이버는 사용하지 않습니다.

저장소 루트에서 먼저 10초 RGB 검사를 실행합니다. 이 Mac에서는 기존 SDK 2.56.5가
실패하고 별도 빌드한 2.59.2 + USB 3.2에서 **29.77 FPS / 286프레임 / gap 0**을
확인했습니다. 아래는 이 로컬 비교 빌드를 사용하는 명령입니다. 기존 `.venv` SDK는
그대로이며 `PYTHONPATH`를 지정한 실행에만 새 SDK를 적용합니다. Windows에서는
`sudo env PYTHONPATH=...` 없이 `.venv\Scripts\python.exe`로 실행합니다.

```sh
H2A_SDK="$PWD/results/realsense_sdk_2_59_2/build_make/Release"
sudo env PYTHONPATH="$H2A_SDK" .venv/bin/python -m handdata.apps.mono_realsense \
  --serial 816612060658 --probe-only --headless --duration 10 --record
```

기본 profile은 640x480@30이며 `--width`, `--height`, `--fps`로 변경합니다.
첫 프레임은 최대 10초(`--startup-timeout-ms`), 이후 프레임은 최대 2초 기다립니다.
다른 profile이나 웹캠으로 자동 전환하지 않습니다. 장치 열거만 성공하거나
0프레임인 실행은 스트리밍 성공이 아닙니다. `--probe-only`는 MediaPipe/IK를
실행하지 않으므로 hand/pose 관련 0값은 검출 실패를 의미하지 않습니다.

RGB 검사가 통과하면 **MediaPipe 0번(wrist)–9번(middle MCP)** 길이를 실측합니다.
12번은 손가락 끝입니다. 아래 0.09는 실측이 9 cm일 때만 쓰는 예시입니다.
손을 편 채 카메라를 향해 유지하면 30회 검출로 기존 ruler 손 모델을 생성합니다.

```sh
sudo env PYTHONPATH="$H2A_SDK" .venv/bin/python -m handdata.apps.mono_realsense \
  --serial 816612060658 --wrist-middle 0.09 --duration 20 --record
```

포함된 demo arm으로 상대 teleoperation을 확인합니다. macOS의 보이는 MuJoCo
viewer는 `mjpython`이 필요합니다. macOS에서는 OpenCV GUI 충돌을 피하려고
카메라 영상을 별도 프로세스 창으로 표시하고, Windows/Linux에서는 같은 프로세스에서
표시합니다. 카메라 창에는 랜드마크와 제어 상태, 유효 pose의 cam Z/추정 높이가 표시됩니다.
두 창 모두 Space·종료 키를 받습니다. 카메라 창만 숨기려면 `--no-camera-preview`,
화면 없이 검증하려면 `python`과
`--sim --headless --duration 10`을 사용합니다.

```sh
sudo env PYTHONPATH="$H2A_SDK" .venv/bin/mjpython -m handdata.apps.mono_realsense \
  --serial 816612060658 --wrist-middle 0.09 --sim --record
```

MuJoCo 창(또는 카메라 창)에서 `q`/Esc로 종료합니다. 보이는 live simulation은
처음에는 멈춰 있으며, 유효 손 pose가 15프레임 이어져 `READY`가 되면 **Space로 시작**합니다.
Space를 다시 누르면 일시정지합니다. 손을 0.4초 넘게 놓치면 자동 정지하고,
다시 `READY`에서 Space를 눌러 현재 위치를 기준으로 시작합니다.
`--duration`은 Space를 누르기 전 대기 시간도 포함하므로 자유롭게 시험할 때는 생략합니다.
`--auto-start`, headless, replay는 자동 시작 경로입니다.
`--hand-model <json>`으로 같은 손의 저장된 모델을 명시적으로 재사용할 수 있습니다.
한 손만 보일 때 기존
`hand.accept_other_side: true` fallback을 따르며, MediaPipe 좌우 라벨과
`side_matched`/`SIDE_MISMATCH`는 원본대로 기록합니다.

실시간 목표 pose에는 기존 **One Euro filter**가 적용됩니다. 기본 이동 배율은 0.5이고,
단안 depth는 RGB/손 모델/PnP 추정값입니다. RealSense depth 센서는 사용하지 않습니다.
이 demo 설정의 축은 위에서 내려다보는 카메라용이며, 기울어진 카메라는 고정된
`--control-frame <json>`으로 테이블 수직축을 사용할 수 있습니다. 파일의 serial/profile/K가
활성 카메라와 같아야 하며 카메라를 옮기면 다시 구합니다. 실행 중 보드를 추적하지 않습니다.
이는 상대 시뮬레이션 좌표계로, 실제 로봇 base calibration은 아닙니다.
같은 손 모양으로 **낮게 → 높게 → 낮게** 움직여 방향·반응·복귀를 확인합니다.
정확한 cm 실측 없이도 이 확인은 가능하지만 절대 높이 정확도를 판정할 수는 없습니다.

공식 NERO 단일 팔은 기존 양팔 생성 함수로 모델/TCP를 재사용하여 만들 수 있습니다.
`main`에도 `assets/nero/`는 Git에서 제외되어 있으므로 모델은 별도로 준비합니다.
공식 `agx_arm_sim`의 `mujoco/agilex_arm/agilex_nero` 폴더를 받은 뒤:

```sh
.venv/bin/python -m scripts.build_nero_single \
  --nero-dir results/nero_official_20261130/mujoco/agilex_arm/agilex_nero \
  --source-commit f8cd8b147c75d59e14f90fb0646770eefa268ed0
sudo env PYTHONPATH="$H2A_SDK" .venv/bin/mjpython -m handdata.apps.mono_realsense \
  --config configs/mono_d415_nero.yaml --serial 816612060658 \
  --wrist-middle 0.09 --sim --record
```

생성기는 기존 `assets/nero/single/`을 덮어쓰지 않습니다. NERO 설정은
`pos_scale=1.0`(손 이동량과 1:1), `rot_scale=0`이며, WeGo CAD 장착 배치와는 별도의 가상 단일 팔입니다.
기존 양팔은 CAD와 모델을 복원한 뒤 `configs/nero_dual.yaml`로 사용합니다.
NERO 위치 제어는 실시간 기록으로 확인했습니다. 기본 `rot_scale=0`은 집게 끝의
방향을 고정하며, 개별 손목 관절을 잠그는 설정이 아닙니다. 상대 회전 추종은
기존 명령 끝에 `--set teleop.rot_scale=0.5`를 붙여 시험합니다. 같은 live pose를
재생한 IK 수렴률은 0/0.5/1.0에서 99.08/96.58/91.51%였으며,
이 결과는 회전 추종의 실제 정확도나 새 실행의 성공률을 보장하지 않습니다.
실제 로봇은 미검증입니다.

NERO에서 `--control-frame`을 제공하면 가상 베이스는 RGB 중심축의 테이블 교점에서
영상 오른쪽으로 0.20 m에 둡니다. 팔 작업 방향은 카메라 수평 전방에서 왼쪽 90°로
돌려 책상 안쪽을 향합니다. 가상 카메라는 1인칭 눈 시점으로 베이스보다 뒤 0.45 m,
왼쪽 0.22 m, 위 0.60 m에 두고, 팔 전방과 같은 수평 방향에서 아래로 35°를 봅니다.
오른팔이 시야 오른쪽에서 앞으로 뻗는 배치입니다. 이는 사용자가 정한 가상 배치이며 실제 D415와 같은 위치의
픽셀 정합이나 로봇 base calibration이 아닙니다. RGB 내참수의 화각을 사용하고,
배치/관측 변환은 `session.json`의 `simulation_view`에 따로 저장합니다.
`teleop.camera_view.base_right_m`, `work_yaw_offset_deg`, `eye_back_m`/`eye_left_m`/`eye_up_m`, `look_down_deg`로 조정합니다.
control frame이 없으면 기존 자유 시점으로 실행합니다.

NERO 기본 `teleop.align_control_to_view: true`는 **제어 축도 시점에 맞춥니다**.
RGB의 좌우 이동은 가상 화면의 좌우 이동으로 매핑하며, 고정 테이블 기준 높이 축은
유지합니다. 보정용 `T_control_camera`와 제어용 `R_sim_camera_control`은 별도로 저장합니다.

기존 pinch 방식과 새 평면/주먹 방식은 `--method pinch|palm-fist`로 선택합니다.
새 방식에서는 손가락을 모두 편 평평한 손을 15개 유효 프레임 유지해 21점 평면을
기준으로 잡습니다. 이후 위치 기준은 손바닥 중심이고, 주먹을 쥘 때도 손바닥으로
그 평면을 추적하므로 구부러지는 손끝이 기준 위치를 끌고 가지 않습니다.
네 손가락 굽힘 평균 0.30 이상(각 0.18 이상)이고 엄지가 접힌 상태를 0.10초 유지하면 닫히며,
평균이 0.20 이하로 펴지면 열립니다. 두 방식의 metric 깊이/기본 방향 추적은 기존 손바닥
PnP를 공유하며, 새 방식이 독립적인 3D 정확도를 보장하지는 않습니다.

현재 Mac의 새 방식/동일 입력 비교 기록:

```sh
sudo env PYTHONPATH="$H2A_SDK" .venv/bin/mjpython -m handdata.apps.mono_realsense \
  --config configs/mono_d415_nero.yaml --serial 816612060658 \
  --hand-model results/mono_d415_replays/mono_20261130_155646_atnu9ip9/hand_model.json \
  --control-frame results/d415_table_frame_20261130_7o6kg22r/control_frame.json \
  --method palm-fist --compare-methods --sim --record --set teleop.rot_scale=0.5
```

PiPER 큐브 쌓기(오른팔, 물리 시뮬레이션; NERO 대신 사용):

```sh
H2A_SDK="$PWD/results/realsense_sdk_2_59_2/build_make/Release"
sudo env PYTHONPATH="$H2A_SDK" .venv/bin/mjpython -m handdata.apps.mono_realsense \
  --config configs/mono_d415_piper.yaml --serial 816612060658 \
  --hand-model results/mono_d415_replays/mono_20261130_155646_atnu9ip9/hand_model.json \
  --control-frame results/d415_table_frame_20261130_7o6kg22r/control_frame.json \
  --method palm-fist --sim --physics --record
```

`--physics`가 없으면 큐브를 잡을 수 없습니다. `R`은 큐브와 팔을 처음 상태로 되돌리고 일시정지합니다. 한글 입력 상태의 `ㄱ`도 `R`로 처리합니다.
`--record-depth`를 추가하면 raw depth를 평가용으로만 저장합니다(제어에는 쓰지 않음). 비교 방법: `docs/DEPTH_COMPARISON.md`.
주먹을 쥐고 펴는 동안 팔은 잠깐 멈추고 그 자리에서 다시 기준을 잡습니다(`teleop.grip_hold`). 목표 높이는 손끝이
테이블에 눌리지 않게 제한됩니다(`table_floor`). 바닥 안내선이 초록이면 큐브가 집게 사이에 있습니다.
집게 방향은 고정(`rot_scale=0`)이며 `assets/piper`는 `origin/feat/mono-palm-pnp` 2dcef7b에서 가져왔습니다(MIT).

**자동 보고서:** `--record`로 촬영을 끝내면 백그라운드에서 세션 폴더의 `report/`에 `motion.mp4`(RGB | MuJoCo),
`report.html`(RGB/depth의 카메라 z·월드 z 표와 그래프), `z_frames.csv`, `z_summary.json`을 만듭니다(한 손·양손 공통,
depth 비교는 `--record-depth` 필요, 끄기 `--no-report`). 다시 만들기: `python -m handdata.apps.session_report <세션>`.

양손 → PiPER 양팔(물리 시뮬레이션, 848×480, 스케일 1.5):

```sh
sudo env PYTHONPATH="$H2A_SDK" .venv/bin/mjpython -m handdata.apps.bimanual_realsense \
  --serial 816612060658 \
  --hand-model results/mono_d415_replays/mono_20261130_155646_atnu9ip9/hand_model.json \
  --control-frame results/d415_table_frame_20261130_7o6kg22r/control_frame.json \
  --record --record-depth
```

Space 시작/정지, `R` 리셋, `[` `]` 위치 스케일 ±0.25, `,` `.` 손목 회전 스케일 ±0.25(0 = 고정, 기본 1.0), `Y` yaw만/전체 회전 전환(기본 yaw), `q` 종료. 주먹은 손등이 카메라를 향하게 쥐세요(엄지 쪽을 위로 세우면 너클이 가려 튑니다).
쥔 동안에는 집게 방향이 고정됩니다. 화면에 `GRASP`가 뜨면 큐브가 집게 사이에 있습니다. **손가락을 편 채 엄지를 손바닥 아래로 숨기면 그 팔만 정지**, 엄지를 내밀면 멈춘 자리에서 재개합니다(정지 중 손을 옮겨도 됨).
한 손이 사라지면 그 팔만 멈추고 다시 보이면 이어집니다. 주먹 중에는 엄지로 정지할 수 없으니 잡은 채 쉬려면 손을 화면 밖으로 뺍니다.
왼손 모델은 오른손을 좌우 반전해 씁니다(`--hand-model-left`로 교체). 848×480이 안 되면 `--width 640`.

처음 손을 펴서 평면 기준을 잡고 `READY`에서 Space로 시작합니다. 창의 숫자 키로
관측 구간을 표시합니다: `1` 편 손 정지, `2` 위치 이동, `3` 회전, `4` 주먹 정지,
`5` 펴기/쥐기 반복, `0` 자유 움직임. 정지 구간은 각각 3초 이상 유지합니다.
정확한 cm 이동 실측은 요구하지 않습니다. 실제 움직인 구간을 정지로 표시하면
흔들림 지표에 실제 이동이 섞이므로 해당 구간을 다시 기록합니다.

```sh
.venv/bin/python -m handdata.apps.compare_mono_methods \
  data/mono_d415/mono_REPLACE_WITH_RECORDED_SESSION
```

`--compare-methods`는 한 번 검출한 같은 입력에서 양쪽 pose/그리퍼를 기록합니다.
비교기는 양쪽 기준 설정이 끝난 뒤의 공통 프레임에서 이동/회전 변화, 큰 튐,
표시한 정지 구간의 흔들림, 원하는 개폐 상태와의 일치 및 동일 제어 구간 IK 오차를
새 `results/mono_method_comparisons/` 폴더에 저장합니다. 원점 정의가 다른 두 pose의
서로 간 위치 차이를 정확도 오차로 사용하지 않습니다. 표시 없는 이전 영상으로는
정지 정확도/파지 성공률/절대 3D 정확도 우열을 판정하지 않습니다.

저장된 `--record` 세션은 카메라와 sudo 없이 재처리할 수 있습니다. 입력의 RGB와
타임스탬프는 그대로 두고 새 출력 폴더를 만듭니다. 아래 경로는 실제 세션 경로로
바꿉니다. replay는 가능한 속도로 처리하며, live FPS/지연 측정으로 해석하지 않습니다.

```sh
.venv/bin/python -m handdata.apps.mono_realsense \
  --replay data/mono_d415/mono_REPLACE_WITH_RECORDED_SESSION \
  --wrist-middle 0.09 --sim --headless --out results/mono_d415_replays
```

매 실행은 Git에서 제외된 `data/mono_d415/mono_<시각>_<고유값>/`에 저장됩니다.
factory `intrinsics_color.json`, 생성 시 `hand_model.json`, 설정/장치/요약
`session.json`, 센서 시각/domain·frame number·host monotonic ns·가용 metadata
`frames.jsonl`, UV/3D/카메라 EE/품질/선택적 sim 관절값 `poses.npz`를 생성합니다.
NPZ에는 추정 `ee_pos_control`, `sim_control_enabled`, 필터 전후 목표 위치
`sim_target_pos_raw`/`sim_target_pos_filtered`, simulation FK `sim_ee_pos`도 구분하여 저장합니다.
`--record`는 처리한 입력 RGB를 `rgb/*.png`로 보존합니다. sudo로 만든 새 세션은
호출 사용자에게 소유권을 돌려줍니다. 요약 FPS는 해당 처리 경로의 측정이며
`processed_fps`는 시작 대기/종료 시간도 포함합니다. host receive-to-output 지연은
노출 지연을 포함하지 않습니다. probe의 지연은 손 추적 지연이 아닙니다. 단안 크기는 실측
손 모델에 의존합니다. 기존 `NO_BOARD` 플래그가 있어도 카메라 pose는 별도의
`valid_camera_pose`로 판정하며, 이를 로봇 base 좌표로 해석하지 않습니다.

## 빠른 테스트 (캘리브레이션 없이 노트북 웹캠)

```powershell
.venv\Scripts\python -m handdata.apps.quicktest --wrist-middle 0.09
```
- `--wrist-middle`: 손목 관절 ~ 가운뎃손가락 뿌리 관절(주먹 쥘 때 튀어나오는 마디) 길이를 자로 잰 값 [m]
- 시작하면 손을 펴서 카메라를 향해 1~2초 들고 있기 → 손 모델 자동 생성 (`k`로 다시)
- 근사 K(화각 `--hfov`, 기본 65°)를 쓰므로 **깊이는 f 오차에 비례해서 틀림**. 줄자로 손을 카메라에서
  50cm에 두고 화면의 z가 50cm가 되도록 `--hfov`를 조정하면 대략 맞출 수 있음 (z ∝ f)
- 왼손이면 `--set hand.side=left`, 외장 웹캠이면 `--camera 1`

확인할 것
1. 초록 원(손 모델 재투영)이 빨간 점(검출)과 겹치는지 — reproj 수 px 이하
2. 손을 돌리면 palm 좌표축이 같이 도는지, 뒤집힌 축으로 튀는 프레임(flip)이 없는지
3. 손을 카메라 쪽으로 당기면 z가 줄고, 우측 하단 top view의 점이 아래로 내려가는지
4. 엄지·검지를 붙이면 gripper가 0 쪽으로 가는지
5. `r`로 기록하면 `data/quicktest/qt_*/episode.npz`에 카메라 기준 EE(`ee_pos_cam`, `ee_quat_cam`) 저장

## 사용 순서

모든 명령은 프로젝트 루트에서 실행. 설정은 `configs/default.yaml`, 일회성 변경은 `--set key=value`.

**0) 보드 출력**
```bash
python -m handdata.calib.make_board --out calib/charuco_A4.png --hand-marker-id 40
```
A4에 100% 배율로 인쇄 → 폼보드 등 평평한 판에 부착 → 사각형 한 칸을 자로 재서
`board.square_length`, `board.marker_length` 수정 (이 값이 모든 metric의 기준).

**1) 카메라 intrinsic** — 수집 때와 같은 해상도·방향·렌즈로, 보드를 화면 곳곳·여러 각도로 20~30초 촬영
```bash
python -m handdata.calib.intrinsics --video calib_raw/intrinsic.mov      # → calib/intrinsics.json
```

**2) 손 모델** — 손을 보드 옆 책상에 쫙 펴서 올리고, 보드와 손이 함께 보이게 위에서 3~5초 (카메라 각도 조금씩 바꿔가며)
```bash
python -m handdata.calib.hand_model --video calib_raw/hand_flat.mov      # → calib/hand_model.json
# 비교용 자 방식
python -m handdata.calib.hand_model --method ruler --ruler-wrist-middle 0.088 \
    --video calib_raw/hand_flat.mov --out calib/hand_model_ruler.json
```
출력되는 wrist–middle MCP 길이를 자로 잰 값과 비교해서 sanity check. `calib/hand_model_check.jpg`로 검출 확인.

**3) 그리퍼 범위** — 손을 공중에 두고 엄지·검지를 최대로 벌렸다 붙였다 5~10회
```bash
python -m handdata.calib.gripper_range --video calib_raw/pinch.mov       # → calib/gripper_range.json
```

**4) base frame** — 보드를 로봇 기준 고정 위치에 두고 `board.board_in_base`에 보드 원점(좌상단 코너)의 base 기준
위치·자세 입력. 기본값(`rpy_deg: [180,0,0]`)은 책상에 눕힌 보드의 z(아래)를 base z(위)로 뒤집는 것.

**5) 수집**
```bash
# 오프라인 (권장): 녹화 → 데이터
python -m handdata.apps.offline --video data/raw/ep001.mov --out data/ep001 --preview
# 실시간: 카메라/스트림 → MuJoCo 시뮬 teleop + 기록 (r: 기록, c: 리셋, q: 종료)
python -m handdata.apps.live --camera 0 --sim
```

**6) 후처리** — 짧은 결측 보간 → 양방향 smoothing → IK feasibility
```bash
python -m handdata.apps.postprocess data/ep001                          # → episode_proc.npz
```

**7) 평가**
```bash
# 책상 위 손 GT (2D→3D 복원 오차만 분리 측정)
python -m handdata.apps.eval_board_gt --video eval/hand_table.mov --out results/pnp.json
# 손등 ArUco 마커 (공중 일관성)
python -m handdata.apps.eval_marker_gt --video eval/marker_hand.mov --marker-id 40 --marker-size 0.030
```

## Ablation 예시

검출은 한 번만 돌리고(`detections.npz` 캐시) lifting 설정만 바꿔 재처리:
```bash
python -m handdata.apps.offline --video data/raw/ep001.mov --out data/ep001 --reuse-detections \
    --set lifting.finger_method=ray_bone --name episode_raybone.npz
```

| 항목 | 설정 키 | 값 |
|---|---|---|
| lifting 방법 | `lifting.method` | `pnp` / `size_ratio` (레퍼런스 방식 baseline) |
| PnP 해법 | `lifting.pnp_method` | `ippe` / `sqpnp` / `iterative` |
| 손가락 복원 | `lifting.finger_method` | `umeyama` / `ray_bone` |
| 손 모델 | `paths.hand_model` | board 방식 / ruler 방식 json |
| 손 두께 보정 | `hand_model.plane_offset` | 0 ~ 0.015 m |

## 구조

```
handdata/
  core/      landmarks, geometry(SE3·palm frame·Umeyama), camera, board(ChArUco·광선-평면 교차),
             tracker(MediaPipe), lifting(PnP·손가락·baseline), filters, video
  calib/     make_board, intrinsics, hand_model, gripper_range
  robot/     retarget(손→EE·그리퍼), kinematics(MuJoCo 범용), ik(DLS)
  dataio/    episode (npz + json 저장/로드)
  apps/      quicktest, offline, live, postprocess, eval_board_gt, eval_marker_gt
  pipeline.py  프레임 단위 처리 (이미지와 분리 → live/offline/테스트 공용)
  viz.py       오버레이
configs/default.yaml   assets/demo_arm.xml   tests/
```

## 저장 포맷

`episode.npz` (프레임 T개): `t, valid, flags, ee_pos(T,3), ee_quat(T,4 xyzw), gripper(T,), pinch_dist,
reproj_px, T_base_ee, T_base_hand, T_cam_hand, T_cam_board (T,4,4), kp3d_base, kp3d_cam (T,21,3), uv (T,21,2)`
`episode_proc.npz`: 보간·smoothing된 `ee_pos, ee_quat, gripper` + IK `q, ik_ok, ik_pos_err`.
`meta.json`: 좌표계·단위 규약, 설정 스냅샷, 플래그 통계. 결측은 NaN.

flags (bitmask): 1 no_hand · 2 no_board · 4 pnp_fail · 8 high_reproj · 16 interpolated · 32 ik_fail · 64 side_mismatch

## 로봇 교체 (PiPER / SO-101 등)

`robot.mjcf`, `robot.joints`, `robot.ee_site`, `robot.home_q`, `robot.gripper_joints`만 바꾸면 됨
(MJCF는 mujoco_menagerie 등에서). EE site 축 규약이 다르면 `retarget.tool_axes_in_palm` / `extra_rpy_deg`로 맞춤.
MuJoCo world = 로봇 base로 가정.

## 촬영 체크리스트 (iPhone)

- 해상도·fps·렌즈(1x) 고정, **영상 안정화와 자동 렌즈 전환 끄기** (켜져 있으면 K가 변함)
- 카메라 설정 → 포맷 → "높은 호환성"(H.264), HDR 비디오 끄기 (OpenCV 호환)
- 캘리브레이션과 수집 영상의 방향(세로/가로)이 같아야 함 — 다르면 `check_frame`이 에러를 냄
- 수집 중 보드가 항상 일부라도 보이게 (ChArUco는 부분 가림 허용, 코너 6개 이상)

## 알려진 한계

- 손바닥 강체·평면 가정: 주먹 쥐면 MCP 아치가 생겨 오차 증가 → `eval_marker_gt`로 정량화
- 정면 근처에서 IPPE flip ambiguity: 이전 프레임 연속성 → MediaPipe 상대 깊이 법선 순으로 해결
  (합성 테스트에서 이전 프레임 정보 없이 200회 중 10회 오선택)
- 깊이 오차 ∝ 거리²: 손을 멀리 뻗을수록 나빠짐 (`eval_board_gt`의 거리 구간별 결과 참고)
- 물체를 쥐면 손가락·손바닥 가림 → 재투영 오차 플래그로 거르고 짧은 결측만 보간
