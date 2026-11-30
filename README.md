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

## 카메라 1대 + 손바닥 템플릿 + PnP (mono)

고정 카메라 1대로 손 6DoF + 그리퍼를 뽑는 별도 경로. 기존 단안(ChArUco 기반)·스테레오 코드와 독립이며 비교용으로 함께 유지.
설정은 `configs/mono_palm.yaml` (`default.yaml` 상속), 내부 단위는 **mm**, 로봇/MuJoCo 출력만 **m**.

```
체커보드 여러 장 ─▶ K, dist            체커보드 1장 ─▶ T_cam_world
책상에 편 손 1장 ─▶ homography ─▶ hand_template.json (p0,5,9,13,17)
매 프레임: MediaPipe 21점 ─▶ 손바닥 5점 PnP ─▶ T_cam_hand ─▶ T_world_hand = inv(T_cam_world)·T_cam_hand
          ─▶ 필터 ─▶ T_base_EE = T_base_world·T_world_hand·T_hand_EE,  gripper 0~1
```

### 실행 순서 (Windows PowerShell, 저장소 루트)

0. `configs/mono_palm.yaml`의 `world_board.cols/rows/square_mm`을 인쇄한 체커보드에 맞게 수정 (cols·rows = **내부 코너** 수, 칸 크기는 자로 실측).
   이미 있는 ChArUco 보드를 쓰려면 `world_board.type: charuco`로 두고 `board:` 항목에 보드 사양을 적음.
1. **calibrate**
   ```powershell
   .\.venv\Scripts\python.exe -m handdata.calib.mono_intrinsics --images "calib_raw/mono/*.png"      # 또는 --video x.mp4 --stride 15
   .\.venv\Scripts\python.exe -m handdata.calib.mono_extrinsics --image calib_raw/mono_world.png     # 또는 --camera 0
   ```
   → `calib/mono_intrinsics.json`(+`_vis/`), `calib/mono_extrinsics.json`(+`_vis.png`)
2. **template** (1회): 체커보드 옆 같은 평면에 손을 쫙 펴서 촬영
   ```powershell
   .\.venv\Scripts\python.exe -m handdata.calib.palm_template --image calib_raw/hand_flat.png        # 또는 --camera 0
   ```
   → `calib/hand_template.json`. 출력되는 0→9 길이를 자로 재서 비교
3. **run**
   ```powershell
   .\.venv\Scripts\python.exe -m handdata.apps.mono_run --video data/raw/hand.mp4 --out data/mono/run1   # 오프라인
   .\.venv\Scripts\python.exe -m handdata.apps.mono_live --camera 0                                      # 실시간 (r 기록)
   ```
   → `mono_palm.npz`, `meta.json`, `overlay.mp4`, `series.png`
4. **replay**
   ```powershell
   .\.venv\Scripts\python.exe -m handdata.apps.mono_replay data/mono/run1 --loop
   ```
   mocap body를 움직임 (로봇 관절은 움직이지 않음). `--mjcf assets/nero/nero_dual.xml`로 장면 변경
5. **test**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_mono_palm.py tests/test_mono_calib.py -s     # -s: 오차 표 출력
   ```

설정 바꿔 비교: `--set mono.pnp.method=ippe mono.pnp.selection=track` / `mono.gripper.method=ratio2d` / `mono.ee.mode=relative` / `mono.smoothing.type=none`

### 실시간 teleop (MuJoCo PiPER / NERO, 보드 캘리브레이션 불필요)

```powershell
.\.venv\Scripts\python.exe -m handdata.apps.mono_teleop --view ego --wrist-middle-mm 90      # D435i
.\.venv\Scripts\python.exe -m handdata.apps.mono_teleop --source webcam --camera 0 --view front
```
- **상대 매핑**(손이 움직인 만큼만)이라 `T_cam_world`가 필요 없음. intrinsic은 연결된 D435i에서 직접 읽음(기기·해상도별 값).
  스테레오의 `stereo_extrinsics.json`은 카메라↔카메라 관계라 여기서는 쓸 수 없음
- '아래' 방향은 D435i IMU(실행할 때 카메라를 가만히 둘 것), '앞' 방향은 `--view ego|front` 또는 `f` 키(f → 손을 앞으로 15cm → f)
- 템플릿은 `calib/hand_template.json`이 없으면 시작할 때 즉석 생성. 길이가 틀리면 움직임 배율이 그만큼 틀어짐
- `t` 키로 `iterative` ↔ `ippe+track`을 실행 중에 바꿔 비교. 로봇 장면은 저장소에 포함, 출처·라이선스는 `assets/*/README.md`
- 로봇 선택: 기본 PiPER(`configs/piper_dual.yaml`), NERO는 `--robot-config configs/nero_dual.yaml`. 베이스 위치와 홈 손끝 위치는 같고,
  PiPER 홈은 그리퍼가 60° 아래를 향함 (수직은 이 높이에서 joint5 ±70° 때문에 불가)

### 저장 형식 `mono_palm.npz`

`action (T,8)` = [pos m(3), quat **wxyz**(4), gripper(1)], `t`, `valid`, `reproj_px`, `flags`, `choice`, `gripper_raw`,
`ee_pos`, `ee_quat`(**xyzw**, 기존 `postprocess`와 호환), `ee_quat_wxyz`, `T_cam_hand_mm`, `T_world_hand_mm`(필터 전),
`T_world_hand_smooth_mm`, `T_base_ee_mm`, `uv`. invalid 프레임의 EE·gripper는 NaN. 규약·설정·보정값은 `meta.json`.

### 임의로 정한 설계 (바꾸려면 설정/코드 위치)

| 항목 | 결정 |
|---|---|
| 월드 축 | 원점 = 화면 왼쪽 위에 가까운 바깥 내부코너, x = cols, y = rows, z = x×y(**책상 속**). 180° 순서 모호성은 화면 기준으로 고정하므로 카메라/보드를 크게 돌리면 원점이 바뀜 |
| 손 축 | 기존 `palm_frame`과 동일: 원점 0번, x = 0→9, z = 손바닥 쪽 법선, y = z×x |
| 코너 왜곡 보정 | homography에 쓰는 보드 코너도 keypoint와 똑같이 undistort |
| 템플릿 높이 | 기본은 순수 homography(z=0). 관절이 책상에서 약 10mm 떠 있어 템플릿이 커짐 (카메라 거리 620mm 합성 예: 92.0 → 93.7mm, 깊이도 같은 비율로 커짐). `template.plane_offset_mm: 10`으로 보정 |
| `iterative` | 이전 pose를 초기값으로. 이전 pose가 없거나 재투영이 한도를 넘으면 IPPE로 다시 시작 |
| `ransac` | 이상점 제거에만 사용하고 pose는 남은 점으로 IPPE (5점에서는 RANSAC pose 자체가 뒤집힌 해일 수 있음) |
| `selection: track` | 요청 외 추가. 재투영 + 등속 예측 + MediaPipe 법선을 누적해 후보 2개를 함께 추적 |
| 방법 B 깊이 | 손바닥 5점의 평균 카메라 z |
| relative | `T_hand`는 월드 기준 손 pose, 0 = 첫 유효 프레임(`c` 키로 재설정). 식 그대로라 `T_hand_EE`는 쓰지 않고, 손 자신의 축 기준 움직임이 EE 축 기준 움직임이 됨 |
| 필터 순서 | T_world_hand에 적용 후 EE 변환. One Euro 파라미터는 기존 `filter_live`(m 기준)를 공유 |
| invalid | 손 없음 / PnP 실패 / 재투영 > `max_reproj_px` / 깊이가 `depth_range_mm` 밖. 다음 프레임 초기값으로도 쓰지 않음 |
| handedness | `hand.input_mirrored: true` (라벨을 뒤집지 않음). mediapipe 1.2.3에서 실제 오른손 영상으로 확인. `side_mismatch`가 계속 뜨면 이 값을 바꿀 것 |

### 합성 데이터 결과 (f=900px, 거리 400~600mm, 손바닥 5점, `tests/test_mono_palm.py -s`)

단일 프레임(IPPE). 광축 = 깊이 방향 오차, 수직 = 화면 방향 오차, 중앙값 / p95

| 자세 | 노이즈 | 이전 pose | 광축 mm | 수직 mm | 회전 ° |
|---|---|---|---|---|---|
| 정면 | 1px | 없음 | 5.3 / 24.1 | 0.8 / 2.8 | 10.0 / 25.9 |
| 정면 | 1px | 있음 | 6.7 / 27.7 | 0.8 / 3.9 | 9.1 / 20.4 |
| 45° | 1px | 없음 | 3.0 / 44.3 | 0.8 / 6.3 | 1.4 / **86.6** |
| 45° | 1px | 있음 | 2.4 / 8.5 | 0.7 / 1.6 | 1.2 / 2.5 |
| 정면 | 2px | 있음 | 9.8 / 43.1 | 1.5 / 6.3 | 13.8 / 24.3 |
| 45° | 2px | 있음 | 4.9 / 17.1 | 1.3 / 3.3 | 2.3 / 4.9 |

노이즈 0px에서는 모든 경우 오차 0.00. 정면을 지나며 ±50° 기우는 연속 동작에서 20° 넘게 틀린 프레임 비율:

| 방법 | 0px | 1px | 2px |
|---|---|---|---|
| `iterative` (이전 pose 초기값) | 0% | 34.7% | 25.5% |
| `ippe` + `prev` | 0% | 54.0% | 42.2% |
| `ippe` + `auto` | 0% | 11.0% | 36.2% |
| `ippe` + `reproj` | 0% | 13.7% | 27.5% |
| `ippe` + `track` | 0% | 5.2% | 13.7% |
| `ippe` + `track` + MediaPipe 법선(모의) | 0% | **4.5%** | **10.0%** |

→ 정면 근처를 지나면 이전 pose만으로는 뒤집힌 해에 갇힐 수 있음. 손바닥을 카메라에 대해 20° 이상 기울여 쓰고 `method: ippe, selection: track` 권장
(기본값은 요청 사양인 `iterative`). 손바닥이 강체·평면이라는 가정, 실제 MediaPipe 편향은 이 표에 없음.

### 알려진 OpenCV 문제와 처리

- 회전이 정확히 180°(손바닥이 카메라 정면)면 `SOLVEPNP_IPPE` 후보가 깨짐 → 템플릿을 화면 방향에 맞춰 돌려 풂
- 큰 노이즈에서 카메라 뒤(z<0) 해 반환 → 평면 물체라 투영이 같은 앞쪽 pose로 변환
- Windows 한글 경로에서 `cv2.imread/imwrite` 실패 → `core/imageio.py` 사용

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
