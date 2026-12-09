# Hand2Act

**RGB 카메라 1대로 맨손 동작을 추적해 로봇 action label(EE 6DoF + 그리퍼 1)을 만드는 시스템**

서울과학기술대학교 컴퓨터 비전 텀프로젝트 · 팀 수제(手製): 박민수, 정수환, 정제유

> 실험 데이터·영상과 개발 기록을 포함한 전체 개발 내역은 `full-dev` 브랜치에 있습니다.

---

## 1. 개요

로봇 학습 데이터에서 가장 부족한 것은 사람이 시연한 **행동(action) 라벨**입니다. 지금은 이런 라벨을 모으려면 VR 기기나 depth·IMU 센서가 필요합니다.
Hand2Act는 **일반 RGB 카메라 1대**만으로 손바닥의 3D 위치·자세(6DoF)와 그리퍼 개폐(1)를 복원합니다. 복원한 값으로 MuJoCo 시뮬레이션의 PiPER 로봇 양팔과 실제 PiPER 로봇을 실시간으로 조종합니다.

- 깊이(거리)는 depth 센서 없이 **실측 손 크기 + 손바닥 PnP**로 구합니다.
- RealSense D435i는 RGB 스트림만 제어에 씁니다. D435i의 depth는 실험 1에서 **비교 기준으로만** 기록합니다.

## 2. 파이프라인

```
RGB 1프레임 (RealSense D435i, 고정)
  │
  ├─ ① MediaPipe HandLandmarker ── 손 21개 2D 관절점 (+ 상대 깊이)
  │
  ├─ ② 손바닥 PnP ── 손목 + 손가락 뿌리 4개 = 5점 (실측 손 모델, mm)
  │     cv2.solvePnPGeneric(SOLVEPNP_IPPE) → 자세 후보 2개
  │     → 카메라 뒤 후보 제거
  │     → 후보 선택: ① 재투영 오차 → ② 이전 프레임 회전 → ③ MediaPipe 손바닥 법선
  │     → cv2.solvePnPRefineLM 으로 재투영 오차 최소화
  │
  ├─ ③ SteadyPalm (주먹 대응) ── 회전은 One Euro 필터로 부드럽게 → 위치 t만 다시 계산
  │                             → 5점이 맞지 않는 프레임은 제외
  │
  ├─ ④ 그리퍼 ── 네 손가락 굽힘 평균으로 주먹 판정 (주먹 = 닫힘)
  │
  └─ ⑤ 로봇 제어 ── 상대(clutch) 매핑 → DLS IK → MuJoCo PiPER 양팔 / 실제 PiPER (CAN)
```

### 사용한 주요 OpenCV 함수

| 단계 | 함수 | 위치 |
|---|---|---|
| ChArUco 보드 검출 | `cv2.aruco.CharucoDetector` | `handdata/core/board.py` |
| 보드 / 손바닥 자세 후보 (IPPE) | `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE)` | `core/board.py`, `core/lifting.py` |
| 자세 정밀화 (Levenberg–Marquardt) | `cv2.solvePnPRefineLM` | `core/board.py`, `core/lifting.py` |
| 재투영 오차 | `cv2.projectPoints` | `core/camera.py` |
| 픽셀 → 정규화 광선 | `cv2.undistortPoints` | `core/camera.py` |
| 회전 벡터 ↔ 회전 행렬 | `cv2.Rodrigues` | `core/geometry.py` |
| 카메라 내부 파라미터 보정 (웹캠 등) | `cv2.calibrateCamera` | `calib/intrinsics.py` |

D435i는 공장 보정값(K, 왜곡 계수)을 RealSense SDK에서 그대로 읽어 씁니다 (`core/camera.py`의 `intrinsics_from_realsense`).

### 손바닥 자세 후보 선택 (`core/lifting.py`의 `select_solution`)

손바닥 5점은 거의 한 평면에 있습니다. 그래서 IPPE는 기울기 크기는 같고 앞/뒤 방향만 반대인 **두 해**를 돌려줍니다.

1. **재투영 오차:** 큰 쪽 오차가 작은 쪽의 3배를 넘고, 차이가 1 px를 넘으면 오차가 작은 해를 고릅니다.
2. **시간 연속성:** 0.2초 안에 구한 이전 회전이 있으면, 그 회전과 각도 차이가 작은 해를 고릅니다. 이전 회전은 재투영 오차 6 px 이하인 프레임만 저장합니다.
3. **MediaPipe 법선:** 이전 회전이 없으면, MediaPipe 상대 깊이로 만든 손바닥 법선과 방향이 더 비슷한 해를 고릅니다.

### 주먹을 쥘 때 깊이가 튀는 문제 (`robot/palm_fist.py`의 `SteadyPalm`)

5점 PnP에서는 기울기와 거리가 묶여 있습니다. 주먹을 쥐면 손가락 마디가 서로 가려 관절점이 몇 px 틀리고, 그 오차가 깊이 방향 수 cm 튐으로 커집니다.

- 회전을 쿼터니언 One Euro 필터로 부드럽게 합니다. 차단 주파수는 편 손 1.0 Hz, 주먹 0.3 Hz입니다.
- 그 회전을 고정한 채 위치 t만 선형 최소제곱으로 다시 풉니다.
- 잔차가 손 길이의 15%를 넘는 프레임은 버립니다(최대 8프레임 연속).
- 로봇 쪽에서는 주먹을 쥔 동안 집게 방향을 고정합니다(`rot_lock_closed`).

## 3. 폴더 구조

```
Hand2Act/
├── README.md
├── requirements.txt
├── THIRD_PARTY_NOTICES.md        외부 코드 출처·라이선스
├── assets/
│   ├── hand_landmarker.task      MediaPipe 손 모델 (Apache-2.0)
│   ├── demo_arm.xml              6축 데모 팔 MJCF
│   └── piper/                    AgileX PiPER 양팔 MuJoCo 장면 + URDF/메시 (MIT)
├── configs/
│   ├── default.yaml              기본 설정 (손 모델, PnP, 필터, 그리퍼 …)
│   ├── mono_d415_demo.yaml       한 손 → 데모 팔
│   ├── mono_d415_piper.yaml      한 손 → PiPER (시뮬)
│   ├── mono_d415_piper_real.yaml 한 손 → 실제 PiPER
│   ├── bimanual_d415_piper.yaml  양손 → PiPER 양팔 (시뮬)
│   ├── bimanual_d435i_piper_real.yaml  양손 → 실제 PiPER 양팔 (최종 실험 설정)
│   └── charuco_A4_5x7_40mm*.txt  인쇄한 ChArUco 보드 사양
├── handdata/
│   ├── core/       손 검출(tracker), PnP lifting, 카메라 모델, ChArUco 보드, 필터, 기하 유틸,
│   │               RealSense RGB 입력, depth 기준 자세(평가 전용)
│   ├── calib/      ChArUco 보드 생성, 카메라 보정, 손 모델 측정, 그리퍼 범위
│   ├── robot/      손 → EE 매핑, 주먹 그리퍼·SteadyPalm, MuJoCo FK/IK, 실제 PiPER CAN 브리지
│   ├── apps/       실행 프로그램 (아래 4절)
│   ├── dataio/     에피소드 저장 (npz + json)
│   ├── pipeline.py 프레임 단위 처리
│   └── viz.py      화면 오버레이
├── scripts/
│   ├── download_model.sh         MediaPipe 모델 다시 받기 (이미 동봉됨)
│   └── piper_teleop.sh           실제 PiPER 실행 도우미 (check → dry → live)
└── tests/                        자동 테스트 (6절)
```

### 주요 실행 프로그램 (`handdata/apps/`)

| 파일 | 역할 |
|---|---|
| `bimanual_realsense.py` | **최종 시스템.** RGB 1대 → 양손 → PiPER 양팔 (시뮬 / 실제) |
| `mono_realsense.py` | 한 손 버전. 손 모델(자 방식) 생성, 녹화, 재생 |
| `robot_link.py`, `piper_check.py`, `piper_gripper.py` | 실제 PiPER 연결, 읽기 전용 점검, 그리퍼 보정 |
| `depth_compare.py` | **실험 1:** 녹화 세션의 RGB 추정 동작과 depth 기준 동작 비교 |
| `session_report.py` | 녹화 세션 자동 보고서 (영상, z 그래프) |
| `quicktest.py` | 웹캠만으로 손 6DoF 추출 확인 (근사 K) |
| `teleop.py` | 웹캠 → MuJoCo 상대 teleop (공용 시뮬 장면 `SimScene` 포함) |
| `offline.py`, `live.py`, `postprocess.py` | 영상/카메라 → 에피소드 기록 → 보간·smoothing·IK 검사 |
| `eval_board_gt.py`, `eval_marker_gt.py` | 책상 위 손 / 손등 마커로 lifting 정확도 평가 |
| `absolute_replay.py`, `compare_mono_methods.py` | 녹화 시연을 시뮬에서 절대 좌표로 재생, 그리퍼 방식 비교 |

## 4. 설치

Python 3.12를 권장합니다. 개발과 검증은 macOS(ARM)과 Linux에서 했습니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- `pyrealsense2`는 RealSense 카메라를 쓸 때만 필요합니다. 설치가 안 되는 환경이면 `requirements.txt`에서 그 줄을 지우고 설치해도 테스트와 웹캠 모드는 동작합니다.
- 실제 PiPER를 쓸 때만 `pip install piper_sdk==0.6.1`이 추가로 필요합니다 (Linux, CAN).
- macOS에서 MuJoCo 창을 띄우려면 `python` 대신 `mjpython`을 씁니다.

## 5. 실행

모든 명령은 압축을 푼 `Hand2Act/` 폴더에서 실행합니다.

### 5.1 카메라 없이: 자동 테스트

```bash
python -m pytest tests -q
```

### 5.2 웹캠만으로: 손 6DoF 추출 확인

```bash
python -m handdata.apps.quicktest --wrist-middle 0.09
```

- `--wrist-middle`: 자로 잰 손목(0번)–가운뎃손가락 뿌리(9번) 길이 [m]
- 시작 후 손을 편 채 1~2초 들고 있으면 손 모델이 만들어지고, 손바닥 좌표축과 EE 위치가 화면에 표시됩니다.
- 웹캠은 화각으로 만든 근사 K를 쓰므로 깊이의 절대값은 정확하지 않습니다 (`--hfov`로 조정).

### 5.3 RealSense RGB: 손 모델 만들기 → 양손 시뮬

```bash
# 1) 한 손 모드로 손 모델(hand_model.json) 생성 + 녹화
python -m handdata.apps.mono_realsense --serial <카메라_시리얼> --wrist-middle 0.09 --record

# 2) 양손 → PiPER 양팔 MuJoCo (물리 시뮬)
mjpython -m handdata.apps.bimanual_realsense --serial <카메라_시리얼> \
  --hand-model data/mono_d415/<세션>/hand_model.json --record
```

- 손을 편 채 15프레임 유지하면 `READY`가 되고, **Space**로 시작/정지합니다.
- 주먹 = 그리퍼 닫힘입니다. 손등이 카메라를 향하게 쥐세요.
- 그 밖의 키: `R` 리셋, `[` `]` 위치 배율, `,` `.` 손목 회전 배율, `Y` yaw만/전체 회전, `q` 종료.
- `--record-depth`를 추가하면 D435i depth를 평가용으로만 함께 저장합니다.

### 5.4 실제 PiPER 양팔 (Linux, CAN)

```bash
export H2A_WRIST_MIDDLE=0.09
scripts/piper_teleop.sh check     # 읽기 전용 점검 (명령 전송 없음)
scripts/piper_teleop.sh bi-dry    # 카메라 + 시뮬, 로봇은 읽기만
scripts/piper_teleop.sh bi-live   # 실제로 움직임 (yes 입력 → enable → 홈 자세 → Space)
```

- 설정은 `configs/bimanual_d435i_piper_real.yaml`입니다.
- 카메라–로봇 base 사이 보정은 하지 않습니다. 손이 움직인 양만큼 로봇이 움직이는 **상대(clutch) 매핑**이고, 위치 배율은 2.0입니다.
- 손목 회전은 yaw만 따라가고, 주먹을 쥔 동안에는 고정됩니다.
- 안전장치(`robot/piper_real.py`):
  - 관절 속도·가속도 제한, 작업공간 제한, 두 팔 간섭 검사
  - 한 프레임에 손이 20° 또는 3 cm 넘게 바뀌면 그 프레임을 버림
  - 피드백이 끊기면 정지, `E` 키 비상정지

### 5.5 실험 1: 손 크기 기반 깊이 vs D435i depth

`--record --record-depth`로 녹화한 세션에서 실행합니다.

```bash
python -m handdata.apps.depth_compare compare <녹화_세션_폴더> --video
```

- 기준 동작은 손목 + 손가락 뿌리 4개 주변 11×11 depth 중앙값에 손바닥 모델을 강체 정합해서 만듭니다 (`core/depth_reference.py`).
- depth는 피부 표면을 재므로 절대 정답이 아니라 비교 기준입니다.

## 6. 테스트 (`tests/`)

모든 테스트는 **합성 데이터나 가짜(echo) 드라이버**를 써서, 카메라와 실제 로봇 없이 돌아갑니다.

| 파일 | 테스트 수 | 확인하는 내용 |
|---|---|---|
| `test_core.py` | 11 | 손바닥 좌표계, Umeyama 정렬, 광선–평면 교점, 손 모델 크기, **PnP lifting 정확도(노이즈 유무)**, 손가락 복원, **IPPE 후보 선택(시간 연속성·법선)**, 손 크기 비율 baseline |
| `test_board_pipeline.py` | 7 | 렌더링한 ChArUco 보드의 자세 추정, **카메라 보정으로 K 복원**, 보드 방식 손 모델, 좌표 변환, 저장/로드, IK, 오프라인 처리 CLI |
| `test_quicktest.py` | 3 | 근사 K, 자 방식 손 모델 → 카메라 기준 EE, 웹캠 모드 헤드리스 실행 (실제 MediaPipe 사용) |
| `test_mono_realsense.py` | 17 | RealSense RGB 입력 규약(공장 K, 지원하지 않는 왜곡 모델 거부), 한 손 → IK → 녹화, 녹화 재생, 시작/정지 조건 |
| `test_bimanual.py` | 13 | 양손 좌우 매칭(라벨 뒤바뀜·한 손 사라짐), 거울 대칭 왼손 모델, 손별 팔 제어, 한 손을 놓치면 그 팔만 정지 |
| `test_palm_fist.py` | 5 | **주먹 그리퍼 판정**(네 손가락 모두 굽힘, 핀치·C자 손은 닫히지 않음), 손바닥 기준 자세, 시뮬 그리퍼 연동 |
| `test_piper_single.py` | 4 | PiPER 물리 장면에서 큐브 집기·쌓기, 시점 정렬, 리셋 |
| `test_piper_real.py` | 41 | **실제 PiPER 브리지 안전 규칙**: 속도·가속 제한, min-jerk 이동, dry 모드에서 명령 미전송, 시작 확인·이상 상태 거부, 비상정지, 종료 순서 |
| `test_robot_link.py` | 13 | 시뮬 앱 ↔ PiPER 연결: 두 팔 간섭 검사와 되돌림, 상태 표시, 실제 설정값 |
| `test_depth_compare.py` | 5 | **실험 1 도구**: depth–color 정렬, 불량 패치 제외, 기준 자세 복원, 알려진 깊이 배율 오차 측정 |
| `test_session_report.py` | 5 | 녹화 보고서 수치, depth 없는 보고서, 속도 제한, 화면 가장자리 정지 |
| `test_absolute_replay.py` | 5 | 절대 좌표 재생: 테이블·큐브 위치 복원, 결측 보간, 녹화 그리퍼로 잡기 시점 결정 |
| `test_camera_preview.py` | 3 | 카메라 미리보기 창이 녹화·키 입력을 막지 않음 |

`tests/synthetic.py`는 테스트용 가상 카메라, 손 모델, 관절점을 만드는 도우미입니다.

총 132개. 검증 결과 (Linux, Python 3.13, 2026-12-09): **128 passed, 3 skipped, 1 failed**
- skipped 3개는 녹화 세션 데이터가 필요한 재생 테스트입니다. 실험 데이터는 이 압축 파일에 넣지 않았습니다.
- failed 1개(`test_robot_link.py::test_one_arm_moving_into_the_other_is_rejected_but_far_moves_pass`)는 테스트 쪽 타이밍 문제입니다. 가짜 로봇 스레드가 테스트가 목표를 바꾸기 전에 먼저 명령을 보내서 생겨요. 원본 저장소에서 따로 실행해도 같고, 실행 순서에 따라 통과하기도 합니다.
- MediaPipe를 쓰는 Linux 환경에는 `libEGL`이 필요합니다 (예: `apt install libegl1`).

## 7. 결과 요약

| 항목 | 결과 | 비고 |
|---|---|---|
| 주먹 상태에서 한 프레임에 35 mm 넘게 튄 비율 | 3.27% → **0.34%** | SteadyPalm 적용 전후, 녹화 4세션 오프라인 (같은 데이터로 파라미터 조정) |
| 주먹 상태 깊이 방향 떨림 | 4.26 → **2.19 mm** | 라이브 세션 |

## 8. 한계

- **깊이 방향 오차가 가장 큽니다.** 카메라 1대(단안)라 깊이는 손 크기에서 간접적으로 구하기 때문입니다.
- **손 모델에 의존합니다.** 실측 손 크기가 틀리면 깊이가 같은 비율로 틀립니다. 실험에서는 자로 잰 손목–가운뎃손가락 뿌리 길이(0.09 m)로 만든 손 모델을 썼습니다. ChArUco 보드로 재는 방식은 `calib/hand_model.py`에 있습니다.
- 손바닥을 강체·평면으로 가정해서 주먹을 쥐면 오차가 커집니다. SteadyPalm으로 줄였지만, 손등이 카메라를 향하는 주먹을 전제로 합니다.
- 카메라 시야가 좁아 손이 화면 밖으로 나가면 추적이 끊기고 그 팔은 정지합니다.
- 실제 로봇 제어는 카메라–로봇 base 보정 없는 상대(clutch) 매핑입니다.

## 9. 외부 코드와 라이선스

- **MediaPipe HandLandmarker 모델** (`assets/hand_landmarker.task`): Google, Apache-2.0
- **advaithdasu/hand-control-robot** (MIT): One Euro 필터, DLS IK, MuJoCo FK, 데모 팔 MJCF를 가져와 수정했습니다. 자세한 내용은 `THIRD_PARTY_NOTICES.md`에 있습니다.
- **agilexrobotics/agx_arm_urdf** (MIT): PiPER URDF와 메시. `assets/piper/README.md`를 참고하세요.
