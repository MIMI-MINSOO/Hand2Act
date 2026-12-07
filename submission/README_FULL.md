# Hand2Act 전체 제출 묶음 — RGB 손 추적 · MuJoCo · PiPER CAN

소스 기준: `feat/piper-teleop-depth-eval`의 `903fa54`(실제 PiPER 한 팔/양팔 제어 추가).
정확한 코드와 데이터 해시는 `MANIFEST.json`에 기록합니다. Python 3.12 권장.
압축을 푼 뒤 이 README와 `run_submission.py`가 있는 폴더에서 실행합니다.

## 1. 카메라/로봇 없이 바로 확인

macOS / Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-tracking.txt
.venv/bin/python run_submission.py --check
.venv/bin/python run_submission.py --headless
.venv/bin/python run_submission.py --mode track --headless
.venv/bin/python run_submission.py --mode robot-dry --headless
```

Windows PowerShell에서는 `py -3.12 -m venv .venv`로 만들고 `.venv\Scripts\python`을 사용합니다.
GUI를 보려면 `--headless`를 빼세요. **macOS GUI만 `.venv/bin/mjpython`**을 사용합니다.
기본 모드 `playback`은 모델과 저장된 상태만 읽으며 CAN/카메라에 연결하지 않습니다.
`track`과 무장치 `robot-dry`도 RealSense/PiPER SDK 없이 실행됩니다. MediaPipe 모델은 동봉했습니다.

| 모드 | 입력 → 처리 | 실행 조건 |
|---|---|---|
| 기본 `playback` | 최신 에피소드 `sim_qpos` → MuJoCo FK/화면 | 카메라·로봇 없음 |
| `track` | 동봉 RGB → MediaPipe → palm PnP → 그리퍼 → 양팔 IK/물리 시뮬 | 카메라·로봇 없음 |
| `robot-dry` | 동봉 RGB → 실제 제어 설정/브리지 → EchoPiper, 전송 0 | 카메라·로봇 없음 |
| `sim-live` | 실제 RGB 카메라 → 시뮬레이션 | 카메라 SDK + `--serial --control-frame` |
| `robot-check` | 실제 CAN 관절/상태 피드백 읽기 | Linux + PiPER SDK + 준비된 CAN |
| `robot-camera-dry` | 실제 RGB → IK/작업공간 검사, 실제 CAN은 읽기만 | Linux + 카메라/로봇 SDK |
| `robot-live` | 실제 RGB → IK/브리지 → 실제 한 팔/양팔 | Linux + GUI + 기존 yes/Space 절차 |

`--plan`은 위임할 명령만 출력하고 장치를 열지 않습니다.
`--arms right|left|both`로 실제 제어할 팔을 선택하며 기본은 both입니다.
`--speed`는 저장 상태 playback에만 적용됩니다. 새 결과는 `outputs/bi_*/`에 저장됩니다.

## 2. 최신 에피소드와 RGB 샘플

- `sample/latest/`: `bi_20261201_014847_lsmn8a3p`의 영상, 4,278프레임 궤적, 양손 모델, RGB intrinsic,
  timestamp/설정, 실제 로봇 목표·명령·피드백. **RGB PNG는 원격에 없으므로 최신 에피소드의 손 추적 재실행은 불가**합니다.
- 기본 playback은 `sim_qpos`를 표시합니다. 실제 로봇의 동작을 다시 명령하거나 IK/물리를 새로 계산하지 않습니다.
- `sample/rgb_demo/`: RGB가 공개된 `bi_20261130_225852_ew1qeiqi` 중 원본 인덱스 **700–819, 연속 120프레임**.
  RGB 원본 바이트는 그대로이고 NPZ는 같은 구간의 원래 값을 복사했습니다. depth 이미지는 제외했습니다.
  `selection.json`이 출처/구간을 명시하며 `session.json`은 전체 원본 녹화의 메타데이터입니다.
- `track`은 기존 시뮬 설정, `robot-dry`는 최신 실기 설정을 사용합니다. 샘플의 카메라 배치가 실기 녹화와 다르고
  원래 수동 pause/anchor를 재현하지 않으므로, 두 실행의 결과를 최신 실기 결과나 파지 성공률로 해석하지 않습니다.
- depth/IMU는 손 추정·실제 제어에 사용하지 않습니다. 상대 이동/clutch 매핑이며 실제 카메라–로봇 base extrinsic은 없습니다.

## 3. 실제 PiPER 실행 준비와 단계별 명령 (Linux SocketCAN)

```sh
.venv/bin/python -m pip install -r requirements-robot.txt
ip -br link show type can
ip -details link show can_slave
ip -details link show can_master
```

카메라는 D415/D435i RGB를 사용합니다. SDK serial을 직접 지정합니다(공개 메타데이터의 `D415`는 익명화 이름).
CAN 어댑터의 실제 팔 연결을 확인해 오른팔 `can_slave`, 왼팔 `can_master`, bitrate 1,000,000 / UP 상태로 준비합니다.
이름이 다르면 아래 `--can-right`, `--can-left`로 지정합니다. OS의 CAN 초기 설정/권한은 수신 PC에서 준비해야 합니다.
기존 문서의 Cashier `piper_set.sh`는 이 패키지의 실행 의존성이 아닙니다.

먼저 모델/작업공간/시간 제한이 통과한 시뮬과 무장치 dry 결과를 확인하고, 실제 팔의 비상정지를 준비한 뒤 진행합니다.
같은 CAN 버스에 관절 명령을 보내는 다른 프로그램은 종료합니다. 아래 명령은 패키징 검증 중 실행하지 않았습니다.

```sh
# 실제 팔 피드백 읽기만: 두 팔 상태, 드라이버 오류, 다른 명령, FK 차이 확인
.venv/bin/python run_submission.py --mode robot-check

# 실제 카메라 + 실제 팔 읽기만: 손 오른쪽/위/카메라 쪽 → 로봇 오른쪽/앞/위 확인
.venv/bin/python run_submission.py --mode robot-camera-dry --serial YOUR_SDK_SERIAL --hand-model /absolute/path/right_hand_model.json

# 같은 준비가 끝난 후의 실제 실행: 터미널 yes → enable/홈 이동 → READY에서 Space
.venv/bin/python run_submission.py --mode robot-live --serial YOUR_SDK_SERIAL --hand-model /absolute/path/right_hand_model.json
```

왼손 모델을 별도로 쓰면 `--hand-model-left /absolute/path/left_hand_model.json`을 추가합니다.
오른손 모델만 지정하면 원래 코드가 좌우 반전해 왼손 모델을 만듭니다.
모델을 생략하면 최신 에피소드 실험자의 동봉 모델을 사용하므로, 다른 사용자는 자기 모델을 지정해야 합니다.
한 팔만 제어하려면 `--arms right`(또는 left). `--robot-ready current`는 홈 이동 대신 현재 자세에서 시작합니다.
`robot-live --headless`와 녹화 replay의 live 전송은 차단됩니다. 확인 입력을 자동으로 제공하지 않습니다.

실기 설정 `configs/bimanual_d435i_piper_real.yaml`의 파일명은 D435i지만 최근 두 실제 에피소드의 카메라는 D415였습니다.
현재 설정: 위치 2배/좌우 추가 1.5배, yaw 회전·쥔 동안 회전 고정, 네 손가락으로 파지, 엄지 숨김 pause 꺼짐.
카메라 축, 83 mm 그리퍼 범위, 관절 한계, TCP 작업공간은 기존 실험 장비 값입니다. 수신 장비에서 dry로 확인해야 합니다.
두 팔 간 거리 검사는 원래 실기 설정대로 **꺼져 있습니다**(`pair_min_dist_m: 0`); 전체 링크 충돌 방지를 보장하지 않습니다.
Space 전체 시작/정지, 손을 화면 밖으로 빼면 해당 팔 hold, E 컨트롤러 정지, Q 종료.
정상 Q 종료는 휴식 이동 후 토크를 끄며, 오류/Ctrl+C 종료 처리는 터미널 안내를 따릅니다.

한 손 모델 생성/한 팔 경로는 원본 도우미도 포함했습니다:

```sh
export H2A_SERIAL=YOUR_SDK_SERIAL
export H2A_WRIST_MIDDLE=0.09  # 실제 측정한 wrist(0)–middle MCP(9), m로 교체
bash scripts/piper_teleop.sh dry
```

도우미의 `live`, `bi-live`, `grip-test`, `grip-zero`, `off`는 실제 하드웨어 동작을 수행합니다.
각 모드의 정확한 동작은 `scripts/piper_teleop.sh` 앞부분과 원본 실행 안내 `docs/ORIGINAL_README.md`에 있습니다.

## 4. 보고서와 테스트

```sh
# 새 녹화 결과의 수치 보고서; 세션에 RGB가 있으면 --no-video를 빼서 RGB|시뮬 영상도 생성
.venv/bin/python -m handdata.apps.session_report outputs/bi_REPLACE_WITH_SESSION --no-video

.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m pytest tests -q -rs
```

테스트는 fake/Echo 드라이버만 사용하며 실제 CAN에 연결하지 않습니다. 레거시 NERO/WeGo 모델과
전체 원본 녹화 fixture는 묶지 않아 관련 테스트는 skip될 수 있습니다. 무장치 `robot-dry`가 함께 들어 있어
동봉 RGB로 실제 브리지 경로를 별도로 검증할 수 있습니다.
최신 에피소드에는 depth가 없으며 생성 보고서의 RGB/depth 수치를 3D 정답으로 해석하지 않습니다.
실제 수신 PC의 실행 결과/skip 사유를 제출 결과에 함께 적으세요.

## 5. 제출 파일 구성과 출처

| 파일 | 역할 |
|---|---|
| `run_submission.py`, `run_sim.py` | 통합 실행 진입점 / 기존 시뮬 실행기 |
| `handdata/` | 기존 PnP·필터·IK·시뮬, 실제 `robot/piper_real.py`, 앱 연결 `apps/robot_link.py` |
| `configs/` | 원격 추적 설정 전체, 한 팔/양팔 실기 설정과 상속 체인 |
| `scripts/piper_teleop.sh` | 한 팔/양팔 check/dry/live, gripper 도우미 |
| `requirements*.txt` | 기본/추적/실제 로봇/테스트 의존성 분리 |
| `assets/piper/`, `assets/hand_landmarker.task` | MJCF/STL/URDF와 MediaPipe 모델, 라이선스 포함 |
| `sample/` | 최신 궤적/영상과 이전 RGB 실행 샘플 |
| `tests/`, `TESTED_ENVIRONMENT.json` | 원본 테스트와 확인한 환경·결과 |
| `MANIFEST.json`, `THIRD_PARTY_NOTICES.md`, `LICENSE_APACHE_2_0.txt` | commit/파일 해시 및 외부 고지 |
| `docs/` | 원본 README/프로젝트 가이드/스테레오·depth 설명 |

기본/추적 패키지 버전은 macOS ARM64의 새 Python 3.12 venv에서 확인했습니다.
SDK 0.6.1 import와 fake/Echo 제어 테스트도 확인하지만 이 제출 작업에서 실제 CAN/카메라/로봇은 실행하지 않습니다.
Linux/Windows 전체 설치·하드웨어 재현은 별도이며, OS CAN 설정이나 macOS ARM64 RealSense SDK 빌드 바이너리는 묶지 않습니다.
requirements는 직접 의존성 버전 고정이며 모든 OS의 전이 의존성 lock이나 오프라인 wheelhouse는 아닙니다.

저장소에서 다시 만들기: `.venv/bin/python scripts/build_submission.py` → 고유 이름 `dist/Hand2Act_submission_*.zip`.
수신자는 이 ZIP만 풀어 사용합니다. `.venv/`, 개인 `data/`·`results/`, CAN 어댑터 자동 재설정은 포함하지 않습니다.
