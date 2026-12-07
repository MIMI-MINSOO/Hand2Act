# Hand2Act 시뮬레이션 제출 묶음

Python 3.12 권장. 압축을 풀면 이 README와 `run_sim.py`가 있는 폴더가 실행 루트입니다.
실제 로봇 드라이버/CAN 명령은 포함하지 않습니다. 별도 실행 바이너리 대신 Python 실행 파일을 제공합니다.

## 1. 기본 실행: 최신 에피소드의 저장된 시뮬레이션 동작

macOS / Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_sim.py --check
.venv/bin/python run_sim.py --headless
# 화면으로 보기: macOS에서는 mjpython, Linux에서는 python
.venv/bin/mjpython run_sim.py
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_sim.py --check
.venv\Scripts\python run_sim.py
```

Linux GUI: `.venv/bin/python run_sim.py`. 창을 닫으면 종료합니다.
`--speed 2`로 두 배속, `--max-frames 120`으로 길이를 제한합니다.
헤드리스는 대기 없이 모든 프레임의 FK와 모델 호환성을 확인합니다.

기본 입력은 `sample/latest/`: Git `c09d6c9`의 최신 에피소드
`bi_20261201_014847_lsmn8a3p`(4,278프레임)입니다. 이 에피소드는 실제 PiPER 제어 기록도 있지만,
이 실행기는 **저장된 `sim_qpos`만 MuJoCo에서 표시**합니다. 손 추적/IK/물리 재계산이나 실제 로봇 동작을
재현하는 기능은 아닙니다. 원본 영상은 `sample/latest/motion.mp4`에 있습니다.

## 2. RGB → MediaPipe → palm PnP → 그리퍼 → IK → 물리 시뮬레이션

```sh
.venv/bin/python -m pip install -r requirements-tracking.txt
.venv/bin/python run_sim.py --mode track --headless
# macOS GUI
.venv/bin/mjpython run_sim.py --mode track
```

Windows/Linux GUI는 `python run_sim.py --mode track`을 사용합니다.
카메라와 RealSense SDK가 필요 없습니다. MediaPipe 모델과 Apache-2.0 라이선스를 동봉하므로
의존성을 설치한 뒤에는 모델 다운로드 없이 실행할 수 있습니다.

최신 에피소드는 RGB PNG가 공개되지 않아 재추적할 수 없습니다. 따라서 이 모드는 RGB가 공개된
`bi_20261130_225852_ew1qeiqi`의 **연속 120프레임(원본 인덱스 700–819)**을 사용합니다. `sample/rgb_demo/selection.json`에
출처/구간을 기록했습니다. RGB PNG는 다시 인코딩하지 않았고, NPZ는 해당 120프레임의 원래 값을 복사했습니다.
depth 이미지는 제외하고 `frames.jsonl`의 depth 참조도 제거했습니다. 보존된 `session.json` 요약은 전체 원본 녹화에 관한 값입니다.
새 추적 결과는 `outputs/bi_*/`에 저장되고 입력은 변경하지 않습니다.
현재 저장소의 시뮬레이션 설정을 사용하므로 원래 녹화의 시작/정지나 실제 로봇 결과와 같다는 보장은 없습니다.
샘플은 짧은 실행 확인용이며 쌓기 성공률 평가용이 아닙니다.

## 3. 선택: D415로 새 손 동작을 시뮬레이션에 입력

동작하는 `pyrealsense2`와 USB 데이터 케이블, 현재 고정 카메라의 `control_frame.json`이 별도로 필요합니다.
공개 샘플의 serial `D415`는 익명화 값이므로 장치 선택용으로 사용할 수 없습니다.

```sh
.venv/bin/mjpython run_sim.py --mode live --serial YOUR_SDK_SERIAL --control-frame /absolute/path/control_frame.json
```

Windows/Linux는 `python`을 사용합니다. macOS ARM64에서 원래 검증한 SDK는 별도 빌드한 librealsense 2.59.2입니다.
그 바이너리/설치 과정은 이 ZIP에 포함하지 않았으며, 이 모드는 제출 묶음의 무장치 검증 대상이 아닙니다.
샘플의 손 모델은 원래 실험자의 wrist(0)–middle MCP(9) 0.09 m 기준입니다. 다른 사용자는 자기 손 모델로
원래 `handdata.apps.bimanual_realsense` CLI를 실행해야 합니다. Space 시작/정지, R 리셋, Q 종료.
깊이와 IMU는 손 추정/제어에 사용하지 않습니다.

## 포함 파일과 범위

| 파일/폴더 | 역할 |
|---|---|
| `run_sim.py` | 단일 진입점: 저장 동작 재생 / RGB 재추적 / 선택적 live 입력 |
| `requirements*.txt`, `TESTED_ENVIRONMENT.json` | 직접 의존성 버전 고정과 실제 검증 환경(전이 의존성 전체 lock은 아님) |
| `handdata/` | 기존 추적, PnP, 필터, 그리퍼, IK, MuJoCo 코드 전체 |
| `configs/` | bimanual → mono PiPER → demo → default 상속 체인 |
| `assets/piper/` | MJCF와 모든 참조 STL/URDF 및 라이선스 |
| `assets/hand_landmarker.task`, `LICENSE_APACHE_2_0.txt` | RGB 재추적용 MediaPipe 모델과 라이선스 |
| `sample/latest/` | 최신 궤적·메타데이터·영상, RGB PNG 없음 |
| `sample/rgb_demo/` | 재추적용 RGB 120장, timestamp, 양손 모델, intrinsic, 보존된 원본 pose |
| `MANIFEST.json` | 출처 commit, 샘플 구간, 전체 파일 SHA-256 |
| `THIRD_PARTY_NOTICES.md` | 외부 코드/모델 고지 |

`sample/rgb_demo/control_frame.json`은 원래 세션에 저장된 고정 변환을 재생용으로 포장한 파일입니다.
새 보정 결과나 실제 로봇 base extrinsic이 아닙니다. 최신 세션의 `robot_real` 옵션은 실행하지 않습니다.
실제 로봇 코드, stereo, 정확도 검증, 새 하드웨어 환경의 설치 완료는 제출 범위에 포함하지 않습니다.

## 저장소에서 ZIP 다시 만들기

```sh
python scripts/build_sim_submission.py
```

`dist/`에 고유 이름의 ZIP을 만들며 기존 결과를 덮어쓰지 않습니다.
빌드 전에 공개 세션 두 개와 `assets/hand_landmarker.task`가 있어야 합니다. 모델이 없다면
`bash scripts/download_model.sh`로 받습니다. 모델 해시는 ZIP의 manifest에 기록됩니다.
형식/플랫폼에 관한 별도의 제출 규정이 있다면 이 Python 소스 묶음이 허용되는지 별도로 맞춰야 합니다.
