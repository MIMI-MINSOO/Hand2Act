# RGB 텔레옵 동작 vs depth 기준 동작 비교

RGB 한 대로 추정한 손(PnP) 동작과, 같은 순간 저장한 D415 depth로 만든 기준 동작을 비교해
**영상**(`comparison.mp4`)과 **수치**(`report.json`, `errors.csv`)를 만드는 방법입니다.

## 1. 준비

```sh
git clone https://github.com/MIMI-MINSOO/Hand2Act.git && cd Hand2Act
git switch feat/piper-teleop-depth-eval
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q
```

카메라와 RealSense SDK는 필요 없습니다. PiPER 모델은 `assets/piper`에 포함되어 있습니다.
Windows는 `.venv/bin/python` 대신 `.venv\Scripts\python`을 씁니다.

## 2. 데이터

| 구분 | 위치 | 내용 | 할 수 있는 것 |
|---|---|---|---|
| 수치 묶음 | `shared/depth_eval/<세션>/` (Git) | 자세·설정·손 주변 depth 조각. 사진 없음 | 오차 분석 전체, RGB 칸이 검은 영상 |
| 원본 세션 | 녹화한 사람에게 별도로 받아 `data/mono_d415/<세션>/`에 둠 | RGB PNG + raw depth PNG | RGB가 들어간 영상, depth 재추출 |

원본은 약 1 GB 이상이고 저장소가 공개라 Git에 올리지 않습니다.

## 3. 실행

```sh
# 수치 묶음으로 오차 분석 (RGB 칸이 검은 영상은 --video)
.venv/bin/python -m handdata.apps.depth_compare compare shared/depth_eval/<세션> --video

# 원본 세션으로 RGB 포함 영상 + 오차 분석 (처음 한 번 depth 추출, 몇 분)
.venv/bin/python -m handdata.apps.depth_compare compare data/mono_d415/<세션> --video
```

결과는 `results/depth_compare/compare_<시각>_*/`에 새로 만들어지고 기존 결과를 덮어쓰지 않습니다.

## 4. 영상 읽는 법

왼쪽: RGB(노랑 = RGB PnP, 파랑 = depth 기준의 손바닥 중심). 가운데: 라이브에서 **실제로 움직인** 로봇(`sim_qpos`).
오른쪽: 같은 제어 코드에 depth 기준 손을 넣었을 때의 로봇. 시작/정지, 주먹 hold, 리셋은 녹화 그대로 재생합니다.
depth 또는 RGB 자세가 없는 프레임은 `no depth/pose`로 표시되고 오른쪽 팔은 그 자리에 멈춥니다.

## 5. 기준(depth) 동작을 만드는 방법

1. raw depth를 `depth_info.json`의 `K`, `depth_scale_m`, `T_color_depth`(depth 점 → color 점)로 color에 정렬
2. 손목 + MCP 4개 픽셀 주변 11×11에서 depth 중앙값. 비었거나(유효 40% 미만) 경계에 걸치면(15~85% 폭 15 mm 초과) 제외
3. 손바닥 모델(`hand_model.json`)을 4점 이상에 강체 정합. 잔차 15 mm 초과 점은 제외
4. `palm_plane.json`을 적용해 기존 방식과 같은 EE 좌표로 변환

코드: `handdata/core/depth_reference.py`, `handdata/apps/depth_compare.py`.

## 6. 지표 (`report.json`)

| 항목 | 의미 |
|---|---|
| `relative_motion_error_mm` | **주 지표.** 구간 시작점 대비 손 이동량 차이(로봇 축 x 앞, y 왼쪽, z 위, `pos_scale` 적용) |
| `relative_motion_error_segment_mean_removed_mm` | 구간 평균을 뺀 차이. 시작 프레임 노이즈 영향을 줄인 값 |
| `motion_gain_est_over_ref` | 축별 이동량 비율. 1.1이면 RGB가 10% 크게 추정. 이동이 작은 축은 신뢰하지 않음 |
| `camera_frame_raw_difference_mm` | 카메라 좌표 절대 차이. 피부–관절 거리 등 상수 오차 포함 |
| `rotation_difference_deg` | 손바닥 자세 차이. 점 4~5개로 구해 depth 노이즈에 민감 |
| `robot_target_difference_accumulated_mm` | 두 로봇 목표의 차이. 재기준(re-anchor) 때마다 누적됨 |
| `reference_coverage_of_estimate` | RGB 유효 프레임 중 depth 기준도 있는 비율 |
| `reference_fit_residual_mm`, `depth_minus_color_ms` | 기준 자체의 품질(정합 잔차, RGB–depth 시간차) |

`errors.csv`는 프레임별 값(mm)입니다. 구간(`segment`)은 정지, 주먹 hold, 리셋, 0.4초 넘는 결측에서 끊깁니다.

## 7. 보고서에 넣을 것

- 세션 이름, 커밋, `common`/`segment_frames`, `reference_coverage_of_estimate`
- `relative_motion_error_mm`의 전체와 x/y/z별 RMSE·중앙값·p95·최대, `motion_gain_est_over_ref`
- 오차가 큰 구간 3개의 시각과 원인(손 기울기, 주먹, 화면 가장자리, depth 결측)을 영상에서 확인해 기록
- 기준 품질: 정합 잔차, RGB–depth 시간차
- 유효하지 않은 프레임 수. 빼고 평균만 쓰지 않습니다

## 8. 해석할 때 주의

- depth는 **피부 표면**이고 RGB PnP는 **관절 모델**입니다. 절대 차이의 상수 성분은 오차가 아닐 수 있어 상대 이동을 주 지표로 씁니다.
- 좌우·상하 위치는 양쪽이 **같은 MediaPipe 픽셀**을 씁니다. 픽셀 오차는 양쪽에 같이 들어가므로 이 비교로 드러나지 않습니다. 주로 깊이와 크기 배율을 검증합니다.
- D415 depth 자체의 정확도는 이 장비에서 따로 검증하지 않았습니다. "GT"보다 "depth 기준"으로 적어 주세요.
- 제어에는 depth를 쓰지 않았습니다. 저장만 했습니다.
- 카메라–실제 로봇 base 보정이 없으므로 로봇 축은 시뮬레이션 기준입니다.

## 9. 이후 실제 로봇과 비교할 때

로봇 로그에 호스트 monotonic 시각(ns), 관절각(rad), TCP 위치(m)를 저장하고 `frames.jsonl`의 `host_received_ns`와
같은 PC 시계로 맞춥니다. 시작점 대비 이동량으로 먼저 비교하고, 절대 위치 비교는 카메라–로봇 base 보정 후에 합니다.
실제 로봇 구동은 시뮬레이션, 한계값, 타임아웃, 비상정지 확인 후에만 합니다.

## 10. 새로 녹화하기

README의 PiPER 라이브 명령 끝에 `--record-depth`를 붙입니다. 손은 카메라에서 약 35 cm 이상 떨어뜨립니다. `q`로 종료하면 저장됩니다.
수치 묶음 만들기: `python -m handdata.apps.depth_compare bundle data/mono_d415/<세션> --out shared/depth_eval/<세션>`
(시리얼 번호와 개인 경로는 지워집니다.)

## 11. 이번 세션 결과

세션 `mono_20261130_190255_mggba0pp` (26 초, 777프레임, 큐브 하나 쌓기). 같은 명령으로 재현됩니다.
한 사람, 한 번의 짧은 녹화라 일반적인 성능 수치가 아닙니다.

| 항목 | 값 |
|---|---|
| RGB 유효 / depth 기준 있음 | 672 / 661 프레임 (98.4%) |
| 비교 구간 | 3개, 399프레임 |
| RGB–depth 시간차 | −0.34 ms |
| depth 정합 잔차 | 중앙값 7.6 mm, p95 13.7 mm |
| **상대 이동 오차** | RMSE **25.7 mm**, 중앙값 21.4, p95 47.0, 최대 60.7 |
| 축별 RMSE (앞 x / 왼쪽 y / 위 z) | 8.8 / 6.6 / **23.2 mm** |
| 구간 평균 제거 후 | RMSE 13.1 mm |
| 이동 비율 (x / y / z) | 0.90 / 1.07 / 0.97 |
| 자세 차이 | 중앙값 10.7°, p95 29.4° |
| 로봇 목표 차이(누적) | RMSE 29.1 mm, 최대 44.6 mm |

| 구간 | 손 | RMSE | 최대 (시각) |
|---|---|---|---|
| 12.06–15.25 s | 폄 | 8.8 mm | 20.4 mm (15.2 s) |
| 15.65–22.98 s | 주먹 | 25.9 mm | 39.7 mm (22.8 s) |
| 23.28–26.07 s | 폄 | 36.0 mm | 60.7 mm (26.1 s) |

- 차이는 주로 높이(z), 즉 카메라 깊이 방향에 있습니다.
- 카메라 깊이축 평균 차이(RGB − depth)는 편 손 +35 mm, 주먹 +12 mm로 손 모양에 따라 다릅니다.
  피부–관절 거리만으로 설명되지 않을 수 있으나 원인(손 크기 모델, 손 기울기, 주먹일 때 관절 표면 변화)은 아직 분리하지 않았습니다.
- 실제 동작에서는 빨간 큐브가 파란 큐브 위에 올라갔고(높이 0.825 m), 같은 순간 depth 기준 재생에서는 올라가지 않았습니다.
  조작자가 RGB 로봇 화면을 보고 맞춘 동작이므로 이것만으로 어느 쪽이 정확한지 판단할 수 없습니다.

분석할 거리: 주먹/편 손 전환에서의 깊이 편향, 마지막 구간(23–26 s)의 큰 오차, 손 크기 모델 배율.
