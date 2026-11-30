# 실제 손 시연 → 시뮬 절대 좌표 재생

왼쪽은 실제 RGB 영상, 오른쪽은 MuJoCo PiPER 재생. RGB 손 위치(깊이는 책상·큐브 정합에만 사용), 1:1 크기, 집게 방향 고정, 손마다 쥐는 순간 1회 위치 보정.

| 폴더 | 결과 | 쥐기/놓기 시점 |
|---|---|---|
| `222841_palm_grasp` | 3개 쌓기 성공 | 자동(주먹 판정). 시점 ±6프레임 25조합 중 11번 성공 |
| `220806_v2_palm_grasp` | 회색을 파랑 위에 못 쌓음 | 영상 보고 수동 지정 |
| `220806_v2_palm_grasp_late6` | 3개 쌓기 성공 | 수동 시점을 몇 프레임 옮긴 조합 중 **성공한 것을 골라낸 예** (10조합 중 3번 성공) |

`trajectory.npz`: `frame`(원본 프레임, -1 = 시작 이동), `qpos`, `tcp_right`/`tcp_left`(위치 3, 회전행렬 9, 그리퍼 1=열림). 물리 시뮬 뒤의 실제 TCP 값.
재생 명령: `python -m handdata.apps.absolute_replay SESSION --auto right:2:1 --auto left:0:2 --out DIR`
