# AgileX NERO 양팔 MuJoCo 장면

`nero_dual.xml` — 양팔(`right_*`, `left_*`), 테이블, 큐브, 머리 카메라 `head`, `home` 키프레임.
다시 생성: `python scripts/build_arm_scene.py --robot nero --preview` · 보기: `python scripts/view_nero.py`

## 출처와 라이선스

| 파일 | 출처 | 라이선스 | 변경 |
|---|---|---|---|
| `agx_arm_urdf/meshes/*.stl`, `agx_arm_urdf/*.urdf`, `*.xacro` | [agilexrobotics/agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf) (commit `680fa92`) | MIT, `agx_arm_urdf/LICENSE` | 없음 |
| `nero_dual.xml` | 위 URDF에서 `scripts/build_arm_scene.py`로 생성 | 원본 MIT 고지 유지 | 양팔 배치, TCP site, 중력 보상, 위치 제어 게인, 그리퍼 equality, 테이블·큐브·카메라 추가 |
| `nero_preview.png` | `nero_dual.xml` 렌더 | | |

- 두 팔의 배치 숫자(`configs/nero_placement.json`)는 WeGo NERO Dual Arm CAD에 팔을 맞춰 얻은 값. **CAD 파일과 CAD에서 만든 메쉬는 포함하지 않음.**
- AgileX `agx_arm_sim`의 파일은 라이선스가 명시돼 있지 않아 포함하지 않음 (`scripts/build_wego_dual.py`는 각자 받은 사본으로만 동작하고 결과는 git에서 제외).
- 이 프로젝트는 AgileX, WeGo와 제휴 관계가 아님.
