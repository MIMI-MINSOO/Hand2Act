# AgileX PiPER 양팔 MuJoCo 장면

`piper_dual.xml` — NERO 장면과 같은 베이스 위치·테이블·큐브·카메라에 로봇만 PiPER(6축 + AGX 그리퍼).
다시 생성: `python scripts/build_arm_scene.py --robot piper --preview` · 보기: `python scripts/view_nero.py --robot piper`

## 출처와 라이선스

| 파일 | 출처 | 라이선스 | 변경 |
|---|---|---|---|
| `agx_arm_urdf/meshes/*.stl`, `agx_arm_urdf/*.urdf`, `*.xacro` | [agilexrobotics/agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf) (commit `680fa92`) | MIT, `agx_arm_urdf/LICENSE` | 없음 |
| `piper_dual.xml` | 위 URDF에서 `scripts/build_arm_scene.py`로 생성 | 원본 MIT 고지 유지 | 양팔 배치, TCP site, 중력 보상, 위치 제어 게인, 그리퍼 equality, 테이블·큐브·카메라 추가 |
| `piper_preview.png` | `piper_dual.xml` 렌더 | | |

이 프로젝트는 AgileX와 제휴 관계가 아님.
