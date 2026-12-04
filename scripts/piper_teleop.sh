#!/usr/bin/env bash
# 실제 PiPER 손 teleop 도우미 (Linux, CAN). 순서: check → dry → live
#
#   scripts/piper_teleop.sh check          읽기 전용 점검, 두 팔 모두 (CAN 프레임을 보내지 않음)
#   scripts/piper_teleop.sh dry            한 손 → 오른팔: 카메라+시뮬, 로봇은 읽기만 (enable·명령 없음)
#   scripts/piper_teleop.sh live           한 손 → 오른팔 실제로 움직임 (yes → enable → 홈 자세 → READY 에서 Space)
#   scripts/piper_teleop.sh bi-dry         양손 → 양팔: 로봇은 읽기만 (손목 yaw 회전, 손이 화면에서 사라지면 그 팔 정지)
#   scripts/piper_teleop.sh bi-live        양손 → 양팔 실제로 움직임 (오른팔 can_slave, 왼팔 can_master)
#   scripts/piper_teleop.sh off            토크 끄기 (프로그램이 토크를 켠 채 끝났을 때만. 팔을 받친 뒤)
#   scripts/piper_teleop.sh grip-test      그리퍼만 천천히 닫았다 열어 실제 범위 측정 (H2A_CANS, 팔 관절은 꺼진 채)
#   scripts/piper_teleop.sh grip-zero CAN  그리퍼 0점: 끈 뒤 손으로 끝까지 닫고 Enter (예: grip-zero can_master)
#
# 환경 변수
#   H2A_WRIST_MIDDLE  손목(0)–가운뎃손가락 뿌리(9) 길이 m. dry/live 필수 (예: 0.09)
#   H2A_SERIAL        RealSense 시리얼 (없으면 연결된 D435I/D415 한 대를 자동 선택)
#   H2A_CAN           한 팔 모드의 CAN (기본 can_slave). check/off 는 H2A_CANS (기본 "can_slave can_master")
#   H2A_HAND_MODEL    양손 모드의 오른손 모델 JSON (기본: data/mono_d415 의 가장 최근 hand_model.json)
#   H2A_AXES          카메라→로봇 축. 화면에서 로봇 앞쪽이 위 "[-y, -x, -z]"(설정 기본, 이 책상 D435i)
#                     · 아래 "[y, x, -z]" · 오른쪽 "[x, -y, -z]" · 왼쪽 "[-x, y, -z]"
#   H2A_SPEED         손 추종 최대 관절 속도 deg/s (기본: 한 팔 20, 양팔 35)
#   H2A_SCALE         손 이동량 대비 로봇 이동 배율 teleop.pos_scale (기본: 한 팔 1.0, 양팔 2.0. 양팔은 실행 중 [ ])
#   H2A_READY         home(기본: 시뮬 홈 자세로 천천히 이동) | current(현재 자세에서 시작)
# 그 밖의 인자는 그대로 앱에 전달 (예: --record, --duration 60). --set 은 위 변수로 지정.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CFG=configs/mono_d415_piper_real.yaml
MODE="${1:-}"
shift || true
CAN="${H2A_CAN:-can_slave}"

usage() { sed -n '2,24p' "$0"; exit 2; }
CANS="${H2A_CANS:-can_slave can_master}"

pick_serial() {
  if [ -n "${H2A_SERIAL:-}" ]; then echo "$H2A_SERIAL"; return; fi
  "$PY" - <<'EOF'
import sys
import pyrealsense2 as rs
ok = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()
      if d.get_info(rs.camera_info.name).upper().endswith(("D435I", "D435", "D415"))]
if len(ok) != 1:
    sys.exit(f"D435i/D415 를 정확히 1대 찾지 못함 ({ok}). H2A_SERIAL 로 지정하세요")
print(ok[0])
EOF
}

run_bi() {    # $1 = dry|live, 나머지는 앱 인자
  local mode="$1"; shift
  local model="${H2A_HAND_MODEL:-$(ls -t data/mono_d415/*/hand_model.json 2>/dev/null | head -1)}"
  if [ -z "$model" ] || [ ! -f "$model" ]; then
    echo "손 모델 없음: 먼저 'scripts/piper_teleop.sh dry' 로 한 손 모델을 만들거나 H2A_HAND_MODEL 지정"; exit 2
  fi
  local serial; serial="$(pick_serial)"
  local sets=()
  if [ -n "${H2A_AXES:-}" ]; then sets+=("teleop.cam_axes_in_base=${H2A_AXES}"); fi
  if [ -n "${H2A_SPEED:-}" ]; then sets+=("robot_real.max_joint_speed_dps=${H2A_SPEED}"); fi
  if [ -n "${H2A_SCALE:-}" ]; then sets+=("teleop.pos_scale=${H2A_SCALE}"); fi
  local args=(--config configs/bimanual_d435i_piper_real.yaml --serial "$serial" --hand-model "$model"
              --robot "$mode" --robot-ready "${H2A_READY:-home}")
  if [ "${#sets[@]}" -gt 0 ]; then args+=(--set "${sets[@]}"); fi
  echo "camera $serial · 오른팔 can_slave · 왼팔 can_master · mode $mode · hand model $model"
  exec "$PY" -m handdata.apps.bimanual_realsense "${args[@]}" "$@"
}

run_app() {   # $1 = dry|live, 나머지는 앱 인자
  local mode="$1"; shift
  if [ -z "${H2A_WRIST_MIDDLE:-}" ]; then
    echo "H2A_WRIST_MIDDLE=0.09 처럼 조작하는 사람의 손목~가운뎃손가락 뿌리 길이(m)를 지정하세요"; exit 2
  fi
  local serial; serial="$(pick_serial)"
  local sets=()
  if [ -n "${H2A_AXES:-}" ]; then sets+=("teleop.cam_axes_in_base=${H2A_AXES}"); fi
  if [ -n "${H2A_SPEED:-}" ]; then sets+=("robot_real.max_joint_speed_dps=${H2A_SPEED}"); fi
  if [ -n "${H2A_SCALE:-}" ]; then sets+=("teleop.pos_scale=${H2A_SCALE}"); fi
  local args=(--config "$CFG" --serial "$serial" --wrist-middle "$H2A_WRIST_MIDDLE" --method palm-fist
              --sim --robot "$mode" --robot-can "$CAN" --robot-ready "${H2A_READY:-home}")
  if [ "${#sets[@]}" -gt 0 ]; then args+=(--set "${sets[@]}"); fi
  echo "camera $serial · CAN $CAN · mode $mode · axes ${H2A_AXES:-config} · speed ${H2A_SPEED:-config}"
  exec "$PY" -m handdata.apps.mono_realsense "${args[@]}" "$@"
}

case "$MODE" in
  check)
    for c in $CANS; do echo "=================== $c"; "$PY" -m handdata.apps.piper_check --can "$c" "$@"; done ;;
  dry)     run_app dry "$@" ;;
  live)    run_app live --record "$@" ;;
  bi-dry)  run_bi dry "$@" ;;
  bi-live) run_bi live --record "$@" ;;
  off)
    for c in $CANS; do
      "$PY" -c '
import sys, time
from piper_sdk import C_PiperInterface_V2
can = sys.argv[1]
print(f"[{can}] 팔을 손으로 받친 뒤 Enter → 토크 끔 (팔이 떨어질 수 있음). 건너뛰기: Ctrl+C", flush=True)
try:
    input()
except (KeyboardInterrupt, EOFError):
    sys.exit(f"[{can}] 건너뜀")
p = C_PiperInterface_V2(can)
p.ConnectPort()
time.sleep(0.3)
p.DisableArm(7)
time.sleep(0.5)
print(f"[{can}] 토크 끔")
' "$c" || true
    done ;;
  grip-test)
    for c in $CANS; do "$PY" -m handdata.apps.piper_gripper test --can "$c" "$@" || true; done ;;
  grip-zero)
    if [ -z "${1:-}" ]; then echo "어느 팔? 예: scripts/piper_teleop.sh grip-zero can_master"; exit 2; fi
    exec "$PY" -m handdata.apps.piper_gripper zero --can "$1" ;;
  *) usage ;;
esac
