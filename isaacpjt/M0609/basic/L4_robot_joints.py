"""[L4 연습 문제] 고개 젓는 로봇 (joint_1 좌우 45 deg 왕복 + 그리퍼 제어)

실행: isaac_python L4_robot_headshake.py
"""

from pathlib import Path

# ============================================================
# 1. 앱 시작 (Isaac 모듈보다 먼저)
# ============================================================
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# ============================================================
# 2. Isaac 모듈 import (앱을 켠 뒤에)
# ============================================================
import numpy as np
import omni.kit.commands
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction

ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2_d455.usd"

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")

# 로봇 USD 참조 및 Articulation 초기화
add_reference_to_stage(usd_path=str(ROBOT_USD), prim_path="/World/m0609_rg2_d455")
robot = world.scene.add(SingleArticulation(prim_path="/World/m0609_rg2_d455", name="m0609"))
world.reset()

# 관절 인덱스 확인
arm = [robot.get_dof_index(f"joint_{i}") for i in range(1, 7)]
finger = robot.get_dof_index("finger_joint")
j1_idx = arm[0]

# 홈 자세 설정 및 이동
home_arm_deg = np.array([45.0, 0.0, 90.0, 0.0, 90.0, 0.0])
GRIPPER_OPEN = 0.0    # 오른쪽(+45 deg)으로 갈 때
GRIPPER_CLOSE = 0.9   # 왼쪽(-45 deg)으로 갈 때

start = np.zeros(robot.num_dof)
start[arm] = np.radians(home_arm_deg)
start[finger] = GRIPPER_OPEN
robot.set_joint_positions(start)


# 목표 자세 프리셋 생성 함수
def make_action(j1_deg: float, gripper_rad: float) -> ArticulationAction:
    cmd = start.copy()
    arm_deg = home_arm_deg.copy()
    arm_deg[0] = j1_deg
    cmd[arm] = np.radians(arm_deg)
    cmd[finger] = gripper_rad
    return ArticulationAction(joint_positions=cmd)


# ============================================================
# 3. 메인 루프: 홈에서 출발해 좌우 45 deg 왕복
# ============================================================
START_DELAY_FRAME = 20   # 초기 안정화 후 출발할 프레임
TOL_DEG = 1.0            # 도착 판정 허용 오차 (deg)

# 상태: "WAIT_START" -> "TO_LEFT" -> "TO_RIGHT" 반복
state = "WAIT_START"
frame = 0

while simulation_app.is_running():
    world.step(render=True)
    frame += 1

    q = robot.get_joint_positions()
    j1_deg = float(np.degrees(q[j1_idx]))

    # 홈 자세에서 출발: 왼쪽(-45 deg)으로 이동하며 그리퍼 닫기
    if state == "WAIT_START" and frame >= START_DELAY_FRAME:
        robot.apply_action(make_action(j1_deg=-45.0, gripper_rad=GRIPPER_CLOSE))
        state = "TO_LEFT"
        print(f"[{frame} 프레임] 출발 -> 왼쪽(-45 deg), 그리퍼 닫기")

    # 왼쪽(-45 deg) 도착 확인 후 오른쪽(+45 deg, 그리퍼 열기)으로 출발
    elif state == "TO_LEFT" and abs(j1_deg - (-45.0)) <= TOL_DEG:
        print(f"[{frame} 프레임] 왼쪽(-45 deg) 도착! (현재 joint_1: {j1_deg:.2f} deg)")
        robot.apply_action(make_action(j1_deg=45.0, gripper_rad=GRIPPER_OPEN))
        state = "TO_RIGHT"
        print(f"[{frame} 프레임] 출발 -> 오른쪽(+45 deg), 그리퍼 열기")

    # 오른쪽(+45 deg) 도착 확인 후 왼쪽(-45 deg, 그리퍼 닫기)으로 출발
    elif state == "TO_RIGHT" and abs(j1_deg - 45.0) <= TOL_DEG:
        print(f"[{frame} 프레임] 오른쪽(+45 deg) 도착! (현재 joint_1: {j1_deg:.2f} deg)")
        robot.apply_action(make_action(j1_deg=-45.0, gripper_rad=GRIPPER_CLOSE))
        state = "TO_LEFT"
        print(f"[{frame} 프레임] 출발 -> 왼쪽(-45 deg), 그리퍼 닫기")

# ============================================================
# 4. 종료
# ============================================================
simulation_app.close()