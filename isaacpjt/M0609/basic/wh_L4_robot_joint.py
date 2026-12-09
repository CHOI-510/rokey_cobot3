
from pathlib import Path

# ============================================================
# 1. 앱 시작
# ============================================================
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# ============================================================
# 2. Isaac 모듈 import
# ============================================================
import numpy as np
import omni.kit.commands

from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction

# ============================================================
# 파라미터 설정
# ============================================================

ROBOT_USD = (
    Path(__file__).resolve().parents[1]
    / "robot"
    / "m0609_rg2_d455.usd"
)

START_DEG = [45, 0, 90, 0, 90, 0]

ROTATION_DEG = 45.0
TOLERANCE_DEG = 1.0

GRIPPER_OPEN = 0.0
GRIPPER_CLOSE = 0.9

MOVE_FRAME = 100

# ============================================================
# World 생성
# ============================================================

world = World(stage_units_in_meters=1.0)

world.scene.add_default_ground_plane()

omni.kit.commands.execute(
    "SetLightingMenuModeCommand",
    lighting_mode="Default"
)

# ============================================================
# 로봇 불러오기
# ============================================================

add_reference_to_stage(
    usd_path=str(ROBOT_USD),
    prim_path="/World/m0609_rg2_d455"
)

robot = world.scene.add(
    SingleArticulation(
        prim_path="/World/m0609_rg2_d455",
        name="m0609"
    )
)

world.reset()

# ============================================================
# 관절 정보
# ============================================================

print("관절 개수:", robot.num_dof)

for index, name in enumerate(robot.dof_names):
    print(f"{index}: {name}")

arm = [
    robot.get_dof_index(f"joint_{i}")
    for i in range(1, 7)
]

finger = robot.get_dof_index("finger_joint")

# ============================================================
# 초기 자세
# ============================================================

start = np.zeros(robot.num_dof)

start[arm] = np.radians(START_DEG)
start[finger] = GRIPPER_OPEN

robot.set_joint_positions(start)

robot.apply_action(
    ArticulationAction(joint_positions=start)
)

# ============================================================
# 로봇 이동 함수
# ============================================================

def send_goal(goal_deg):

    target = start.copy()

    target[arm[0]] = np.radians(goal_deg)

    if goal_deg < 0:
        target[finger] = GRIPPER_CLOSE
    else:
        target[finger] = GRIPPER_OPEN

    robot.apply_action(
        ArticulationAction(joint_positions=target)
    )

    print(f"목표 각도: {goal_deg} deg")


# ============================================================
# 3. 메인 루프
# ============================================================

frame = 0

goal_deg = -ROTATION_DEG

while simulation_app.is_running():

    world.step(render=True)

    if not world.is_playing():
        continue

    frame += 1

    # 첫 번째 이동
    if frame == MOVE_FRAME:

        send_goal(goal_deg)

    # 반복 이동
    elif frame > MOVE_FRAME:

        q = robot.get_joint_positions()

        joint_1_deg = np.degrees(q[arm[0]])

        error = abs(joint_1_deg - goal_deg)

        # 목표 각도에 도착했는지 확인
        if error < TOLERANCE_DEG:

            print(f"{goal_deg} deg 도착")

            # 반대 방향으로 목표 변경
            goal_deg = -goal_deg

            # 새로운 이동 명령
            send_goal(goal_deg)

# ============================================================
# 4. 종료
# ============================================================

simulation_app.close()
