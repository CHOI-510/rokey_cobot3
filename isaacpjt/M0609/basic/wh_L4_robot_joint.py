from pathlib import Path

# ==================================================
# 1. Isaac Sim 실행
# ==================================================

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# ==================================================
# 2. 모듈 가져오기
# ==================================================

import numpy as np
import omni.kit.commands

from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction

# ==================================================
# 3. 파라미터 설정
# ==================================================

ROBOT_USD = (
    Path(__file__).resolve().parents[1]
    / "robot"
    / "m0609_rg2_d455.usd"
)

START_DEG = [45, 0, 90, 0, 90, 0]
TARGET_DEG = [-45, 0, 90, 0, 90, 0]

GRIPPER_OPEN = 0.0
GRIPPER_CLOSE = 0.9

MOVE_FRAME = 100
END_FRAME = 150

# ==================================================
# 4. World 생성
# ==================================================

world = World(stage_units_in_meters=1.0)

world.scene.add_default_ground_plane()

omni.kit.commands.execute(
    "SetLightingMenuModeCommand",
    lighting_mode="Default"
)

# ==================================================
# 5. 로봇 생성
# ==================================================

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

# ==================================================
# 6. 관절 정보 확인
# ==================================================

print("전체 관절 개수:", robot.num_dof)
print("관절 이름:", robot.dof_names)

arm = []

for i in range(1, 7):
    index = robot.get_dof_index(f"joint_{i}")
    arm.append(index)

finger = robot.get_dof_index("finger_joint")

# ==================================================
# 7. 초기 자세 설정
# ==================================================

start = np.zeros(robot.num_dof)

start[arm] = np.radians(START_DEG)
start[finger] = GRIPPER_OPEN

robot.set_joint_positions(start)

# 초기 자세를 모터 목표로도 설정
robot.apply_action(
    ArticulationAction(joint_positions=start)
)

# ==================================================
# 8. 목표 자세 설정
# ==================================================

target = start.copy()

target[arm] = np.radians(TARGET_DEG)
target[finger] = GRIPPER_CLOSE

# ==================================================
# 9. 메인 루프
# ==================================================

frame = 0

while simulation_app.is_running():

    world.step(render=True)

    if not world.is_playing():
        continue

    frame += 1

    # 100번째 프레임에 이동
    if frame == MOVE_FRAME:

        robot.apply_action(
            ArticulationAction(joint_positions=target)
        )

        print("이동 시작")

    # 현재 관절 위치 확인
    if MOVE_FRAME <= frame <= END_FRAME:

        q = robot.get_joint_positions()

        angle = np.degrees(q[arm[0]])

        print(
            f"Frame: {frame} | "
            f"Joint 1: {angle:.1f} deg | "
            f"Gripper: {q[finger]:.2f} rad"
        )

# ==================================================
# 10. 종료
# ==================================================

simulation_app.close()