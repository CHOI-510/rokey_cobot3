
"""[L5 연습] Stop -> Play 해도 처음부터 다시"""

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

ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2_d455.usd"

HOME_DEG = [0, 0, 90, 0, 90, 0]
TOLERANCE_DEG = 1.0

world = World(stage_units_in_meters=1.0)

world.scene.add_default_ground_plane()

omni.kit.commands.execute(
    "SetLightingMenuModeCommand",
    lighting_mode="Default"
)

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

arm = [
    robot.get_dof_index(f"joint_{i}")
    for i in range(1, 7)
]

finger = robot.get_dof_index("finger_joint")

# 홈 자세 설정
home = np.zeros(robot.num_dof)

home[arm] = np.radians(HOME_DEG)

robot.set_joints_default_state(positions=home)
robot.set_joint_positions(home)


def send_goal(goal_deg):

    target = home.copy()

    target[arm[0]] = np.radians(goal_deg)
    target[finger] = 0.9 if goal_deg < 0 else 0.0

    robot.apply_action(
        ArticulationAction(joint_positions=target)
    )


goal_deg = -45.0

send_goal(goal_deg)

# ============================================================
# 3. 메인 루프
# ============================================================

# TODO 1: 초기화 플래그
reset_needed = False

while simulation_app.is_running():

    world.step(render=True)

    # TODO 2: Stop 감지
    if world.is_stopped() and not reset_needed:

        reset_needed = True

        print("Stop 감지: 다음 Play 때 reset 한다")

    if world.is_playing():

        # TODO 3: 다시 Play 하면 초기화
        if reset_needed:

            world.reset()

            goal_deg = -45.0

            send_goal(goal_deg)

            reset_needed = False

            print("reset 완료: 처음부터 다시 시작")

        # 현재 관절 각도 확인
        joint_1_deg = np.degrees(
            robot.get_joint_positions()[arm[0]]
        )

        # 목표 각도 도착 확인
        if abs(joint_1_deg - goal_deg) < TOLERANCE_DEG:

            print(
                f"시각 {world.current_time:5.2f} s | "
                f"joint_1 {joint_1_deg:6.1f} deg, "
                f"{goal_deg:.0f} deg 도착"
            )

            goal_deg = -goal_deg

            send_goal(goal_deg)

# ============================================================
# 4. 종료
# ============================================================

simulation_app.close()
