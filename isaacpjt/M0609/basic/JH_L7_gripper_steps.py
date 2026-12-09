"""[L7 연습] 큐브를 집고 옆으로 옮겨 놓기"""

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
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction

ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2/m0609_rg2.usd"
HOME_DEG = [0, 0, 90, 0, 90, 0]

# URDF의 gripper_center가 정면 0.45 m, 각각 z=0.166 m / 0.026 m에 오는 자세
ABOVE_DEG = [-0.774, 12.311, 87.700, 0, 79.988, -0.774]
PICK_DEG = [-0.770, 19.210, 101.974, 0, 58.815, -0.770]
SIDE_DEG = -45.0
GRIP_OPEN = 0.0
GRIP_CLOSE = 0.9
CUBE_START = np.array([0.45, 0.0, 0.026])
side_rad = np.radians(SIDE_DEG)
place_xy = CUBE_START[0] * np.array([np.cos(side_rad), np.sin(side_rad)])

# ============================================================
# 3. 씬 초기화
# ============================================================
world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")

add_reference_to_stage(usd_path=str(ROBOT_USD), prim_path="/World/m0609_rg2")
robot = world.scene.add(SingleArticulation(prim_path="/World/m0609_rg2", name="m0609"))
cube = world.scene.add(
    DynamicCuboid(
        prim_path="/World/BlueCube",
        name="blue_cube",
        position=CUBE_START,
        size=0.0515,
        color=np.array([0.0, 0.0, 1.0]),
        mass=0.03,
    )
)
world.reset()

arm = [robot.get_dof_index(f"joint_{i}") for i in range(1, 7)]
finger = robot.get_dof_index("finger_joint")
controlled_joints = np.array([*arm, finger])

home = np.zeros(robot.num_dof)
home[arm] = np.radians(HOME_DEG)
robot.set_joints_default_state(positions=home)
robot.set_joint_positions(home)

# ============================================================
# 4. 단계별 목표 (이름, 팔 각도, 그리퍼 각도, 이동 시간, 유지 시간)
# ============================================================
side_above_deg = ABOVE_DEG.copy()
side_above_deg[0] += SIDE_DEG
side_pick_deg = PICK_DEG.copy()
side_pick_deg[0] += SIDE_DEG

steps = [
    ("큐브 위로", ABOVE_DEG, GRIP_OPEN, 0.70, 0.20),
    ("내려가기", PICK_DEG, GRIP_OPEN, 0.60, 0.25),
    ("그리퍼 닫기", PICK_DEG, GRIP_CLOSE, 0.70, 0.30),
    ("들어 올리기", ABOVE_DEG, GRIP_CLOSE, 0.80, 0.25),
    ("옆으로 돌기", side_above_deg, GRIP_CLOSE, 0.90, 0.25),
    ("내려놓기", side_pick_deg, GRIP_CLOSE, 0.70, 0.25),
    ("그리퍼 열기", side_pick_deg, GRIP_OPEN, 0.70, 0.30),
    ("올라가기", side_above_deg, GRIP_OPEN, 0.70, 0.25),
]

# ============================================================
# 5. 메인 루프
# ============================================================
reset_needed = False
step_index = 0
step_start_time = world.current_time
start_positions = home[controlled_joints]

while simulation_app.is_running():
    world.step(render=True)
    if world.is_stopped():
        reset_needed = True

    if world.is_playing():
        if reset_needed:
            world.reset()
            step_index = 0
            step_start_time = world.current_time
            start_positions = home[controlled_joints]
            reset_needed = False

        if step_index >= len(steps):
            continue

        label, arm_deg, gripper_rad, move_time, hold_time = steps[step_index]
        elapsed = world.current_time - step_start_time
        progress = np.clip(elapsed / move_time, 0.0, 1.0)
        # 각 단계 시작과 끝에서 속도가 부드럽게 줄어들도록 보간
        blend = progress * progress * (3.0 - 2.0 * progress)
        goal_positions = np.array([*np.radians(arm_deg), gripper_rad])
        target = start_positions + blend * (goal_positions - start_positions)
        robot.apply_action(
            ArticulationAction(joint_positions=target, joint_indices=controlled_joints)
        )

        if elapsed >= move_time + hold_time:
            cube_position, _ = cube.get_world_pose()
            x, y, z = cube_position
            gripper_position = robot.get_joint_positions()[finger]
            print(
                f"시각 {world.current_time:5.2f} s | {label} 끝 | "
                f"그리퍼 {gripper_position:.2f} rad | 큐브 x {x:5.2f} y {y:5.2f} z {z:.3f} m"
            )

            if label == "들어 올리기" and z < 0.10:
                print("큐브가 들어 올려지지 않았습니다. Stop 후 Play로 다시 시작하세요.")
                step_index = len(steps)
                continue

            step_index += 1
            step_start_time = world.current_time
            start_positions = goal_positions

            if step_index == len(steps):
                if np.linalg.norm(cube_position[:2] - place_xy) <= 0.03 and abs(z - CUBE_START[2]) <= 0.01:
                    print("모든 단계 완료")
                else:
                    print("모든 동작이 끝났지만 큐브가 목표 위치에 놓이지 않았습니다.")

# ============================================================
# 6. 종료
# ============================================================
simulation_app.close()
