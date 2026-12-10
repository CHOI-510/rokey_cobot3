"""[L8 연습] IK 로 L7 Pick and Place 구현:
- Pick 위치: (0.45, 0.20)
- Place 위치: (0.45, -0.25)
- 목표 위치와 자세로 IK 를 계산해 팔 관절 각도를 구한다.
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
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

# 파일 경로
M0609_DIR = Path(__file__).resolve().parents[1]
ROBOT_USD = f"{M0609_DIR}/robot/m0609_rg2_d455.usd"
URDF_PATH = f"{M0609_DIR}/robot/m0609_rg2.urdf"
DESCRIPTION_PATH = f"{M0609_DIR}/descriptor/m0609_robot_description.yaml"

# 로봇 관절 및 TCP
ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
GRIPPER_JOINTS = ["gripper_finger1_joint"]  # USD 관절명에 맞게 필요시 확인/수정
HOME_DEG = [0, 0, 90, 0, 90, 0]
TCP_FRAME = "gripper_center"

# Pick & Place 좌표 및 높이 설정 (필요시 L7 큐브 크기/높이에 맞게 조정)
PICK_XY = (0.45, 0.20)
PLACE_XY = (0.45, -0.25)

CUBE_SIZE = 0.05       # 큐브 한 변 길이 (m) -> 바닥 위 놓일 때 중심 z ≈ 0.025 m
GRASP_Z = 0.030        # 파지/내려놓기 목표 z (m)
LIFT_Z = 0.175         # 들어 올리기 / 옆으로 이동 시 z (m)

# 위에서 수직으로 내려다보는 접근 자세 (roll=180, pitch=0, yaw=0)
ROLL_DEG = 180
PITCH_DEG = 0
YAW_DEG = 0
APPROACH_ORIENT = euler_angles_to_quat(np.radians([ROLL_DEG, PITCH_DEG, YAW_DEG]))

# 그리퍼 열림/닫힘 목표값 (rad)
GRIPPER_OPEN = 0.00
GRIPPER_CLOSE = 0.65


# ============================================================
# 3. L7 스타일 Task / StepController / STEPS 정의
# ============================================================
class PickPlaceTask:
    def __init__(self, pick_xy=PICK_XY, place_xy=PLACE_XY, cube_size=CUBE_SIZE):
        self.pick_xy = pick_xy
        self.place_xy = place_xy
        self.cube_size = cube_size
        self.cube = None
        self.place_marker = None

    def setup_scene(self, world: World):
        add_reference_to_stage(usd_path=ROBOT_USD, prim_path="/World/m0609_rg2_d455")
        robot = world.scene.add(
            SingleArticulation(prim_path="/World/m0609_rg2_d455", name="m0609")
        )

        self.cube = world.scene.add(
            DynamicCuboid(
                prim_path="/World/Cube",
                name="cube",
                position=np.array([self.pick_xy[0], self.pick_xy[1], self.cube_size / 2.0]),
                scale=np.array([self.cube_size] * 3),
                size=1.0,
                color=np.array([0.0, 0.2, 1.0]),
            )
        )

        self.place_marker = world.scene.add(
            VisualCuboid(
                prim_path="/World/PlaceMarker",
                name="place_marker",
                position=np.array([self.place_xy[0], self.place_xy[1], 0.002]),
                scale=np.array([self.cube_size, self.cube_size, 0.004]),
                size=1.0,
                color=np.array([1.0, 0.2, 0.2]),
            )
        )
        return robot

    def reset(self):
        if self.cube is not None:
            self.cube.set_world_pose(
                position=np.array([self.pick_xy[0], self.pick_xy[1], self.cube_size / 2.0]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
            )
            self.cube.set_linear_velocity(np.zeros(3))
            self.cube.set_angular_velocity(np.zeros(3))


def build_ik_waypoints(ik_solver: LulaKinematicsSolver, warm_start_rad: np.ndarray):
    """목표 위치와 자세로부터 IK 관절 각도(rad)를 계산한다."""
    px, py = PICK_XY
    lx, ly = PLACE_XY

    # Pick & Place 주요 웨이포인트 (자세 4개를 직접 쓰지 않고 IK로 산출)
    waypoints = {
        "above_pick": np.array([px, py, LIFT_Z]),
        "at_pick": np.array([px, py, GRASP_Z]),
        "above_place": np.array([lx, ly, LIFT_Z]),
        "at_place": np.array([lx, ly, GRASP_Z]),
    }

    ik_joints = {}
    seed = warm_start_rad.copy()
    for name, pos in waypoints.items():
        q_sol, success = ik_solver.compute_inverse_kinematics(
            TCP_FRAME,
            pos,
            APPROACH_ORIENT,
            warm_start=seed,
        )
        if not success:
            raise RuntimeError(f"IK 실패: '{name}' 목표 위치 {pos} 에 도달할 해를 찾지 못했습니다.")
        ik_joints[name] = q_sol
        seed = q_sol  # 연속적인 자세 유지를 위해 이전 해를 다음 warm_start로 활용

    return ik_joints


STEPS = [
    {"name": "큐브 위로", "target_key": "above_pick", "gripper": GRIPPER_OPEN, "hold_sec": 0.30},
    {"name": "내려가기", "target_key": "at_pick", "gripper": GRIPPER_OPEN, "hold_sec": 0.30},
    {"name": "그리퍼 닫기", "target_key": "at_pick", "gripper": GRIPPER_CLOSE, "hold_sec": 0.90},
    {"name": "들어 올리기", "target_key": "above_pick", "gripper": GRIPPER_CLOSE, "hold_sec": 0.35},
    {"name": "옆으로 옮기기", "target_key": "above_place", "gripper": GRIPPER_CLOSE, "hold_sec": 0.45},
    {"name": "내려놓기", "target_key": "at_place", "gripper": GRIPPER_CLOSE, "hold_sec": 0.30},
    {"name": "그리퍼 열기", "target_key": "at_place", "gripper": GRIPPER_OPEN, "hold_sec": 0.90},
    {"name": "올라가기", "target_key": "above_place", "gripper": GRIPPER_OPEN, "hold_sec": 0.35},
]


class StepController:
    def __init__(self, steps, ik_joints, dt=1.0 / 60.0):
        self.steps = steps
        self.ik_joints = ik_joints
        self.dt = dt
        self.step_idx = 0
        self.elapsed = 0.0
        self.total_elapsed = 0.0
        self.done = False

    def reset(self):
        self.step_idx = 0
        self.elapsed = 0.0
        self.total_elapsed = 0.0
        self.done = False

    @property
    def current_step(self):
        if self.done:
            return None
        return self.steps[self.step_idx]

    def update(self, dt=None):
        step_dt = self.dt if dt is None else dt
        if self.done:
            return False

        self.elapsed += step_dt
        self.total_elapsed += step_dt

        cur = self.steps[self.step_idx]
        if self.elapsed >= cur["hold_sec"]:
            self.elapsed = 0.0
            self.step_idx += 1
            if self.step_idx >= len(self.steps):
                self.done = True
            return True  # 현재 단계 완료 이벤트
        return False

    def get_action(self, arm_indices, gripper_indices, num_dof):
        joint_pos = np.zeros(num_dof)
        if self.done:
            joint_pos[arm_indices] = self.ik_joints["above_place"]
            if len(gripper_indices) > 0:
                joint_pos[gripper_indices] = GRIPPER_OPEN
            return ArticulationAction(joint_positions=joint_pos)

        cur = self.steps[self.step_idx]
        joint_pos[arm_indices] = self.ik_joints[cur["target_key"]]
        if len(gripper_indices) > 0:
            joint_pos[gripper_indices] = cur["gripper"]
        return ArticulationAction(joint_positions=joint_pos)


# ============================================================
# 4. 장면 초기화 및 IK 계산
# ============================================================
world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")

task = PickPlaceTask(pick_xy=PICK_XY, place_xy=PLACE_XY, cube_size=CUBE_SIZE)
robot = task.setup_scene(world)
world.reset()
for i, name in enumerate(robot.dof_names):
    print(f"DOF {i}: {name}")
    
arm = [robot.get_dof_index(name) for name in ARM_JOINTS]
gripper = [
    robot.get_dof_index(name)
    for name in GRIPPER_JOINTS
    if name in robot.dof_names
]

ik_solver = LulaKinematicsSolver(
    robot_description_path=DESCRIPTION_PATH,
    urdf_path=URDF_PATH,
)

home_rad = np.radians(HOME_DEG)
ik_joints = build_ik_waypoints(ik_solver, home_rad)

home_full = np.zeros(robot.num_dof)
home_full[arm] = home_rad
robot.set_joint_positions(home_full)

dt = 1.0 / 60.0
controller = StepController(STEPS, ik_joints, dt=dt)

# ============================================================
# 5. 메인 루프 (L7 스타일 진행 및 완료/리셋)
# ============================================================
finished_printed = False
post_done_time = 0.0
RESET_DELAY = 1.5

while simulation_app.is_running():
    world.step(render=True)

    action = controller.get_action(arm, gripper, robot.num_dof)
    robot.apply_action(action)

    step_finished = controller.update(dt=dt)
    cube_pos, _ = task.cube.get_world_pose()
    grip_val = float(robot.get_joint_positions()[gripper[0]]) if len(gripper) > 0 else 0.0

    if step_finished:
        finished_step = STEPS[controller.step_idx - 1]
        print(
            f"시각 {controller.total_elapsed:4.2f} s | {finished_step['name']} 끝"
            f" | 그리퍼 {grip_val:4.2f} rad"
            f" | 큐브 x {cube_pos[0]:5.2f} y {cube_pos[1]:5.2f} z {cube_pos[2]:5.3f} m"
        )

    if controller.done:
        if not finished_printed:
            print("모든 단계 완료")
            finished_printed = True

        post_done_time += dt
        if post_done_time >= RESET_DELAY:
            task.reset()
            robot.set_joint_positions(home_full)
            controller.reset()
            finished_printed = False
            post_done_time = 0.0
            print("reset 완료: 처음부터 다시 시작")

# ============================================================
# 6. 종료
# ============================================================
simulation_app.close()