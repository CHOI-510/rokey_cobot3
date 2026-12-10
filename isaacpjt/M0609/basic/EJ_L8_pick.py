"""[L8 연습 문제] L7 pick and place 를 IK 로 만들기

- 큐브 pick 위치 (0.45, 0.20), place 위치 (0.45, -0.25)
- 자세 4개(큐브 위, 집기, 놓을 위치 위, 내려놓기)를 직접 적지 않고 IK 로 계산한다
- Task, StepController, STEPS, 메인 루프는 L7 과 같다 (출력에 FK 로 구한 TCP 위치를 추가)

실행: isaac_python L8_pick_and_place_ik.py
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
from isaacsim.core.api.controllers import BaseController
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

# 파일 경로
M0609_DIR = Path(__file__).resolve().parents[1]                            # isaacpjt/M0609
ROBOT_USD = f"{M0609_DIR}/robot/m0609_rg2_d455.usd"                        # 장면에 넣을 로봇
URDF_PATH = f"{M0609_DIR}/robot/m0609_rg2.urdf"                            # IK 용
DESCRIPTION_PATH = f"{M0609_DIR}/descriptor/m0609_robot_description.yaml"  # IK 용

# 로봇 관절
ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
HOME_DEG = [0, 0, 90, 0, 90, 0]
TCP_FRAME = "gripper_center"  # IK 로 위치를 맞출 기준점: 그리퍼 손가락 사이

# 큐브
CUBE_SIZE = 0.0515                                # 큐브 한 변 (m)
PICK_XY = np.array([0.45, 0.20])                  # 큐브를 집을 위치 (x, y)
PLACE_XY = np.array([0.45, -0.25])                # 큐브를 놓을 위치 (x, y)
CUBE_POSITION = np.array([*PICK_XY, CUBE_SIZE / 2])  # 큐브 중심 (바닥 위, z = 0.02575)

# IK 목표 높이 (TCP z)
ABOVE_Z = 0.200   # 큐브 위 / 놓을 위치 위
GRASP_Z = 0.041   # 집기 / 내려놓기 (큐브 중심보다 조금 위를 손가락 사이로 잡는다)

# 접근 자세: 그리퍼가 바닥을 향하게 (roll 180, pitch 0, yaw 0)
TARGET_ORIENT = euler_angles_to_quat(np.radians([180, 0, 0]))

TOLERANCE_DEG = 1.0  # 팔 관절이 모두 목표와 이만큼 안으로 들어오면 "도착"
GRIPPER_FRAMES = 60  # 그리퍼 단계는 이만큼 기다린 뒤 다음 단계로


# ************************************************************
# ★ IK 영역: 목표 위치 4개 -> 팔 관절 자세 4개 (deg)
# ************************************************************
ik_solver = LulaKinematicsSolver(
    robot_description_path=DESCRIPTION_PATH,
    urdf_path=URDF_PATH,
)


def solve_ik(label, xy, z, warm_start_deg):
    """TCP 를 (x, y, z) 에 바닥 방향으로 놓는 팔 관절 6개 각도 (deg) 를 IK 로 구한다"""
    target = np.array([xy[0], xy[1], z])
    joints, success = ik_solver.compute_inverse_kinematics(
        TCP_FRAME,
        target,
        TARGET_ORIENT,
        warm_start=np.radians(warm_start_deg),  # 여기서 가까운 답을 찾는다
    )
    joints_deg = np.degrees(joints)
    print(f"IK | {label} | 목표 x {target[0]:.2f} y {target[1]:5.2f} z {target[2]:.3f} m"
          f" -> joint_1 ~ 6 {np.round(joints_deg).astype(int)} deg | 성공 {success}")
    return joints_deg, success


# 위 자세는 홈에서, 아래 자세는 바로 위 자세에서 출발해 찾는다 (이어지는 동작이 자연스럽게)
ABOVE_DEG, ok1 = solve_ik("큐브 위", PICK_XY, ABOVE_Z, HOME_DEG)
PICK_DEG, ok2 = solve_ik("집기", PICK_XY, GRASP_Z, ABOVE_DEG)
SIDE_ABOVE_DEG, ok3 = solve_ik("놓을 위치 위", PLACE_XY, ABOVE_Z, ABOVE_DEG)
SIDE_PICK_DEG, ok4 = solve_ik("내려놓기", PLACE_XY, GRASP_Z, SIDE_ABOVE_DEG)
IK_OK = ok1 and ok2 and ok3 and ok4

# 단계 목록: L7 과 같다. 값만 IK 결과
STEPS = [
    ("큐브 위로", "arm", ABOVE_DEG),
    ("내려가기", "arm", PICK_DEG),
    ("그리퍼 닫기", "gripper", "close"),
    ("들어 올리기", "arm", ABOVE_DEG),
    ("옆으로 옮기기", "arm", SIDE_ABOVE_DEG),
    ("내려놓기", "arm", SIDE_PICK_DEG),
    ("그리퍼 열기", "gripper", "open"),
    ("올라가기", "arm", SIDE_ABOVE_DEG),
]
if not IK_OK:
    print("IK 해 없음: 닿지 않는 위치나 자세가 있다. 팔은 홈 자세에 그대로 있는다")
    STEPS = []


# ------------------------------------------------------------
# (가) Task: L7 과 같다 (큐브 위치만 CUBE_POSITION)
# ------------------------------------------------------------
class PickEnvTask(BaseTask):
    """장면(바닥 + M0609 + RG2 그리퍼 + 큐브)을 만들고, 시작 자세를 맞추고, 관측값을 돌려준다"""

    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        scene.add_default_ground_plane()

        add_reference_to_stage(usd_path=ROBOT_USD, prim_path="/World/m0609_rg2_d455")

        gripper = ParallelGripper(
            end_effector_prim_path="/World/m0609_rg2_d455/gripper_body",
            joint_prim_names=["finger_joint"],
            joint_opened_positions=np.array([0.0]),
            joint_closed_positions=np.array([1.0]),
            use_mimic_joints=True,
        )
        self._robot = scene.add(
            SingleManipulator(
                prim_path="/World/m0609_rg2_d455",
                name="m0609",
                end_effector_prim_path="/World/m0609_rg2_d455/gripper_body",
                gripper=gripper,
            )
        )
        self._cube = scene.add(
            DynamicCuboid(
                prim_path="/World/Cube",
                name="cube",
                position=CUBE_POSITION,
                scale=np.array([CUBE_SIZE] * 3),
                size=1.0,
                color=np.array([0, 0, 1.0]),
            )
        )
        self._task_objects[self._robot.name] = self._robot
        self._task_objects[self._cube.name] = self._cube

    def post_reset(self):
        home = np.zeros(self._robot.num_dof)
        for name, angle in zip(ARM_JOINTS, np.radians(HOME_DEG)):
            home[self._robot.get_dof_index(name)] = angle
        self._robot.set_joint_positions(home)
        self._robot.gripper.set_joint_positions(self._robot.gripper.joint_opened_positions)

    def get_observations(self):
        return {
            self._robot.name: {"joint_positions": self._robot.get_joint_positions()},
            self._cube.name: {"position": self._cube.get_world_pose()[0]},
        }

    def get_params(self):
        return {
            "robot_name": {"value": self._robot.name},
            "cube_name": {"value": self._cube.name},
        }


# ------------------------------------------------------------
# (나) Controller: L7 과 같다 (STEPS 를 하나씩 진행하는 상태 머신)
# ------------------------------------------------------------
class StepController(BaseController):
    """STEPS 의 단계를 차례로 진행한다. 팔 단계는 관절 목표를, 그리퍼 단계는 그리퍼 명령을 돌려준다"""

    def __init__(self, name, gripper, arm_indices):
        super().__init__(name)
        self._gripper = gripper
        self._arm_indices = arm_indices
        self.reset()

    def reset(self):
        self.step = 0
        self._step_frames = 0

    def is_done(self):
        return self.step >= len(STEPS)

    def forward(self, current_arm):
        if self.is_done():
            return None
        name, kind, value = STEPS[self.step]
        self._step_frames += 1

        if kind == "arm":
            action = ArticulationAction(
                joint_positions=np.radians(value),
                joint_indices=self._arm_indices,
            )
            finished = np.max(np.abs(np.degrees(current_arm) - value)) < TOLERANCE_DEG
        else:
            action = self._gripper.forward(action=value)
            finished = self._step_frames >= GRIPPER_FRAMES

        if finished:
            self.step += 1
            self._step_frames = 0
        return action


# ------------------------------------------------------------
# (다) 등록과 준비: L7 과 같다
# ------------------------------------------------------------
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0)
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")
task = PickEnvTask(name="pick_env")
world.add_task(task)
world.reset()

params = task.get_params()
robot_name = params["robot_name"]["value"]
cube_name = params["cube_name"]["value"]
robot = world.scene.get_object(robot_name)
arm = [robot.get_dof_index(name) for name in ARM_JOINTS]
controller = StepController("step_controller", gripper=robot.gripper, arm_indices=arm)

# ============================================================
# 3. 메인 루프: L7 과 같다 (단계가 끝날 때 FK 로 TCP 위치를 출력)
# ============================================================
reset_needed = False
last_step = 0
while simulation_app.is_running():
    world.step(render=True)

    if world.is_stopped() and not reset_needed:
        reset_needed = True
    if world.is_playing():
        if reset_needed:
            world.reset()
            controller.reset()
            last_step = 0
            reset_needed = False
            print("reset 완료: 처음부터 다시 시작")

        observations = world.get_observations()
        current_arm = observations[robot_name]["joint_positions"][arm]
        action = controller.forward(current_arm)

        if action is not None:
            robot.apply_action(action)

        if controller.step != last_step:
            # 지금 관절값으로 FK -> 실제 TCP 위치 (IK 목표에 잘 왔는지 확인)
            tcp, _ = ik_solver.compute_forward_kinematics(TCP_FRAME, current_arm)
            print(
                f"시각 {world.current_time:5.2f} s | {STEPS[last_step][0]} 끝 "
                f"| TCP x {tcp[0]:.2f} y {tcp[1]:5.2f} z {tcp[2]:.3f} m"
                f" -> joint_1 ~ 6 {np.round(np.degrees(current_arm)).astype(int)} deg"
            )
            last_step = controller.step
            if controller.is_done():
                print("모든 단계 완료")

# ============================================================
# 4. 종료
# ============================================================
simulation_app.close()