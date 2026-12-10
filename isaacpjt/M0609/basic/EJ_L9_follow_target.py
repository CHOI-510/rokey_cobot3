"""[L9 심화 미션] 타겟 따라가기

뷰포트에서 빨간 타겟을 끌고 돌리면 로봇 그리퍼(TCP)가 따라간다.
L5 (메인 루프) + L6 (Task / Controller) + L7 (그리퍼) + L8 (IK) 를 합쳤다.

- Task      : 바닥, M0609 + RG2 (그리퍼 열림), 빨간 타겟 (VisualCuboid, 한 변 4 cm)
              타겟 시작 = 홈 자세의 TCP 위치, 그리퍼가 아래를 향하는 자세
- Controller: 매 프레임 타겟 위치·자세로 IK -> 팔 관절 6개 명령
              IK 는 지금 자세 근처에서 풀고, 팔 형태(홈 자세처럼 joint_3, joint_5 > 0)가 뒤집힌 답은 버린다
              쓸 답이 없으면 마지막 명령을 그대로 보낸다 (그 자리에서 기다림)
- 메인 루프 : Stop -> Play 하면 처음부터, 따라감 / 기다림이 바뀔 때 한 줄 출력

실행: isaac_python L9_follow_target.py
      Play 후 Stage 에서 /World/Target 을 골라 뷰포트에서 끌고(W) 돌려(E) 보라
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
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

# 파일 경로
M0609_DIR = Path(__file__).resolve().parents[1]                            # isaacpjt/M0609
ROBOT_USD = f"{M0609_DIR}/robot/m0609_rg2_d455.usd"
URDF_PATH = f"{M0609_DIR}/robot/m0609_rg2.urdf"
DESCRIPTION_PATH = f"{M0609_DIR}/descriptor/m0609_robot_description.yaml"

# 로봇 관절
ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
HOME_DEG = [0, 0, 90, 0, 90, 0]
TCP_FRAME = "gripper_center"

# 타겟
TARGET_SIZE = 0.04                                              # 한 변 4 cm
TARGET_ORIENT = euler_angles_to_quat(np.radians([180, 0, 0]))   # 그리퍼가 아래를 향하는 자세 [w, x, y, z]

# ************************************************************
# ★ IK 계산기 (Task 와 Controller 가 함께 쓴다)
# ************************************************************
ik_solver = LulaKinematicsSolver(robot_description_path=DESCRIPTION_PATH, urdf_path=URDF_PATH)

# 타겟 시작 위치 = 홈 자세의 TCP 위치 (FK)
HOME_TCP, _ = ik_solver.compute_forward_kinematics(TCP_FRAME, np.radians(HOME_DEG))
print(f"홈 자세 TCP | x {HOME_TCP[0]:.2f} y {HOME_TCP[1]:5.2f} z {HOME_TCP[2]:.2f} m -> 타겟 시작 위치")


# ------------------------------------------------------------
# (가) Task: 바닥 + 로봇(팔 + 그리퍼) + 빨간 타겟
# ------------------------------------------------------------
class FollowTargetTask(BaseTask):
    """장면을 만들고, 홈 자세(그리퍼 열림)로 맞추고, 로봇 관절과 타겟 위치·자세를 관측값으로 돌려준다"""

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
        # VisualCuboid: 물리(충돌, 중력) 없이 보이기만 하는 상자 -> 공중에 두고 끌어도 떨어지지 않는다
        # position / orientation 을 주면 reset 때 이 자세로 돌아간다 (default state)
        self._target = scene.add(
            VisualCuboid(
                prim_path="/World/Target",
                name="target",
                position=HOME_TCP,
                orientation=TARGET_ORIENT,
                scale=np.array([TARGET_SIZE] * 3),
                size=1.0,
                color=np.array([1.0, 0, 0]),
            )
        )
        self._task_objects[self._robot.name] = self._robot
        self._task_objects[self._target.name] = self._target

    def post_reset(self):
        home = np.zeros(self._robot.num_dof)
        for name, angle in zip(ARM_JOINTS, np.radians(HOME_DEG)):
            home[self._robot.get_dof_index(name)] = angle
        self._robot.set_joint_positions(home)
        self._robot.gripper.set_joint_positions(self._robot.gripper.joint_opened_positions)

    def get_observations(self):
        target_pos, target_orient = self._target.get_world_pose()
        return {
            self._robot.name: {"joint_positions": self._robot.get_joint_positions()},
            self._target.name: {"position": target_pos, "orientation": target_orient},
        }

    def get_params(self):
        return {
            "robot_name": {"value": self._robot.name},
            "target_name": {"value": self._target.name},
        }


# ------------------------------------------------------------
# (나) Controller: 타겟 위치·자세 -> IK -> 팔 관절 6개 명령
# ------------------------------------------------------------
class FollowTargetController(BaseController):
    """매 프레임 IK 로 타겟을 따라간다. 쓸 답이 없으면 마지막 명령을 그대로 보낸다 (기다림)

    self.following : 이번 프레임에 쓸 답이 있었는지 (메인 루프가 읽는다)
    self.command_deg: 마지막으로 보낸 팔 관절 명령 (deg)
    """

    def __init__(self, name, ik_solver, arm_indices):
        super().__init__(name)
        self._ik = ik_solver
        self._arm_indices = arm_indices
        self.reset()

    # 언제: 처음 만들 때, 메인 루프가 world.reset() 할 때
    def reset(self):
        self._command = np.radians(HOME_DEG)  # 마지막 명령 (rad). 처음은 홈 자세
        self.following = True

    @property
    def command_deg(self):
        return np.degrees(self._command)

    @staticmethod
    def _same_shape_as_home(joints):
        """홈 자세(joint_3 = 90, joint_5 = 90)와 같은 팔 형태인가: 팔꿈치(joint_3)와 손목(joint_5)이 양수 쪽"""
        return joints[2] > 0.0 and joints[4] > 0.0

    def _solve(self, position, orientation, warm_start):
        joints, success = self._ik.compute_inverse_kinematics(
            TCP_FRAME, position, orientation, warm_start=warm_start
        )
        if success and self._same_shape_as_home(joints):
            return joints
        return None

    # 받는 값: 타겟 위치, 자세(쿼터니언), 팔 관절 6개의 지금 각도 (rad) / 돌려줄 값: ArticulationAction
    def forward(self, target_pos, target_orient, current_arm):
        # 1) 지금 자세 근처에서 푼다 (작게 끌 때 매끄럽게 따라감)
        joints = self._solve(target_pos, target_orient, warm_start=current_arm)

        # 2) 답이 없거나 형태가 뒤집힌 답이면, 홈 형태(90-90)에서 다시 푼다
        #    joint_1 만 타겟 쪽으로 돌린 홈 자세에서 시작 -> 멀리 갔다 와도 처음 형태로 돌아온다
        if joints is None:
            seed = np.radians(HOME_DEG)
            seed[0] = np.arctan2(target_pos[1], target_pos[0])
            joints = self._solve(target_pos, target_orient, warm_start=seed)

        # 3) 쓸 답이 있으면 명령 갱신, 없으면 마지막 명령 그대로 (기다림)
        self.following = joints is not None
        if self.following:
            self._command = joints
        return ArticulationAction(joint_positions=self._command, joint_indices=self._arm_indices)


# ------------------------------------------------------------
# (다) 등록과 준비
# ------------------------------------------------------------
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0)
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")
task = FollowTargetTask(name="follow_target")
world.add_task(task)
world.reset()

params = task.get_params()
robot_name = params["robot_name"]["value"]
target_name = params["target_name"]["value"]
robot = world.scene.get_object(robot_name)
arm = [robot.get_dof_index(name) for name in ARM_JOINTS]
controller = FollowTargetController("follow_target_controller", ik_solver=ik_solver, arm_indices=arm)

# ============================================================
# 3. 메인 루프 (L5 ~ L7 과 같은 구조)
# ============================================================
reset_needed = False
last_following = None  # 직전 상태 (None = 아직 출력 전)
while simulation_app.is_running():
    world.step(render=True)

    # 1) Stop 을 감지해 둔다
    if world.is_stopped() and not reset_needed:
        reset_needed = True
    if world.is_playing():
        # 2) Stop 다음 첫 Play 프레임: 장면(로봇 홈, 타겟 시작 자세)과 컨트롤러를 함께 처음으로
        if reset_needed:
            world.reset()
            controller.reset()
            last_following = None
            reset_needed = False
            print("reset 완료: 처음부터 다시 시작")

        # 3) 관측 (Task)
        observations = world.get_observations()
        current_arm = observations[robot_name]["joint_positions"][arm]
        target_pos = observations[target_name]["position"]
        target_orient = observations[target_name]["orientation"]

        # 4) 계산 (Controller)
        action = controller.forward(target_pos, target_orient, current_arm)

        # 5) 명령
        robot.apply_action(action)

        # 따라감 / 기다림이 바뀔 때만 한 줄
        if controller.following != last_following:
            state = "따라감" if controller.following else "기다림 (쓸 IK 답 없음)"
            print(
                f"시각 {world.current_time:5.2f} s | {state} | 타겟 x {target_pos[0]:.2f} "
                f"y {target_pos[1]:5.2f} z {target_pos[2]:.2f} m"
                f" -> 명령 joint_1 ~ 6 {np.round(controller.command_deg).astype(int)} deg"
            )
            last_following = controller.following

# ============================================================
# 4. 종료
# ============================================================
simulation_app.close()