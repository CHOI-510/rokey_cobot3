"""[L6 연습 문제] 큐브를 바라보는 로봇 (Task 와 Controller 분리)

실행: isaac_python L6_look_at_cube.py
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
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction

ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2_d455.usd"
ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
HOME_DEG = [0, 0, 90, 0, 90, 0]

CUBE_INIT_POS = np.array([0.45, 0.20, 0.026])
CUBE_SIZE = 0.0515
CUBE_COLOR = np.array([0.0, 0.0, 1.0])  # 파란색 (RGB)


# ------------------------------------------------------------
# (가) Task: 바닥 + M0609 + 파란 큐브 구성 및 관측값 제공
# ------------------------------------------------------------
class CubeLookTask(BaseTask):
    """바닥, M0609 로봇, 파란 큐브를 배치하고 로봇/큐브 관측값을 반환한다"""

    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        scene.add_default_ground_plane()

        add_reference_to_stage(usd_path=str(ROBOT_USD), prim_path="/World/m0609_rg2_d455")
        self._robot = scene.add(
            SingleArticulation(prim_path="/World/m0609_rg2_d455", name="m0609")
        )
        self._task_objects[self._robot.name] = self._robot

        # 바닥 위에 한 변 0.0515 m 파란 큐브 추가 (중심 높이 0.026 m)
        self._cube = scene.add(
            DynamicCuboid(
                prim_path="/World/blue_cube",
                name="blue_cube",
                position=CUBE_INIT_POS,
                scale=np.array([CUBE_SIZE, CUBE_SIZE, CUBE_SIZE]),
                color=CUBE_COLOR,
            )
        )
        self._task_objects[self._cube.name] = self._cube

    def post_reset(self):
        home = np.zeros(self._robot.num_dof)
        for name, angle in zip(ARM_JOINTS, np.radians(HOME_DEG)):
            home[self._robot.get_dof_index(name)] = angle
        self._robot.set_joint_positions(home)

        # 리셋 시 큐브 위치도 초기 위치로 복원
        self._cube.set_world_pose(position=CUBE_INIT_POS)

    def get_observations(self):
        cube_pos, _ = self._cube.get_world_pose()
        return {
            self._robot.name: {
                "joint_positions": self._robot.get_joint_positions(),
            },
            self._cube.name: {
                "position": cube_pos,
            },
        }

    def get_params(self):
        return {
            "robot_name": {"value": self._robot.name},
            "cube_name": {"value": self._cube.name},
        }


# ------------------------------------------------------------
# (나) Controller: 큐브 방향(원점 기준 atan2(y, x))으로 joint_1 회전
# ------------------------------------------------------------
class LookAtCubeController(BaseController):
    """로봇(원점)에서 본 큐브 방향 각도로 joint_1 만 회전시킨다"""

    def __init__(self, name, arm_indices):
        super().__init__(name)
        self._arm_indices = arm_indices
        self.reset()

    def reset(self):
        self.target_joint1_rad = 0.0

    def forward(self, cube_xy):
        x, y = float(cube_xy[0]), float(cube_xy[1])
        # 원점(0, 0)에서 큐브 (x, y)를 바라보는 yaw 각도
        self.target_joint1_rad = float(np.arctan2(y, x))

        # 나머지 관절은 홈 자세 유지, joint_1만 목표 각도로 설정
        goal_arm = np.radians(HOME_DEG).astype(np.float64)
        goal_arm[0] = self.target_joint1_rad

        return ArticulationAction(
            joint_positions=goal_arm,
            joint_indices=self._arm_indices,
        )


# ------------------------------------------------------------
# (다) 등록과 준비
# ------------------------------------------------------------
world = World(stage_units_in_meters=1.0)
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")

task = CubeLookTask(name="cube_look_task")
world.add_task(task)
world.reset()

params = task.get_params()
robot_name = params["robot_name"]["value"]
cube_name = params["cube_name"]["value"]

robot = world.scene.get_object(robot_name)
arm = [robot.get_dof_index(name) for name in ARM_JOINTS]
controller = LookAtCubeController("look_at_cube_controller", arm_indices=arm)

# ============================================================
# 3. 메인 루프 (예제 구조 유지)
# ============================================================
reset_needed = False
frame_count = 0

while simulation_app.is_running():
    world.step(render=True)

    # 1) Stop 을 감지해 둔다
    if world.is_stopped() and not reset_needed:
        reset_needed = True
    if world.is_playing():
        # 2) Stop 다음 첫 Play 프레임: 장면과 컨트롤러를 함께 처음으로
        if reset_needed:
            world.reset()
            controller.reset()
            frame_count = 0
            reset_needed = False
            print("reset 완료: 처음부터 다시 시작")

        frame_count += 1

        # 3) 관측 (Task)
        observations = world.get_observations()
        current_arm = observations[robot_name]["joint_positions"][arm]
        cube_pos = observations[cube_name]["position"]

        # 4) 계산 (Controller)
        action = controller.forward(cube_pos[:2])

        # 5) 명령
        robot.apply_action(action)

        # 60 프레임마다 큐브 위치(x, y)와 joint_1 각도 출력
        if frame_count % 60 == 0:
            joint1_deg = np.degrees(current_arm[0])
            print(
                f"{frame_count} 프레임 | 큐브 x {cube_pos[0]:.2f} y {cube_pos[1]:.2f} m "
                f"| joint_1 {joint1_deg:5.1f} deg"
            )

# ============================================================
# 4. 종료
# ============================================================
simulation_app.close()