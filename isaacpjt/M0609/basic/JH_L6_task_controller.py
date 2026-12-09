"""[L6 연습] 큐브를 바라보는 로봇"""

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
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction

ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2_d455.usd"
HOME_DEG = [0, 0, 90, 0, 90, 0]

# ============================================================
# 3. Task 와 Controller
# ============================================================
class CubeTask:
    def __init__(self, world):
        self.cube = world.scene.add(
            VisualCuboid(
                prim_path="/World/BlueCube",
                name="blue_cube",
                position=np.array([0.45, 0.20, 0.026]),
                size=0.0515,
                color=np.array([0.0, 0.0, 1.0]),
            )
        )

    def get_observations(self):
        cube_position, _ = self.cube.get_world_pose()
        return {"cube_position": cube_position}


class CubeController:
    def __init__(self, home, arm):
        self.home = home
        self.joint_1_index = arm[0]

    def forward(self, observations):
        x, y, _ = observations["cube_position"]
        target = self.home.copy()
        target[self.joint_1_index] = np.arctan2(y, x)
        return ArticulationAction(joint_positions=target)


# ============================================================
# 4. 씬 초기화
# ============================================================
world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
# 조명: 화면 위 Lighting 메뉴에서 "Default" 를 고른 것과 같다
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")
add_reference_to_stage(usd_path=str(ROBOT_USD), prim_path="/World/m0609_rg2_d455")
robot = world.scene.add(SingleArticulation(prim_path="/World/m0609_rg2_d455", name="m0609"))
task = CubeTask(world)
world.reset()

arm = [robot.get_dof_index(f"joint_{i}") for i in range(1, 7)]

# 홈 자세 설정
home = np.zeros(robot.num_dof)
home[arm] = np.radians(HOME_DEG)
robot.set_joints_default_state(positions=home)
robot.set_joint_positions(home)

controller = CubeController(home, arm)

# ============================================================
# 5. 메인 루프
# ============================================================
reset_needed = False

while simulation_app.is_running():
    world.step(render=True)
    if world.is_stopped() and not reset_needed:
        reset_needed = True
        print("Stop 감지: 다음 Play 때 reset 한다")

    if world.is_playing():
        if reset_needed:
            world.reset()
            reset_needed = False
            print("reset 완료: 처음부터 다시 시작")

        observations = task.get_observations()
        action = controller.forward(observations)
        robot.apply_action(action)

        frame = world.current_time_step_index
        if frame > 0 and frame % 60 == 0:
            x, y, _ = observations["cube_position"]
            joint_1_deg = np.degrees(robot.get_joint_positions()[arm[0]])
            print(f"{frame:4d} 프레임 | 큐브 x {x:5.2f} y {y:5.2f} m | joint_1 {joint_1_deg:5.1f} deg")

# ============================================================
# 6. 종료
# ============================================================
simulation_app.close()
