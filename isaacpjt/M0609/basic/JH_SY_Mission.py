"""랜덤 색상 큐브를 촬영하고 /color_id에 따라 분류한다.

시스템에 ROS 2 Jazzy가 설치된 환경에서 isaac_python JH_SY_Mission.py로 실행한다.
/rgb가 발행되면 /color_id에 std_msgs/msg/Int32로 파랑 1 또는 초록 2를 보낸다.
실행 시 --blue 또는 --green을 주면 탐지 자세로 이동해 해당 색상을 촬영하고 bags/에 저장한다.
"""

import argparse
import os
import queue
import random
import subprocess
import sys
import traceback
from threading import Thread
from pathlib import Path

def parse_capture_color(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    colors = parser.add_mutually_exclusive_group()
    colors.add_argument(
        "--blue", dest="capture_color", action="store_const", const=1,
        help="파란 큐브 RGB bag을 저장",
    )
    colors.add_argument(
        "--green", dest="capture_color", action="store_const", const=2,
        help="초록 큐브 RGB bag을 저장",
    )
    return parser.parse_args(argv).capture_color


def bridge_environment(env, roots):
    """Prefer the ROS libraries shipped with this Isaac Sim installation."""
    distro = env.get("ROS_DISTRO") or "jazzy"
    for root in roots:
        for extension in ("isaacsim.ros2.core", "isaacsim.ros2.bridge"):
            directories = [root / "exts" / extension]
            directories.extend(sorted((root / "extscache").glob(f"{extension}-*")))
            for directory in directories:
                library = directory / distro / "lib"
                if not (library / "librmw_fastrtps_cpp.so").is_file():
                    continue
                updated = env.copy()
                updated["ROS_DISTRO"] = distro
                updated["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
                for key in ("LD_LIBRARY_PATH", "PYTHONPATH"):
                    paths = [
                        path for path in env.get(key, "").split(os.pathsep)
                        if path and not path.startswith("/opt/ros/") and path != str(library)
                    ]
                    if key == "LD_LIBRARY_PATH":
                        paths.insert(0, str(library))
                    updated[key] = os.pathsep.join(paths)
                return updated
    return env


def prepare_ros_bridge():
    executable = Path(sys.executable)
    roots = [*executable.parents, *executable.resolve().parents]
    for key in ("ISAAC_PATH", "EXP_PATH"):
        if os.environ.get(key):
            path = Path(os.environ[key])
            roots.extend((path, path.parent))
    env = bridge_environment(os.environ.copy(), dict.fromkeys(roots))
    if env != os.environ:
        print(f"Isaac Sim ROS 2 라이브러리: {env['LD_LIBRARY_PATH'].split(os.pathsep)[0]}", flush=True)
        os.execve(sys.executable, [sys.executable, *sys.argv], env)


capture_color = parse_capture_color()
prepare_ros_bridge()


# ============================================================
# 1. 앱 시작 (Isaac 모듈보다 먼저)
# ============================================================
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# ============================================================
# 2. Isaac 모듈 import (앱을 켠 뒤에)
# ============================================================
import numpy as np
import omni.graph.core as og
import omni.kit.app
import omni.kit.commands
from isaacsim.core.api import World
from isaacsim.core.api.controllers import BaseController
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator
from pxr import Sdf, Usd, UsdGeom

print(f"Isaac Sim NumPy: {np.__version__} ({np.__file__})", flush=True)

ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2_d455.usd"
ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
HOME_DEG = [0, 0, 90, 0, 90, 0]
ABOVE_DEG = [0, 12, 83, 0, 85, 0]        # 큐브 위 자세 (정면 0 deg)
DETECTION_DEG = ABOVE_DEG  # 큐브 위에서 그리퍼를 열어 둔 탐지 자세
DETECTION_SETTLE_FRAMES = 5
PICK_DEG = [0, 18, 101, 0, 61, 0]        # 큐브를 집는 자세 (정면 0 deg)
DROP_YAW_DEG = {1: -45, 2: 45}
CUBE_COLORS = {1: (0.0, 0.0, 1.0), 2: (0.0, 1.0, 0.0)}
ROBOT_PRIM = "/World/m0609_rg2_d455"
CAMERA_TOPIC = "/mission/camera_rgb"

CUBE_POSITION = np.array([0.45, 0.0, 0.02575])  # 로봇 정면 (m)
CUBE_SIZE = 0.0515                               # 큐브 한 변 (m)
TOLERANCE_DEG = 1.0  # 팔 관절이 모두 목표와 이만큼 안으로 들어오면 "도착"
GRIPPER_FRAMES = 60  # 그리퍼 단계는 이만큼 기다린 뒤 다음 단계로 (60 프레임 = 1 초)

def sort_steps(color_id):
    """첫 관절만 돌려 색상별 배치 위치에 접근한다."""
    yaw = DROP_YAW_DEG[color_id]
    above_drop = [yaw, *ABOVE_DEG[1:]]
    at_drop = [yaw, *PICK_DEG[1:]]
    return [
        ("큐브 위로", "arm", ABOVE_DEG),
        ("내려가기", "arm", PICK_DEG),
        ("그리퍼 닫기", "gripper", "close"),
        ("들어 올리기", "arm", ABOVE_DEG),
        ("옆으로 돌기", "arm", above_drop),
        ("내려놓기", "arm", at_drop),
        ("그리퍼 열기", "gripper", "open"),
        ("올라가기", "arm", above_drop),
    ]


def start_ros_worker():
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD",
                 "AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH", "CMAKE_PREFIX_PATH"):
        env.pop(name, None)
    worker_path = Path(__file__).with_name("jh_sy_mission_ros.py")
    process = subprocess.Popen(
        ["/bin/bash", "-c",
         'source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash" && exec /usr/bin/python3 -u "$1"',
         "mission-ros", str(worker_path)],
        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    messages = queue.SimpleQueue()

    def read_messages():
        for line in process.stdout:
            messages.put(line.rstrip())

    Thread(target=read_messages, daemon=True).start()
    return process, messages


def start_camera_graph():
    """Use the wrist RGB camera and the same graph nodes as the ROS camera exercise."""
    robot_prim = get_current_stage().GetPrimAtPath(ROBOT_PRIM)
    cameras = [prim.GetPath() for prim in Usd.PrimRange(robot_prim) if prim.IsA(UsdGeom.Camera)]
    color_cameras = [
        path for path in cameras if any(name in path.name.lower() for name in ("color", "rgb"))
    ]
    if len(color_cameras) == 1:
        camera = color_cameras[0]
    elif len(cameras) == 1:
        camera = cameras[0]
    else:
        raise RuntimeError(f"D455 RGB 카메라를 선택할 수 없습니다. 카메라 후보: {cameras}")

    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": "/World/MissionRGB", "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("Tick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("Render", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("RGB", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ],
            keys.CONNECT: [
                ("Tick.outputs:tick", "Render.inputs:execIn"),
                ("Render.outputs:execOut", "RGB.inputs:execIn"),
                ("Render.outputs:renderProductPath", "RGB.inputs:renderProductPath"),
                ("Context.outputs:context", "RGB.inputs:context"),
            ],
            keys.SET_VALUES: [
                ("Context.inputs:useDomainIDEnvVar", True),
                ("Render.inputs:cameraPrim", [Sdf.Path(str(camera))]),
                ("Render.inputs:width", 640),
                ("Render.inputs:height", 480),
                ("RGB.inputs:type", "rgb"),
                ("RGB.inputs:topicName", CAMERA_TOPIC),
                ("RGB.inputs:frameId", "wrist_camera"),
            ],
        },
    )
    print(f"탐지 자세 도달. D455 RGB 대기 중: {camera}", flush=True)


# ------------------------------------------------------------
# (가) Task: 로봇(팔 + 그리퍼)과 큐브가 놓인 환경
# ------------------------------------------------------------
class PickEnvTask(BaseTask):
    """장면(바닥 + M0609 + RG2 그리퍼 + 큐브)을 만들고, 시작 자세를 맞추고, 관측값을 돌려준다"""

    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        scene.add_default_ground_plane()

        add_reference_to_stage(
            usd_path=str(ROBOT_USD),
            prim_path="/World/m0609_rg2_d455",
        )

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

        self._cube_material = self._cube.get_applied_visual_material()
        for color_id, yaw in DROP_YAW_DEG.items():
            radians = np.radians(yaw)
            marker_position = [CUBE_POSITION[0] * np.cos(radians),
                               CUBE_POSITION[0] * np.sin(radians), 0.001]
            scene.add(
                VisualCuboid(
                    prim_path=f"/World/DropMarker{color_id}",
                    name=f"drop_marker_{color_id}",
                    position=np.array(marker_position),
                    scale=np.array([0.085, 0.085, 0.002]),
                    size=1.0,
                    color=np.array(CUBE_COLORS[color_id]),
                )
            )

        self._task_objects[self._robot.name] = self._robot
        self._task_objects[self._cube.name] = self._cube

    def post_reset(self):
        self.color_id = capture_color if capture_color is not None else random.choice(tuple(CUBE_COLORS))
        self._cube_material.set_color(np.array(CUBE_COLORS[self.color_id]))
        home = np.zeros(self._robot.num_dof)
        for name, angle in zip(ARM_JOINTS, np.radians(HOME_DEG)):
            home[self._robot.get_dof_index(name)] = angle
        self._robot.set_joint_positions(home)

        self._robot.gripper.set_joint_positions(
            self._robot.gripper.joint_opened_positions,
        )

    def get_observations(self):
        return {
            self._robot.name: {
                "joint_positions": self._robot.get_joint_positions(),
            },
            self._cube.name: {
                "position": self._cube.get_world_pose()[0],
            },
        }

    def get_params(self):
        return {
            "robot_name": {"value": self._robot.name},
            "cube_name": {"value": self._cube.name},
        }


# ------------------------------------------------------------
# (나) Controller: 단계 목록을 하나씩 진행한다 (상태 머신)
# ------------------------------------------------------------
class StepController(BaseController):
    """배치 경로의 단계를 차례로 진행한다. 팔 단계는 관절 목표를, 그리퍼 단계는 그리퍼 명령을 돌려준다"""

    def __init__(self, name, gripper, arm_indices):
        super().__init__(name)
        self._gripper = gripper
        self._arm_indices = arm_indices
        self.reset()

    def reset(self):
        self.steps = []
        self.step = 0
        self._step_frames = 0

    def is_done(self):
        return self.step >= len(self.steps)

    def forward(self, current_arm):
        if self.is_done():
            return None
        name, kind, value = self.steps[self.step]
        self._step_frames += 1

        if kind == "arm":
            action = ArticulationAction(
                joint_positions=np.radians(value),
                joint_indices=self._arm_indices,
            )
            finished = np.max(np.abs(np.degrees(current_arm) - value)) < TOLERANCE_DEG
        else:
            action = self._gripper.forward(
                action=value,
            )
            finished = self._step_frames >= GRIPPER_FRAMES

        if finished:
            self.step += 1
            self._step_frames = 0
        return action


# ------------------------------------------------------------
# (다) 등록과 준비
# ------------------------------------------------------------
world = World(
    stage_units_in_meters=1.0,
    physics_dt=1.0 / 120.0,
    rendering_dt=1.0 / 60.0,
)
omni.kit.commands.execute(
    "SetLightingMenuModeCommand",
    lighting_mode="Default",
)
task = PickEnvTask(name="pick_env")
world.add_task(task)
world.reset()
bridge_name = "isaacsim.ros2.bridge"
enable_extension(bridge_name)
simulation_app.update()
extensions = omni.kit.app.get_app().get_extension_manager()

params = task.get_params()
robot_name = params["robot_name"]["value"]
cube_name = params["cube_name"]["value"]
robot = world.scene.get_object(robot_name)
arm = [robot.get_dof_index(name) for name in ARM_JOINTS]
controller = StepController(
    "step_controller",
    gripper=robot.gripper,
    arm_indices=arm,
)

# ============================================================
# 3. 메인 루프 (창이 열려 있는 동안 한 프레임씩 진행)
# ============================================================
ros_worker, ros_messages = start_ros_worker()
ros_ready = False
image_sent = False
last_step = 0
reset_needed = False
settle_frames = 0
bag_saved = False
graph_started = False
camera_failed = False
image_requested = False
detection_action = ArticulationAction(
    joint_positions=np.radians(DETECTION_DEG),
    joint_indices=arm,
)
print("큐브 탐지 자세로 이동합니다.", flush=True)

try:
    while simulation_app.is_running():
        world.step(render=True)
        while not ros_messages.empty():
            event, _, value = ros_messages.get_nowait().partition(" ")
            if event == "ready":
                ros_ready = True
            elif event == "image":
                image_sent = True
                if capture_color is None:
                    print("/rgb 발행 완료. /color_id 대기 중", flush=True)
            elif event == "bag":
                bag_saved = True
                print(f"RGB bag 저장 완료: {value}", flush=True)
            elif event == "color" and capture_color is None and image_sent and not controller.steps:
                if int(value) == task.color_id:
                    controller.steps = sort_steps(int(value))
                else:
                    print("큐브 색상에 맞는 /color_id를 기다립니다.", flush=True)
        if ros_worker.poll() is not None:
            raise RuntimeError(f"ROS 2 프로세스 종료 (코드 {ros_worker.returncode}). 위 ROS 오류를 확인하세요.")

        if world.is_stopped():
            reset_needed = True
        if not world.is_playing():
            continue
        if reset_needed:
            world.reset()
            controller.reset()
            last_step = 0
            image_sent = False
            image_requested = False
            settle_frames = 0
            reset_needed = False
            print("reset 완료: 새 큐브로 다시 시작", flush=True)

        observations = world.get_observations()
        current_arm = observations[robot_name]["joint_positions"][arm]
        if not image_sent:
            robot.apply_action(detection_action)
            error_deg = np.max(np.abs(np.degrees(current_arm) - DETECTION_DEG))
            if error_deg >= TOLERANCE_DEG:
                settle_frames = 0
                continue
            settle_frames += 1
            if settle_frames < DETECTION_SETTLE_FRAMES:
                continue
            if ros_ready and not image_requested and not camera_failed:
                if not graph_started:
                    if not extensions.is_extension_enabled(bridge_name):
                        camera_failed = True
                        print("ROS 2 Bridge 시작 실패: /rgb 발행과 bag 저장을 시작할 수 없습니다. 위 Bridge 로그를 확인하세요.",
                              file=sys.stderr, flush=True)
                        continue
                    try:
                        start_camera_graph()
                    except Exception:
                        camera_failed = True
                        traceback.print_exc()
                        print("RGB 그래프 시작 실패. Isaac Sim 창은 열린 상태로 유지합니다.",
                              file=sys.stderr, flush=True)
                        continue
                    graph_started = True
                bag_color = 0 if bag_saved or capture_color is None else capture_color
                ros_worker.stdin.write(f"{bag_color}\n")
                ros_worker.stdin.flush()
                image_requested = True
            continue

        if capture_color is not None:
            continue
        action = controller.forward(current_arm)
        if action is not None:
            robot.apply_action(action)

        if controller.step != last_step:
            finger = observations[robot_name]["joint_positions"][robot.get_dof_index("finger_joint")]
            x, y, z = observations[cube_name]["position"]
            print(
                f"시각 {world.current_time:5.2f} s | {controller.steps[last_step][0]} 끝 "
                f"| 그리퍼 {finger:.2f} rad | 큐브 x {x:5.2f} y {y:5.2f} z {z:.3f} m"
            )
            last_step = controller.step
            if controller.is_done():
                print("분류 완료", flush=True)
finally:
    try:
        try:
            ros_worker.stdin.close()
        except BrokenPipeError:
            pass
        try:
            ros_worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            ros_worker.terminate()
            ros_worker.wait()
    finally:
        simulation_app.close()
