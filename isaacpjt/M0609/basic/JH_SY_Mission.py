"""랜덤 색상 큐브를 촬영하고 /color_id에 따라 분류한다.

시스템에 ROS 2 Jazzy가 설치된 환경에서 isaac_python JH_SY_Mission.py로 실행한다.
/rgb가 발행되면 /color_id에 std_msgs/msg/Int32로 파랑 1 또는 초록 2를 보낸다.
/rgb는 시뮬레이션이 재생되는 동안 계속 발행한다.
실행 시 --blue 또는 --green을 주면 탐지 자세로 이동해 해당 색상을 촬영하고 bags/에 저장한다.
"""

import argparse
import os
import queue
import random
import subprocess
import sys
from threading import Thread
from pathlib import Path

def parse_args(argv=None):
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
    parser.add_argument(
        "--scene-usd", type=Path,
        help="기존 /rgb 카메라 그래프가 저장된 USD",
    )
    parser.add_argument("--robot-prim", default="/World/m0609_rg2_d455")
    parser.add_argument("--cube-prim", default="/World/Cube")
    args = parser.parse_args(argv)
    if args.scene_usd is not None and not args.scene_usd.expanduser().is_file():
        parser.error(f"USD 파일을 찾을 수 없습니다: {args.scene_usd}. --scene-usd로 경로를 지정하세요.")
    return args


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
                if updated.get("RMW_IMPLEMENTATION") not in ("rmw_fastrtps_cpp", "rmw_cyclonedds_cpp"):
                    updated["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
                for key in ("LD_LIBRARY_PATH", "PYTHONPATH", "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH"):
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
    roots = [*executable.parents, *executable.resolve().parents, Path.home() / "isaacsim"]
    for key in ("ISAAC_PATH", "EXP_PATH"):
        if os.environ.get(key):
            path = Path(os.environ[key])
            roots.extend((path, path.parent))
    env = bridge_environment(os.environ.copy(), dict.fromkeys(roots))
    if env != os.environ:
        print(f"Isaac Sim ROS 2 라이브러리: {env['LD_LIBRARY_PATH'].split(os.pathsep)[0]}", flush=True)
        os.execve(sys.executable, [sys.executable, *sys.argv], env)


args = parse_args()
capture_color = args.capture_color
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
import omni.kit.app
import omni.kit.commands
from isaacsim.core.api import World
from isaacsim.core.api.controllers import BaseController
from isaacsim.core.api.materials import PreviewSurface
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage, open_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator

print(f"Isaac Sim NumPy: {np.__version__} ({np.__file__})", flush=True)

ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
HOME_DEG = [0, 0, 90, 0, 90, 0]
ABOVE_DEG = [0, 12, 83, 0, 85, 0]        # 큐브 위 자세 (정면 0 deg)
DETECTION_DEG = ABOVE_DEG  # 큐브 위에서 그리퍼를 열어 둔 탐지 자세
DETECTION_SETTLE_FRAMES = 5
PICK_DEG = [0, 18, 101, 0, 61, 0]        # 큐브를 집는 자세 (정면 0 deg)
DROP_YAW_DEG = {1: -45, 2: 45}
CUBE_COLORS = {1: (0.0, 0.0, 1.0), 2: (0.0, 1.0, 0.0)}
ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2_d455.usd"
TOPIC_RGB = "/rgb"
TOPIC_CAMERA_INFO = "/camera_info"
TOPIC_CLOCK = "/clock"
ROBOT_PRIM = args.robot_prim
GRIPPER_PRIM = f"{ROBOT_PRIM}/gripper_body"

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


def find_color_camera(robot_prim: str, prefer="Color"):
    """
    로봇 아래 Camera 프림을 모두 찾아 출력하고, 이름에 prefer 가 들어간 것을 돌려준다.
    (D455 에는 Color / Left / Right 등 카메라가 여러 개 있다)
    """
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(robot_prim)
    if not root.IsValid():
        raise RuntimeError(f"로봇 프림 없음: {robot_prim}")
    cams = [p.GetPath().pathString for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Camera)]
    print("로봇의 카메라 프림:")
    for c in cams:
        print("   ", c)
    for c in cams:
        if prefer in c.rsplit("/", 1)[-1]:
            return c
    if not cams:
        raise RuntimeError(f"{robot_prim} 아래에 Camera 프림이 없음")
    print(f"[WARN] 이름에 '{prefer}' 가 든 카메라 없음 → 첫 번째 사용")
    return cams[0]


def rebuild_camera_graph(camera_prim, graph_path="/World/Graph/camera_graph", **kw):
    """기존 그래프를 지우고 새로 만든다 — world.reset() 뒤 카메라 발행자가 끊기는 것 방지"""
    from isaacsim.core.utils.prims import delete_prim, is_prim_path_valid

    if is_prim_path_valid(graph_path):
        delete_prim(graph_path)
    build_camera_graph(camera_prim, graph_path=graph_path, **kw)


def build_camera_graph(camera_prim: str, width=320, height=320, frame_skip=1,
                       publish_clock=True, graph_path="/World/Graph/camera_graph"):
    """
    R2 의 Camera Graph 와 같은 구조. 멀티 PC 라 기본값을 가볍게 잡았다
    (640×640 rgb8 = 프레임당 약 1.2 MB → 320×320, 2 프레임에 1번).
    RGB 와 CameraInfo 만 발행한다 (색 판별에 depth 는 안 씀).
    publish_clock=True 면 /clock (R1) 도 같은 그래프에서 발행 → bag 에 시뮬레이션 시간이 남는다.
    """
    import omni.graph.core as og

    keys = og.Controller.Keys
    nodes = [
        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
        ("RunOnce", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"),
        ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
        ("Context", "isaacsim.ros2.bridge.ROS2Context"),
        ("CameraInfoPublish", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ("RGBPublish", "isaacsim.ros2.bridge.ROS2CameraHelper"),
    ]
    clock_values, clock_connect = [], []
    if publish_clock:
        nodes += [
            ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
        ]
        clock_values = [("PublishClock.inputs:topicName", TOPIC_CLOCK.lstrip("/"))]
        clock_connect = [
            ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
            ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
            ("Context.outputs:context", "PublishClock.inputs:context"),
        ]

    og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: nodes,
            keys.SET_VALUES: clock_values + [
                ("Context.inputs:useDomainIDEnvVar", True),
                ("RenderProduct.inputs:cameraPrim", camera_prim),
                ("RenderProduct.inputs:width", width),
                ("RenderProduct.inputs:height", height),
                ("RGBPublish.inputs:type", "rgb"),
                ("RGBPublish.inputs:topicName", TOPIC_RGB.lstrip("/")),
                ("RGBPublish.inputs:frameId", "Camera"),
                ("RGBPublish.inputs:frameSkipCount", frame_skip),
                ("CameraInfoPublish.inputs:topicName", TOPIC_CAMERA_INFO.lstrip("/")),
                ("CameraInfoPublish.inputs:frameId", "Camera"),
                ("CameraInfoPublish.inputs:frameSkipCount", frame_skip),
            ],
            keys.CONNECT: [
                ("OnPlaybackTick.outputs:tick", "RunOnce.inputs:execIn"),
                ("RunOnce.outputs:step", "RenderProduct.inputs:execIn"),
                ("RenderProduct.outputs:execOut", "RGBPublish.inputs:execIn"),
                ("RenderProduct.outputs:execOut", "CameraInfoPublish.inputs:execIn"),
                ("RenderProduct.outputs:renderProductPath", "RGBPublish.inputs:renderProductPath"),
                ("RenderProduct.outputs:renderProductPath", "CameraInfoPublish.inputs:renderProductPath"),
                ("Context.outputs:context", "RGBPublish.inputs:context"),
                ("Context.outputs:context", "CameraInfoPublish.inputs:context"),
            ] + clock_connect,
        },
    )
    print(f"Camera Graph 생성: {graph_path} ({width}×{height}, skip {frame_skip}"
          f"{', /clock' if publish_clock else ''})")


# ------------------------------------------------------------
# (가) Task: 로봇(팔 + 그리퍼)과 큐브가 놓인 환경
# ------------------------------------------------------------
class PickEnvTask(BaseTask):
    """장면(바닥 + M0609 + RG2 그리퍼 + 큐브)을 만들고, 시작 자세를 맞추고, 관측값을 돌려준다"""

    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        if args.scene_usd is None:
            scene.add_default_ground_plane()
            add_reference_to_stage(str(ROBOT_USD), ROBOT_PRIM)
        stage = get_current_stage()
        if not stage.GetPrimAtPath(GRIPPER_PRIM).IsValid():
            raise RuntimeError(f"USD에서 그리퍼를 찾을 수 없습니다: {GRIPPER_PRIM}. --robot-prim을 확인하세요.")

        gripper = ParallelGripper(
            end_effector_prim_path=GRIPPER_PRIM,
            joint_prim_names=["finger_joint"],
            joint_opened_positions=np.array([0.0]),
            joint_closed_positions=np.array([1.0]),
            use_mimic_joints=True,
        )

        self._robot = scene.add(
            SingleManipulator(
                prim_path=ROBOT_PRIM,
                name="m0609",
                end_effector_prim_path=GRIPPER_PRIM,
                gripper=gripper,
            )
        )

        self._cube = scene.add(
            DynamicCuboid(
                prim_path=args.cube_prim,
                name="cube",
                position=CUBE_POSITION,
                scale=np.array([CUBE_SIZE] * 3),
                size=1.0,
                color=np.array([0, 0, 1.0]),
            )
        )

        self._cube_material = PreviewSurface(
            prim_path="/World/MissionCubeMaterial", color=np.array(CUBE_COLORS[1]),
        )
        self._cube.apply_visual_material(self._cube_material)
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
bridge_name = "isaacsim.ros2.bridge"
enable_extension(bridge_name)
simulation_app.update()
extensions = omni.kit.app.get_app().get_extension_manager()
if args.scene_usd is not None:
    scene_path = args.scene_usd.expanduser().resolve()
    if not open_stage(str(scene_path)):
        raise RuntimeError(f"USD를 열 수 없습니다: {scene_path}")
    print(f"기존 카메라 그래프가 있는 USD 로드: {scene_path}", flush=True)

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
ros_ready = False
image_sent = False
last_step = 0
reset_needed = False
settle_frames = 0
bag_saved = False
bridge_failed = not extensions.is_extension_enabled(bridge_name)
if bridge_failed:
    print("ROS 2 Bridge가 실행되지 않았습니다. 시작 로그를 확인하세요.", file=sys.stderr, flush=True)
camera_prim = None
if not bridge_failed and args.scene_usd is None:
    camera_prim = find_color_camera(ROBOT_PRIM)
    build_camera_graph(camera_prim)
image_requested = False
detection_action = ArticulationAction(
    joint_positions=np.radians(DETECTION_DEG),
    joint_indices=arm,
)
print("큐브 탐지 자세로 이동합니다.", flush=True)
ros_worker, ros_messages = start_ros_worker()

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
                    print("탐지 자세의 /rgb 수신 완료. /color_id 대기 중", flush=True)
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
            if camera_prim is not None:
                rebuild_camera_graph(camera_prim)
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
            if ros_ready and not image_requested and not bridge_failed:
                print("탐지 자세 도달. /rgb 프레임 대기 중", flush=True)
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
