"""[종합 미션 — 단일 파일] 랜덤 스폰 + 색상 감지(ROS2) + Pick & Place FSM — L7 연습 문제 코드를 확장

PC A (Isaac Sim):
    echo $ROS_DOMAIN_ID
    isaac_ros
    cd <이 파일이 있는 폴더>
    isaac_python EJ_color_cube_pick.py    → Play

    이 파일 하나만 있으면 된다 (ros_link.py, color_interface.py 불필요).
    isaac_ros 를 깜빡하거나 ros_set 을 한 터미널이어도 시작할 때 환경을 정리하고 다시 실행한다.
    그래도 Isaac 터미널과 ROS 터미널(ros_set → ros2 ...)은 나눠 쓰는 것이 원칙.
    로봇 USD 는 이 파일 기준 ../robot/m0609_rg2_d455.usd

PC B (ROS2):
    ros_set && source ~/cobot3_ws/install/setup.bash
    ros2 run m0609 m0609_color_detector

L7 에서 바뀐 점
    - 큐브 1개 → 파랑/초록 2개 + 색 마커 2개
    - STEPS 고정 목록 → 상태마다 단계 목록을 만들어 controller.start(steps) 로 넘김
    - 메인 루프에 FSM (SPAWN → TO_VIEW → DETECT → PICK → PLACE → HOME → SPAWN)
    - ROS2: /rgb, /camera_info, /clock 발행 (OmniGraph), /color_id 구독, /sorter_state 발행

랜덤 스폰 방식
    L7 의 ABOVE_DEG / PICK_DEG 는 "반지름 0.45 m" 위치를 집는 자세다.
    joint_1 만 돌리면 같은 반지름의 다른 방향도 집을 수 있으므로 (L7 연습 문제의 -45 deg 와 같은 원리)
    큐브를 반지름 0.45 m 원 위의 랜덤 각도에 놓고, 큐브도 그 각도만큼 돌려 그리퍼와 면을 맞춘다.
    반지름까지 랜덤으로 하려면 L8 IK 로 PICK 자세를 계산하면 된다.
"""

import math
import random
from pathlib import Path

# ============================================================
# 0. 터미널 환경 정리 — isaac_ros 를 깜빡했거나 ros_set 을 한 터미널이어도 동작하게
#
#   Isaac Sim 은 자기 파이썬(3.11)과 내장 rclpy 를 쓴다.
#   - ros_set 을 한 터미널: PYTHONPATH 에 /opt/ros/jazzy/...python3.12 가 들어가
#     내장 rclpy 대신 3.12 용 rclpy 를 집어 실패한다 → /opt/ros 경로를 뺀다
#   - isaac_ros 를 안 한 터미널: Bridge 라이브러리를 못 찾는다 → 경로를 넣는다
#   LD_LIBRARY_PATH 는 프로세스 시작 때만 읽히므로, 고친 환경으로 자기 자신을 다시 실행한다.
# ============================================================
import os
import sys

BRIDGE_LIB = os.path.expanduser("~/isaacsim/exts/isaacsim.ros2.bridge/jazzy/lib")


def _prepare_ros_env():
    env = os.environ
    fixes = []

    def drop_system_ros(var):
        parts = [p for p in env.get(var, "").split(":") if p]
        keep = [p for p in parts if "/opt/ros/" not in p]
        if len(keep) != len(parts):
            fixes.append(f"{var} 에서 시스템 ROS 경로 {len(parts) - len(keep)}개 제거")
        return keep

    for var in ("PYTHONPATH", "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH"):
        keep = drop_system_ros(var)
        if keep:
            env[var] = ":".join(keep)
        else:
            env.pop(var, None)

    ld = drop_system_ros("LD_LIBRARY_PATH")
    if BRIDGE_LIB not in ld:
        ld.append(BRIDGE_LIB)
        fixes.append("LD_LIBRARY_PATH 에 Isaac ROS2 Bridge 라이브러리 추가 (= isaac_ros)")
    env["LD_LIBRARY_PATH"] = ":".join(ld)

    if env.get("ROS_DISTRO") != "jazzy":
        env["ROS_DISTRO"] = "jazzy"
        fixes.append("ROS_DISTRO=jazzy")
    if env.get("RMW_IMPLEMENTATION") not in ("rmw_fastrtps_cpp", "rmw_cyclonedds_cpp"):
        env["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
        fixes.append("RMW_IMPLEMENTATION=rmw_fastrtps_cpp")

    if not os.path.isdir(BRIDGE_LIB):
        print(f"[환경] Isaac ROS2 Bridge 라이브러리 폴더 없음: {BRIDGE_LIB}")
        sys.exit(1)

    if fixes:
        if env.get("_COLOR_PICK_ENV_FIXED"):
            print("[환경] 재실행 후에도 정리 필요 — 새 터미널에서 isaac_ros 후 실행하세요:\n  - "
                  + "\n  - ".join(fixes))
            sys.exit(1)
        print("[환경] 터미널 환경을 고쳐서 다시 실행합니다:\n  - " + "\n  - ".join(fixes))
        env["_COLOR_PICK_ENV_FIXED"] = "1"
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable] + sys.argv)

    print(f"[환경 OK] python {sys.version.split()[0]} | ROS_DOMAIN_ID={env.get('ROS_DOMAIN_ID', '(미설정=0)')}"
          f" | {env['RMW_IMPLEMENTATION']}")


_prepare_ros_env()

# ============================================================
# 1. 앱 시작 (Isaac 모듈보다 먼저)
# ============================================================
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# ============================================================
# 2. ROS2 Bridge → rclpy 순서 (R3 규칙), 그다음 Isaac 모듈
# ============================================================
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

import time  # noqa: E402

import rclpy  # noqa: E402  (Isaac Sim 내장 rclpy, python 3.11 — 반드시 확장 켠 뒤 import)
from std_msgs.msg import Int32, String  # noqa: E402

import numpy as np  # noqa: E402
import omni.kit.commands  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.controllers import BaseController  # noqa: E402
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid  # noqa: E402
from isaacsim.core.api.tasks import BaseTask  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from isaacsim.robot.manipulators.grippers import ParallelGripper  # noqa: E402
from isaacsim.robot.manipulators.manipulators import SingleManipulator  # noqa: E402

# ============================================================
# 토픽 인터페이스 — PC B 의 src/m0609/m0609/color_interface.py 와 값이 같아야 한다
# ============================================================
TOPIC_RGB = "/rgb"                    # A → B  sensor_msgs/Image
TOPIC_CAMERA_INFO = "/camera_info"    # A → B  sensor_msgs/CameraInfo
TOPIC_CLOCK = "/clock"                # A → B  rosgraph_msgs/Clock
TOPIC_SORTER_STATE = "/sorter_state"  # A → B  std_msgs/String
TOPIC_COLOR_ID = "/color_id"          # B → A  std_msgs/Int32

COLOR_NONE, COLOR_BLUE, COLOR_GREEN = 0, 1, 2
COLOR_NAMES = {COLOR_NONE: "none", COLOR_BLUE: "blue", COLOR_GREEN: "green"}

STATE_SPAWN, STATE_TO_VIEW, STATE_DETECT = "SPAWN", "TO_VIEW", "DETECT"
STATE_PICK, STATE_PLACE, STATE_HOME = "PICK", "PLACE", "HOME"

DETECT_STABLE_COUNT = 3     # DETECT 진입 후 같은 값이 연속 몇 번 와야 확정
DETECT_TIMEOUT_SEC = 5.0    # 이 시간 안에 확정 못 하면 재시도
DETECT_SETTLE_SEC = 0.5     # DETECT 진입 후 이 시간 동안 온 값은 버림 (팔 이동 중 화면으로 낸 판정)
QUEUE_DEPTH = 10


# ============================================================
# 설정
# ============================================================
ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2_d455.usd"
ROBOT_PRIM = "/World/m0609_rg2_d455"
ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]

# L7 자세 (joint_1 = 0 기준). joint_1 자리는 아래 pose() 가 방향 각도로 바꿔 넣는다
HOME_DEG = [0, 0, 90, 0, 90, 0]
ABOVE_DEG = [0, 12, 83, 0, 85, 0]     # 반지름 0.45 m 위
PICK_DEG = [0, 18, 101, 0, 61, 0]     # 반지름 0.45 m 바닥
VIEW_DEG = ABOVE_DEG                  # 색 감지 자세 — TODO: rqt 로 /rgb 보고 큐브가 화면 가운데 오게 조정

PICK_RADIUS = 0.45                    # ABOVE/PICK 자세가 맞춰진 반지름 (m)
PICK_ANGLE_RANGE = (-20.0, 20.0)      # 랜덤 스폰 방향 범위 (deg)
MARKER_ANGLE = {COLOR_BLUE: 60.0, COLOR_GREEN: -60.0}   # 색 마커 방향 (deg)

CUBE_SIZE = 0.0515
CUBE_Z = CUBE_SIZE / 2
CUBE_RGB = {COLOR_BLUE: (0.0, 0.0, 1.0), COLOR_GREEN: (0.0, 1.0, 0.0)}
PARK_POS = {COLOR_BLUE: (-0.35, 0.20, CUBE_Z), COLOR_GREEN: (-0.35, -0.20, CUBE_Z)}  # 로봇 뒤 대기

TOLERANCE_DEG = 1.0
GRIPPER_FRAMES = 60
MAX_DETECT_RETRY = 3

CAM_WIDTH, CAM_HEIGHT, CAM_FRAME_SKIP = 320, 320, 1


def polar(angle_deg, radius=PICK_RADIUS, z=CUBE_Z):
    a = math.radians(angle_deg)
    return np.array([radius * math.cos(a), radius * math.sin(a), z])


def yaw_quat(angle_deg):
    """z 축 회전 쿼터니언 (w, x, y, z) — Isaac Sim 순서"""
    h = math.radians(angle_deg) / 2
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])


def pose(angle_deg, base):
    """L7 자세의 joint_1 만 방향 각도로 바꾼다"""
    return [angle_deg] + list(base[1:])


# ------------------------------------------------------------
# 상태별 단계 목록 — L7 STEPS 형식 (이름, 종류, 값)
# ------------------------------------------------------------
def steps_view(t):
    return [("관찰 자세", "arm", pose(t, VIEW_DEG))]


def steps_pick(t):
    return [("큐브 위로", "arm", pose(t, ABOVE_DEG)),
            ("내려가기", "arm", pose(t, PICK_DEG)),
            ("그리퍼 닫기", "gripper", "close"),
            ("들어 올리기", "arm", pose(t, ABOVE_DEG))]


def steps_place(color):
    m = MARKER_ANGLE[color]
    return [("마커 위로", "arm", pose(m, ABOVE_DEG)),
            ("내려놓기", "arm", pose(m, PICK_DEG)),
            ("그리퍼 열기", "gripper", "open"),
            ("올라가기", "arm", pose(m, ABOVE_DEG))]


def steps_home():
    return [("홈", "arm", HOME_DEG)]


# ------------------------------------------------------------
# ROS2 입출력: /color_id 구독, /sorter_state 발행, Camera Graph(/rgb, /camera_info, /clock)
# ------------------------------------------------------------
class ColorLink:
    """/color_id 구독 + /sorter_state 발행. 메인 루프에서 매 프레임 spin() 호출."""

    def __init__(self, node_name="pick_place_color"):
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(node_name)
        self.node.create_subscription(Int32, TOPIC_COLOR_ID, self._on_color, QUEUE_DEPTH)
        self.state_pub = self.node.create_publisher(String, TOPIC_SORTER_STATE, QUEUE_DEPTH)

        self.state = None
        self._last_state_pub = 0.0
        self._detecting = False
        self._detect_start = 0.0
        self._candidate = COLOR_NONE
        self._count = 0

    # ---------------- 콜백: 값만 저장 (R3 규칙) ----------------
    def _on_color(self, msg: Int32):
        if not self._detecting:
            return                      # DETECT 밖에서 온 값은 버린다 (오래된 판정 방지)
        if time.monotonic() - self._detect_start < DETECT_SETTLE_SEC:
            return                      # 자세 도착 직후 값은 이동 중 영상으로 판정한 것일 수 있음
        if msg.data == COLOR_NONE:
            self._candidate, self._count = COLOR_NONE, 0
            return
        if msg.data == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = msg.data, 1

    # ---------------- 메인 루프용 ----------------
    def spin(self):
        rclpy.spin_once(self.node, timeout_sec=0.0)
        if self.state and time.monotonic() - self._last_state_pub > 1.0:
            self._publish_state()       # 1 Hz heartbeat — PC B 에서 echo 로 확인
            self._report_endpoints()

    def _report_endpoints(self):
        """/rgb 발행자, /color_id 발행자 수가 바뀔 때만 출력 — 네트워크 문제와 그래프 문제를 구분"""
        now = (len(self.node.get_publishers_info_by_topic(TOPIC_RGB)),
               len(self.node.get_publishers_info_by_topic(TOPIC_COLOR_ID)))
        if now != getattr(self, "_endpoints", None):
            self._endpoints = now
            rgb, cid = now
            print(f"[ROS] {TOPIC_RGB} 발행자 {rgb}개{'' if rgb else ' ← Camera Graph 가 발행 안 함'} | "
                  f"{TOPIC_COLOR_ID} 발행자 {cid}개{'' if cid else ' ← PC B 감지 노드 안 보임'}")

    def set_state(self, state: str):
        if state != self.state:
            print(f"[FSM] {self.state} → {state}")
            self.state = state
            self._publish_state()

    def _publish_state(self):
        self.state_pub.publish(String(data=self.state))
        self._last_state_pub = time.monotonic()

    def begin_detect(self):
        self._detecting = True
        self._detect_start = time.monotonic()
        self._candidate, self._count = COLOR_NONE, 0

    def cancel_detect(self):
        self._detecting = False
        self._candidate, self._count = COLOR_NONE, 0

    def poll_detect(self):
        """
        반환: 확정 색상 코드(1/2), 아직이면 None, 타임아웃이면 COLOR_NONE.
        """
        if self._count >= DETECT_STABLE_COUNT:
            self._detecting = False
            print(f"[DETECT] 확정: {COLOR_NAMES[self._candidate]} ({self._candidate})")
            return self._candidate
        if time.monotonic() - self._detect_start > DETECT_TIMEOUT_SEC:
            self._detecting = False
            print(f"[DETECT] {DETECT_TIMEOUT_SEC:.0f}s 타임아웃 — {TOPIC_COLOR_ID} 확인")
            return COLOR_NONE
        return None

    def shutdown(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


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
# (가) Task: 로봇 + 큐브 2개 + 색 마커 2개
# ------------------------------------------------------------
class ColorSortTask(BaseTask):

    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        scene.add_default_ground_plane()
        add_reference_to_stage(usd_path=str(ROBOT_USD), prim_path=ROBOT_PRIM)

        gripper = ParallelGripper(
            end_effector_prim_path=f"{ROBOT_PRIM}/gripper_body",
            joint_prim_names=["finger_joint"],
            joint_opened_positions=np.array([0.0]),
            joint_closed_positions=np.array([1.0]),
            use_mimic_joints=True,
        )
        self._robot = scene.add(SingleManipulator(
            prim_path=ROBOT_PRIM, name="m0609",
            end_effector_prim_path=f"{ROBOT_PRIM}/gripper_body", gripper=gripper,
        ))
        self._task_objects[self._robot.name] = self._robot

        self._cubes = {}
        for cid, rgb in CUBE_RGB.items():
            name = f"{COLOR_NAMES[cid]}_cube"
            self._cubes[cid] = scene.add(DynamicCuboid(
                prim_path=f"/World/{name}", name=name,
                position=np.array(PARK_POS[cid]),
                scale=np.array([CUBE_SIZE] * 3), size=1.0, color=np.array(rgb),
            ))
            self._task_objects[name] = self._cubes[cid]

            # 바닥에 얇은 색 판 (충돌 없음) — 내려놓을 위치 표시
            scene.add(VisualCuboid(
                prim_path=f"/World/{COLOR_NAMES[cid]}_marker", name=f"{COLOR_NAMES[cid]}_marker",
                position=polar(MARKER_ANGLE[cid], z=0.001), orientation=yaw_quat(MARKER_ANGLE[cid]),
                scale=np.array([0.08, 0.08, 0.002]), size=1.0, color=np.array(rgb) * 0.6,
            ))

    def post_reset(self):
        home = np.zeros(self._robot.num_dof)
        for name, angle in zip(ARM_JOINTS, np.radians(HOME_DEG)):
            home[self._robot.get_dof_index(name)] = angle
        self._robot.set_joint_positions(home)
        self._robot.gripper.set_joint_positions(self._robot.gripper.joint_opened_positions)

    def spawn_random(self):
        """큐브 하나를 골라 반지름 0.45 m 원 위 랜덤 방향으로 순간이동. (정답 색, 방향) 반환"""
        color = random.choice([COLOR_BLUE, COLOR_GREEN])
        angle = random.uniform(*PICK_ANGLE_RANGE)
        cube = self._cubes[color]
        cube.set_world_pose(position=polar(angle), orientation=yaw_quat(angle))
        cube.set_linear_velocity(np.zeros(3))
        cube.set_angular_velocity(np.zeros(3))
        for other in self._cubes:                 # 나머지 큐브는 카메라에 안 보이게 대기 위치로
            if other != color:
                self.park(other)
        return color, angle

    def cube_position(self, color):
        return self._cubes[color].get_world_pose()[0]

    def park(self, color):
        """감지 실패로 건너뛴 큐브를 대기 위치로 되돌림"""
        cube = self._cubes[color]
        cube.set_world_pose(position=np.array(PARK_POS[color]), orientation=yaw_quat(0.0))
        cube.set_linear_velocity(np.zeros(3))
        cube.set_angular_velocity(np.zeros(3))

    def get_observations(self):
        obs = {self._robot.name: {"joint_positions": self._robot.get_joint_positions()}}
        for cube in self._cubes.values():
            obs[cube.name] = {"position": cube.get_world_pose()[0]}
        return obs

    def get_params(self):
        return {"robot_name": {"value": self._robot.name}}


# ------------------------------------------------------------
# (나) Controller: L7 StepController + start(steps)
# ------------------------------------------------------------
class StepController(BaseController):

    def __init__(self, name, gripper, arm_indices):
        super().__init__(name)
        self._gripper = gripper
        self._arm_indices = arm_indices
        self.reset()

    def reset(self):
        self.steps = []
        self.step = 0
        self._step_frames = 0

    def start(self, steps):
        self.steps = steps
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
            action = ArticulationAction(joint_positions=np.radians(value),
                                        joint_indices=self._arm_indices)
            finished = np.max(np.abs(np.degrees(current_arm) - value)) < TOLERANCE_DEG
        else:
            action = self._gripper.forward(action=value)
            finished = self._step_frames >= GRIPPER_FRAMES

        if finished:
            print(f"    · {name} 끝")
            self.step += 1
            self._step_frames = 0
        return action


# ------------------------------------------------------------
# (다) 등록과 준비
# ------------------------------------------------------------
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0)
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")
task = ColorSortTask(name="color_sort")
world.add_task(task)
world.reset()

robot = world.scene.get_object(task.get_params()["robot_name"]["value"])
arm = [robot.get_dof_index(n) for n in ARM_JOINTS]
controller = StepController("step_controller", gripper=robot.gripper, arm_indices=arm)

camera_prim = find_color_camera(ROBOT_PRIM, prefer="Color")
build_camera_graph(camera_prim, CAM_WIDTH, CAM_HEIGHT, CAM_FRAME_SKIP, publish_clock=True)
link = ColorLink(node_name="pick_place_color")


def run_steps(current_arm):
    """현재 단계 목록을 한 프레임 진행. 모두 끝나면 True"""
    action = controller.forward(current_arm)
    if action is not None:
        robot.apply_action(action)
    return controller.is_done()


# ============================================================
# 3. 메인 루프 — FSM
# ============================================================
state = STATE_SPAWN
answer, angle, color, retry = None, 0.0, COLOR_NONE, 0
stats = {"cycle": 0, "correct": 0, "picked": 0, "placed": 0}
LIFT_CHECK_Z = CUBE_Z + 0.05     # 들어 올린 뒤 큐브가 이보다 높아야 집기 성공
PLACE_TOL = 0.04                 # 마커 중심에서 이 거리(m) 안이면 놓기 성공
reset_needed = False
link.set_state(state)
print("Play 를 누르면 시작합니다. PC B 에서 m0609_color_detector 를 켜 두세요.")

while simulation_app.is_running():
    world.step(render=True)
    link.spin()

    if world.is_stopped() and not reset_needed:
        reset_needed = True
    if not world.is_playing():
        continue
    if reset_needed:                       # (첫) Play / Stop → Play: 처음부터
        world.reset()
        # reset 이 ROS 카메라 발행자를 내려버리므로 그래프를 새로 만든다
        rebuild_camera_graph(camera_prim, width=CAM_WIDTH, height=CAM_HEIGHT,
                             frame_skip=CAM_FRAME_SKIP, publish_clock=True)
        controller.reset()
        link.cancel_detect()
        state, retry, reset_needed = STATE_SPAWN, 0, False
        print("reset 완료: 처음부터 다시 시작")

    current_arm = world.get_observations()[robot.name]["joint_positions"][arm]

    if state == STATE_SPAWN:
        answer, angle = task.spawn_random()
        stats["cycle"] += 1
        print(f"\n[사이클 {stats['cycle']}] 스폰: {COLOR_NAMES[answer]} 큐브, 방향 {angle:+.1f} deg")
        controller.start(steps_view(angle))
        state = STATE_TO_VIEW

    elif state == STATE_TO_VIEW:
        if run_steps(current_arm):
            link.begin_detect()
            state = STATE_DETECT

    elif state == STATE_DETECT:
        result = link.poll_detect()
        if result is None:
            pass                                       # 기다리는 중 (팔은 마지막 목표 유지)
        elif result == COLOR_NONE:
            retry += 1
            if retry >= MAX_DETECT_RETRY:
                print(f"[DETECT] {MAX_DETECT_RETRY}회 실패 → 이번 큐브 건너뜀")
                task.park(answer)
                retry = 0
                controller.start(steps_home())
                state = STATE_HOME
            else:
                link.begin_detect()                    # 같은 자세에서 다시 기다림
        else:
            color, retry = result, 0
            ok = color == answer
            stats["correct"] += ok
            print(f"[DETECT] {COLOR_NAMES[color]} {'(정답)' if ok else f'(오답, 실제 {COLOR_NAMES[answer]})'}")
            controller.start(steps_pick(angle))
            state = STATE_PICK

    elif state == STATE_PICK:
        if run_steps(current_arm):
            z = task.cube_position(answer)[2]
            if z < LIFT_CHECK_Z:
                print(f"[PICK] 집기 실패 — 큐브 z {z:.3f} m (기준 {LIFT_CHECK_Z:.3f}) → 큐브 치우고 홈")
                controller.start([("그리퍼 열기", "gripper", "open")] + steps_home())
                task.park(answer)
                state = STATE_HOME
            else:
                stats["picked"] += 1
                controller.start(steps_place(color))
                state = STATE_PLACE

    elif state == STATE_PLACE:
        if run_steps(current_arm):
            pos = task.cube_position(answer)
            target = polar(MARKER_ANGLE[color])
            err = float(np.linalg.norm(pos[:2] - target[:2]))
            ok = err < PLACE_TOL
            stats["placed"] += ok
            print(f"[PLACE] {COLOR_NAMES[color]} 마커 {'성공' if ok else '벗어남'} — 오차 {err * 100:.1f} cm")
            controller.start(steps_home())
            state = STATE_HOME

    elif state == STATE_HOME:
        if run_steps(current_arm):
            print(f"[결과] 감지 {stats['correct']}/{stats['cycle']} | 집기 {stats['picked']} | "
                  f"놓기 {stats['placed']}")
            state = STATE_SPAWN

    link.set_state(state)

# ============================================================
# 4. 종료
# ============================================================
link.shutdown()
simulation_app.close()