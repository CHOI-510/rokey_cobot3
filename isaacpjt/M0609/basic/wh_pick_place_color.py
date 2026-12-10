"""L6 + L7: ROS2 색상 분류 Pick & Place (Isaac Sim PC A).
실행: isaac_python pick_place_color.py [--scene-usd 기존_장면.usd]
      --repeat: 완료 후 큐브를 다시 배치하여 반복
      --camera-prim: 자동 카메라 선택 대신 명시적 카메라 경로
"""
from pathlib import Path
import argparse
import os
import time

parser = argparse.ArgumentParser()
parser.add_argument('--robot-usd', type=Path, default=Path(__file__).resolve().parents[1] / 'robot' / 'm0609_rg2_d455.usd')
parser.add_argument('--scene-usd', type=Path)
parser.add_argument('--camera-prim')
parser.add_argument('--repeat', action='store_true')
args = parser.parse_args()

# 1. 앱 시작 (Isaac 모듈보다 먼저)
from isaacsim import SimulationApp
simulation_app = SimulationApp({'headless': False})

# 2. 모듈 import 및 ROS2 bridge 활성화
import numpy as np
import omni.kit.commands
import omni.usd
import omni.graph.core as og
from pxr import UsdGeom, Sdf
from isaacsim.core.api import World
from isaacsim.core.api.controllers import BaseController
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator

enable_extension('isaacsim.ros2.bridge')
simulation_app.update()

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import Int32
except ImportError as exc:
    simulation_app.close()
    raise RuntimeError('rclpy 로딩 실패: Isaac Sim에 맞는 isaac_ros 환경을 먼저 적용하세요.') from exc

# 3. 파라미터 (L6/L7의 기존 자세와 크기 유지)
ROBOT_PRIM = '/World/m0609_rg2_d455'
GRIPPER_PRIM = ROBOT_PRIM + '/gripper_body'
ARM_JOINTS = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
HOME_DEG = [0, 0, 90, 0, 90, 0]
ABOVE_DEG = [0, 12, 83, 0, 85, 0]
PICK_DEG = [0, 18, 101, 0, 61, 0]
# Wrist camera가 큐브를 바라보는 자세. 필요한 경우 이 값만 보정.
SCAN_DEG = ABOVE_DEG.copy()
CUBE_SIZE = 0.0515
PICK_RADIUS = 0.45
PICK_ANGLE_RANGE = (-20.0, 20.0)
PLACE_ANGLES = {1: -45.0, 2: 45.0}
COLORS = {1: np.array([0., 0., 1.]), 2: np.array([0., 1., 0.])}
COLOR_NAMES = {1: 'BLUE', 2: 'GREEN'}
TOLERANCE_DEG = 1.0
ARM_STABLE_FRAMES = 8
GRIPPER_FRAMES = 60
SETTLE_FRAMES = 45
COLOR_STABLE_COUNT = 3
COLOR_TIMEOUT_SEC = 30.0
ARM_TIMEOUT_SEC = 20.0  # 시뮬레이션 시간 기준
MIN_LIFT = 0.035
PLACE_XY_TOLERANCE = 0.065
MAX_PICK_DRIFT = 0.015
RGB_TOPIC = '/rgb'
COLOR_TOPIC = '/color_id'


def polar_position(angle):
    angle = np.radians(angle)
    return np.array([PICK_RADIUS*np.cos(angle), PICK_RADIUS*np.sin(angle), CUBE_SIZE/2])


def yaw_pose(template, xy):
    # L6 atan2 + L7 교시 자세. 반경을 유지하므로 joint_1만 변경.
    target = np.array(template, dtype=float)
    target[0] = np.degrees(np.arctan2(xy[1], xy[0]))
    return target


def cube_orientation(angle):
    half = np.radians(angle) / 2
    return np.array([np.cos(half), 0., 0., np.sin(half)])


# 4. ROS2 수신 및 카메라 그래프
class ColorReceiver(Node):
    def __init__(self):
        super().__init__('m0609_pick_place_color')
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(Int32, COLOR_TOPIC, self.on_color, qos)
        self.disarm()

    def disarm(self):
        self.enabled = False
        self.last = 0
        self.count = 0
        self.result = None

    def arm(self):
        self.disarm()
        self.enabled = True

    def on_color(self, msg):
        if not self.enabled or self.result is not None:
            return
        value = int(msg.data)
        if value not in COLORS:
            self.last, self.count = 0, 0
            return
        self.count = self.count + 1 if self.last == value else 1
        self.last = value
        if self.count >= COLOR_STABLE_COUNT:
            self.result = value
            self.enabled = False


def ensure_rgb_graph(stage):
    # 기존 저장된 그래프의 /rgb 발행이 있으면 중복 생성하지 않는다.
    for prim in stage.Traverse():
        topic = prim.GetAttribute('inputs:topicName')
        if topic and str(topic.Get()).strip('/') == 'rgb':
            node_type = prim.GetAttribute('node:type')
            kind = str(node_type.Get()) if node_type else ''
            if 'CameraHelper' in kind or 'PublishImage' in kind:
                print('[CAMERA] 기존 RGB Action Graph 재사용:', prim.GetPath())
                return
    cameras = [str(p.GetPath()) for p in stage.Traverse()
               if p.IsA(UsdGeom.Camera) and str(p.GetPath()).startswith(ROBOT_PRIM + '/')]
    if args.camera_prim:
        camera = args.camera_prim
    else:
        preferred = [p for p in cameras if any(k in p.lower() for k in ('rgb', 'color'))
                     and not any(k in p.lower() for k in ('depth', 'infra'))]
        if len(preferred) == 1:
            camera = preferred[0]
        elif len(cameras) == 1:
            camera = cameras[0]
        else:
            raise RuntimeError(f'Wrist Camera 선택 필요. 후보: {cameras}. --camera-prim 경로 지정')
    if not stage.GetPrimAtPath(camera).IsA(UsdGeom.Camera):
        raise RuntimeError(f'카메라 Prim이 아님: {camera}')
    graph = '/World/ColorSortingRGBGraph'
    # Isaac Sim 5.x ROS2 OmniGraph 노드 이름 사용.
    k = og.Controller.Keys
    og.Controller.edit({'graph_path': graph, 'evaluator_name': 'execution'}, {
        k.CREATE_NODES: [
            ('Tick', 'omni.graph.action.OnPlaybackTick'),
            ('Context', 'isaacsim.ros2.bridge.ROS2Context'),
            ('Render', 'isaacsim.core.nodes.IsaacCreateRenderProduct'),
            ('RGB', 'isaacsim.ros2.bridge.ROS2CameraHelper'),
        ],
        k.CONNECT: [
            ('Tick.outputs:tick', 'Render.inputs:execIn'),
            ('Render.outputs:execOut', 'RGB.inputs:execIn'),
            ('Render.outputs:renderProductPath', 'RGB.inputs:renderProductPath'),
            ('Context.outputs:context', 'RGB.inputs:context'),
        ],
        k.SET_VALUES: [
            ('Context.inputs:useDomainIDEnvVar', True),
            ('Render.inputs:cameraPrim', [Sdf.Path(camera)]),
            ('Render.inputs:width', 640), ('Render.inputs:height', 480),
            ('RGB.inputs:type', 'rgb'), ('RGB.inputs:topicName', RGB_TOPIC),
            ('RGB.inputs:frameId', 'wrist_camera'),
        ],
    })
    print('[CAMERA] /rgb 그래프 생성:', camera)


# 5. Task (L7의 환경/그리퍼 구조 유지)
class PickEnvTask(BaseTask):
    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        stage = omni.usd.get_context().get_stage()
        if not args.scene_usd:
            scene.add_default_ground_plane()
        if not stage.GetPrimAtPath(ROBOT_PRIM).IsValid():
            if not args.robot_usd.is_file():
                raise FileNotFoundError(args.robot_usd)
            add_reference_to_stage(usd_path=str(args.robot_usd), prim_path=ROBOT_PRIM)
        gripper = ParallelGripper(end_effector_prim_path=GRIPPER_PRIM,
            joint_prim_names=['finger_joint'], joint_opened_positions=np.array([0.0]),
            joint_closed_positions=np.array([1.0]), use_mimic_joints=True)
        self.robot = scene.add(SingleManipulator(prim_path=ROBOT_PRIM, name='m0609',
            end_effector_prim_path=GRIPPER_PRIM, gripper=gripper))
        self.cubes = {}
        for cid in COLORS:
            self.cubes[cid] = scene.add(DynamicCuboid(
                prim_path=f'/World/SortingCube{cid}', name=f'sorting_cube_{cid}',
                position=self.park_position(cid), size=1.0,
                scale=np.array([CUBE_SIZE]*3), color=COLORS[cid]))
            marker = polar_position(PLACE_ANGLES[cid]); marker[2] = 0.001
            scene.add(VisualCuboid(prim_path=f'/World/SortingMarker{cid}',
                name=f'sorting_marker_{cid}', position=marker,
                size=1.0, scale=np.array([0.10, 0.10, 0.002]), color=COLORS[cid]))
        self._task_objects[self.robot.name] = self.robot
        for cube in self.cubes.values():
            self._task_objects[cube.name] = cube

    @staticmethod
    def park_position(cid):
        return np.array([-1.25, (cid-1.5)*0.25, CUBE_SIZE/2])

    @staticmethod
    def relocate(cube, pos, angle=0.0):
        cube.set_world_pose(position=pos, orientation=cube_orientation(angle))
        cube.set_linear_velocity(np.zeros(3))
        cube.set_angular_velocity(np.zeros(3))

    def spawn(self):
        # 두 큐브 중 무작위로 하나만 작업 영역에 배치. 색상 ID는 모션 분기에 사용하지 않는다.
        self.active_id = int(np.random.choice([1, 2]))
        self.spawn_angle = float(np.random.uniform(*PICK_ANGLE_RANGE))
        for cid, cube in self.cubes.items():
            if cid == self.active_id:
                self.relocate(cube, polar_position(self.spawn_angle), self.spawn_angle)
            else:
                self.relocate(cube, self.park_position(cid))
        print(f'[SPAWN] angle={self.spawn_angle:.1f} deg, r={PICK_RADIUS:.2f}m')

    def post_reset(self):
        home = np.zeros(self.robot.num_dof)
        for name, angle in zip(ARM_JOINTS, np.radians(HOME_DEG)):
            home[self.robot.get_dof_index(name)] = angle
        self.robot.set_joint_positions(home)
        self.robot.set_joint_velocities(np.zeros(self.robot.num_dof))
        self.robot.gripper.set_joint_positions(self.robot.gripper.joint_opened_positions)
        self.spawn()

    def get_observations(self):
        return {'joint_positions': self.robot.get_joint_positions(),
                'cube_position': self.cubes[self.active_id].get_world_pose()[0]}


# 6. Controller (L7 단계 기반 제어 + L6 atan2 + ROS 분기)
class StepController(BaseController):
    def __init__(self, gripper, arm_indices, receiver):
        super().__init__('color_step_controller')
        self.gripper, self.arm_indices, self.receiver = gripper, arm_indices, receiver
        self.reset()

    def reset(self):
        self.receiver.disarm()
        self.steps = [('안정화', 'wait', SETTLE_FRAMES), ('스캔 준비', 'prepare', None)]
        self.step = self.frames = self.stable = 0
        self.started = None
        self.failed = False
        self.detected = None
        self.pick_pos = None

    def is_done(self):
        return self.step >= len(self.steps)

    def advance(self):
        print('[DONE]', self.steps[self.step][0])
        self.step += 1
        self.frames = self.stable = 0
        self.started = None

    def fail(self, reason):
        self.receiver.disarm()
        self.failed = True
        print('[ERROR]', reason, '| 모션 중지. Stop -> Play로 재시작')

    def forward(self, current_arm, cube_pos, sim_time):
        if self.failed or self.is_done():
            return None
        name, kind, value = self.steps[self.step]
        if self.frames == 0:
            self.started = sim_time
            print('[STEP]', name)
        self.frames += 1
        if kind == 'wait':
            if self.frames >= value:
                self.advance()
        elif kind == 'prepare':
            self.pick_pos = np.array(cube_pos, dtype=float).copy()
            if abs(np.linalg.norm(self.pick_pos[:2])-PICK_RADIUS) > MAX_PICK_DRIFT:
                self.fail('큐브 반경이 기존 L7 파지 가능 위치를 벗어남')
                return None
            self.above = yaw_pose(ABOVE_DEG, self.pick_pos)
            self.pick = yaw_pose(PICK_DEG, self.pick_pos)
            self.scan = yaw_pose(SCAN_DEG, self.pick_pos)
            self.steps.extend([('큐브 방향으로 회전', 'arm', yaw_pose(HOME_DEG, self.pick_pos)),
                ('그리퍼 열기', 'gripper', 'open'), ('카메라 스캔 자세', 'arm', self.scan),
                ('카메라 안정화', 'wait', SETTLE_FRAMES), ('색상 수신 대기', 'color', None)])
            self.advance()
        elif kind == 'color':
            if self.frames == 1:
                self.receiver.arm()
                self.color_start = time.monotonic()
            if self.receiver.result is not None:
                self.detected = self.receiver.result
                if np.linalg.norm(cube_pos[:2]-self.pick_pos[:2]) > MAX_PICK_DRIFT:
                    self.fail('스캔 중 큐브가 이동함')
                    return None
                self.target = polar_position(PLACE_ANGLES[self.detected])
                place_above = yaw_pose(ABOVE_DEG, self.target)
                place_pick = yaw_pose(PICK_DEG, self.target)
                print(f'[VISION] {self.detected}: {COLOR_NAMES[self.detected]}, target={self.target.round(4)}')
                self.steps.extend([('큐브 위로', 'arm', self.above), ('내려가기', 'arm', self.pick),
                    ('그리퍼 닫기', 'gripper', 'close'), ('들어 올리기', 'arm', self.above),
                    ('파지 검증', 'lift_check', None), ('색상 마커 위로 이동', 'arm', place_above),
                    ('내려놓기', 'arm', place_pick), ('그리퍼 열기', 'gripper', 'open'),
                    ('올라가기', 'arm', place_above), ('배치 안정화', 'wait', SETTLE_FRAMES),
                    ('배치 검증', 'place_check', None), ('회전 전 안전 자세', 'arm', yaw_pose(HOME_DEG, self.target)),
                    ('HOME 복귀', 'arm', HOME_DEG)])
                self.advance()
            elif time.monotonic()-self.color_start > COLOR_TIMEOUT_SEC:
                self.fail('/color_id 수신 시간 초과. /rgb와 비전 노드 확인')
        elif kind == 'arm':
            value = np.asarray(value)
            action = ArticulationAction(joint_positions=np.radians(value), joint_indices=self.arm_indices)
            close = np.max(np.abs(np.degrees(current_arm)-value)) < TOLERANCE_DEG
            self.stable = self.stable+1 if close else 0
            if self.stable >= ARM_STABLE_FRAMES:
                self.advance()
            elif sim_time-self.started > ARM_TIMEOUT_SEC:
                self.fail(f'관절 목표 도달 실패: {name}')
                return None
            return action
        elif kind == 'gripper':
            action = self.gripper.forward(action=value)
            if self.frames >= GRIPPER_FRAMES:
                self.advance()
            return action
        elif kind == 'lift_check':
            if cube_pos[2] < self.pick_pos[2]+MIN_LIFT:
                self.fail('큐브가 들어 올려지지 않음 (그리퍼/접촉 확인)')
            else:
                self.advance()
        elif kind == 'place_check':
            error = np.linalg.norm(cube_pos[:2]-self.target[:2])
            if error > PLACE_XY_TOLERANCE or abs(cube_pos[2]-CUBE_SIZE/2) > 0.035:
                self.fail(f'배치 실패: XY 오차 {error:.3f}m, Z={cube_pos[2]:.3f}m')
            else:
                print(f'[PLACE] XY 오차 {error:.3f}m')
                self.advance()
        return None


# 7. 등록 및 메인 루프 (Stop -> Play 초기화 유지)
receiver = None
try:
    if args.scene_usd:
        if not args.scene_usd.is_file():
            raise FileNotFoundError(args.scene_usd)
        from isaacsim.core.utils.stage import open_stage
        open_stage(str(args.scene_usd.resolve()))
        simulation_app.update()
    world = World(stage_units_in_meters=1.0, physics_dt=1/120, rendering_dt=1/60)
    omni.kit.commands.execute('SetLightingMenuModeCommand', lighting_mode='Default')
    task = PickEnvTask(name='pick_env')
    world.add_task(task)
    # add_task는 첫 reset에서 장면을 구성한다.
    world.reset()
    ensure_rgb_graph(omni.usd.get_context().get_stage())
    rclpy.init(args=[])
    receiver = ColorReceiver()
    robot = task.robot
    arm = [robot.get_dof_index(name) for name in ARM_JOINTS]
    controller = StepController(robot.gripper, arm, receiver)
    reset_needed = False
    reported = False
    print('[ROS] ROS_DOMAIN_ID=', os.environ.get('ROS_DOMAIN_ID', '0 (default)'))
    print('[ROS] /rgb -> PC B -> /color_id')
    while simulation_app.is_running() and rclpy.ok():
        world.step(render=True)
        rclpy.spin_once(receiver, timeout_sec=0.0)
        if world.is_stopped():
            reset_needed = True
            receiver.disarm()
        if not world.is_playing():
            continue
        if reset_needed:
            world.reset()
            controller.reset()
            reported = reset_needed = False
            print('[RESET] 처음부터 다시 시작')
        obs = world.get_observations()
        action = controller.forward(obs['joint_positions'][arm], obs['cube_position'], world.current_time)
        if action is not None:
            robot.apply_action(action)
        if controller.is_done() and not reported:
            actual = task.active_id  # 결과 검증에만 사용, 분기에는 사용하지 않음
            print('[RESULT]', '분류 성공' if actual == controller.detected else '색상 오분류',
                  'actual=', COLOR_NAMES[actual], 'vision=', COLOR_NAMES[controller.detected])
            reported = True
            if args.repeat:
                task.spawn()
                controller.reset()
                reported = False
finally:
    if receiver is not None:
        receiver.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    simulation_app.close()
