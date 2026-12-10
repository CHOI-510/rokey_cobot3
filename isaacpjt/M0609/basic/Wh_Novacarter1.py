import math
import time
import csv
from pathlib import Path
from datetime import datetime

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.signals import SignalHandlerOptions
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult


# ==========================================================
# 1. 설정값
# ==========================================================

INITIAL_POSE = (-6.0, -1.0, 180.0)
SET_INITIAL_POSE = True

# X, Y, Yaw(각도)
WAYPOINTS = [
    (1.0, 0.0, 90.0),
    (2.0, -1.0, 90.0),
    (1.5, 1.0, 90.0),
]

CAMERA_TOPIC = '/front_stereo_camera/left/image_raw'  # 카메라 영상 토픽
REPEAT_COUNT = 1      # 0이면 무한 반복
SETTLE_TIME = 1.0    # 도착 후 정지 대기 시간
PHOTO_TIMEOUT = 10.0
NAV_TIMEOUT = 180.0

SAVE_DIR = Path.home() / 'nova_carter_patrol'


# ==========================================================
# 2. 오일러 각도 -> 쿼터니언 변환
# ==========================================================

def get_quaternion_from_euler(roll, pitch, yaw):

    qx = math.sin(roll/2)*math.cos(pitch/2)*math.cos(yaw/2) - math.cos(roll/2)*math.sin(pitch/2)*math.sin(yaw/2)

    qy = math.cos(roll/2)*math.sin(pitch/2)*math.cos(yaw/2) + math.sin(roll/2)*math.cos(pitch/2)*math.sin(yaw/2)

    qz = math.cos(roll/2)*math.cos(pitch/2)*math.sin(yaw/2) - math.sin(roll/2)*math.sin(pitch/2)*math.cos(yaw/2)

    qw = math.cos(roll/2)*math.cos(pitch/2)*math.cos(yaw/2) + math.sin(roll/2)*math.sin(pitch/2)*math.sin(yaw/2)

    return [qx, qy, qz, qw]


# ==========================================================
# 3. 목표 위치 생성
# ==========================================================

def create_pose(navigator, x, y, yaw_deg):

    pose = PoseStamped()

    pose.header.frame_id = 'map'
    pose.header.stamp = navigator.get_clock().now().to_msg()

    pose.pose.position.x = float(x)
    pose.pose.position.y = float(y)

    q = get_quaternion_from_euler(
        0, 0, math.radians(yaw_deg)
    )

    pose.pose.orientation.x = q[0]
    pose.pose.orientation.y = q[1]
    pose.pose.orientation.z = q[2]
    pose.pose.orientation.w = q[3]

    return pose


def print_final_pose(pose_msg):

    if pose_msg is None:
        return

    pos = pose_msg.pose.position
    ori = pose_msg.pose.orientation

    yaw = math.atan2(
        2 * (ori.w * ori.z + ori.x * ori.y),
        1 - 2 * (ori.y * ori.y + ori.z * ori.z)
    )

    print(
        f'마지막 주행 피드백: '
        f'X={pos.x:.3f}, Y={pos.y:.3f}, '
        f'방향={math.degrees(yaw):.1f}°'
    )


# ==========================================================
# 4. 카메라 영상 수신 및 사진 촬영
# ==========================================================

class PatrolCamera(Node):

    def __init__(self):

        super().__init__('patrol_camera')

        self.declare_parameter('camera_topic', CAMERA_TOPIC)
        self.topic = self.get_parameter('camera_topic').value

        self.bridge = CvBridge()

        self.image = None
        self.received_at = None


    def image_callback(self, msg):

        self.image = msg
        self.received_at = datetime.now().astimezone()


    def capture(self, file_path):

        self.image = None
        self.received_at = None

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )

        # 도착한 이후부터 새로운 카메라 영상 수신
        sub = self.create_subscription(
            Image,
            self.topic,
            self.image_callback,
            qos
        )

        try:

            deadline = time.monotonic() + PHOTO_TIMEOUT

            while (
                self.image is None
                and time.monotonic() < deadline
                and rclpy.ok()
            ):

                rclpy.spin_once(self, timeout_sec=0.1)

            if self.image is None:

                raise TimeoutError(
                    f'카메라 영상 미수신: {self.topic}'
                )

            frame = self.bridge.imgmsg_to_cv2(
                self.image,
                desired_encoding='bgr8'
            )

            # 사진 저장
            if not cv2.imwrite(str(file_path), frame):

                raise IOError(
                    f'사진 저장 실패: {file_path}'
                )

            stamp = self.image.header.stamp

            return (
                self.received_at.isoformat(
                    timespec='milliseconds'
                ),
                f'{stamp.sec}.{stamp.nanosec:09d}'
            )

        finally:

            self.destroy_subscription(sub)


# ==========================================================
# 5. 메인 주행 로직
# ==========================================================

def main():

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    nav = BasicNavigator()
    camera = PatrolCamera()

    moving = False

    try:

        # 순찰 기록 저장 폴더 생성
        run_dir = SAVE_DIR / datetime.now().strftime(
            '%Y%m%d_%H%M%S_%f'
        )

        run_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        # 출발점 설정
        if SET_INITIAL_POSE:

            nav.setInitialPose(
                create_pose(nav, *INITIAL_POSE)
            )

        nav.waitUntilNav2Active()

        print(f'순찰 시작')
        print(f'카메라: {camera.topic}')
        print(f'저장 위치: {run_dir}')

        # CSV 파일 생성
        with (run_dir / 'patrol_log.csv').open(
            'w',
            newline='',
            encoding='utf-8-sig'
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                'cycle',
                'point',
                'goal_x',
                'goal_y',
                'goal_yaw_deg',
                'arrival_time',
                'photo_received_time',
                'image_stamp',
                'feedback_x',
                'feedback_y',
                'photo',
                'status'
            ])

            f.flush()

            cycle = 1

            # ==========================================
            # 반복 순찰
            # ==========================================

            while rclpy.ok() and (
                REPEAT_COUNT == 0
                or cycle <= REPEAT_COUNT
            ):

                for number, (x, y, yaw) in enumerate(
                    WAYPOINTS, start=1
                ):

                    print(
                        f'\n[{cycle}회차 / {number}번] '
                        f'이동 시작: ({x}, {y}, {yaw}°)'
                    )

                    goal = create_pose(nav, x, y, yaw)

                    previous_feedback = nav.getFeedback()
                    last_pose = None
                    timed_out = False

                    # 목표 지점 이동
                    moving = nav.goToPose(goal)

                    if moving:

                        started = time.monotonic()

                        while not nav.isTaskComplete():

                            feedback = nav.getFeedback()

                            if (
                                feedback is not None
                                and feedback is not previous_feedback
                            ):

                                last_pose = feedback.current_pose

                                print(
                                    f'남은 거리: '
                                    f'{feedback.distance_remaining:.2f} m'
                                )

                            if (
                                time.monotonic() - started > NAV_TIMEOUT
                                and not timed_out
                            ):

                                print('주행 시간 초과: 취소 요청')

                                nav.cancelTask()
                                timed_out = True

                            time.sleep(
                                0.2 if timed_out else 0.5
                            )

                        moving = False

                        feedback = nav.getFeedback()

                        if (
                            feedback is not None
                            and feedback is not previous_feedback
                        ):

                            last_pose = feedback.current_pose

                        result = nav.getResult()

                        if timed_out:
                            status = 'NAV_TIMEOUT'

                        elif result == TaskResult.SUCCEEDED:
                            status = 'SUCCESS'

                        elif result == TaskResult.CANCELED:
                            status = 'CANCELED'

                        else:
                            status = 'NAV_FAILED'

                    else:

                        status = 'GOAL_REJECTED'


                    fx = (
                        last_pose.pose.position.x
                        if last_pose is not None else ''
                    )

                    fy = (
                        last_pose.pose.position.y
                        if last_pose is not None else ''
                    )

                    arrival = ''
                    photo_time = ''
                    image_stamp = ''
                    photo = ''

                    # ==================================
                    # 목표 지점 도착 성공
                    # ==================================

                    if status == 'SUCCESS':

                        arrival = datetime.now().astimezone().isoformat(
                            timespec='milliseconds'
                        )

                        print(f'{number}번 도착: {arrival}')

                        print_final_pose(last_pose)

                        # 로봇 정지 후 사진 촬영
                        time.sleep(SETTLE_TIME)

                        name = (
                            f'cycle_{cycle:03d}_'
                            f'point_{number:02d}_'
                            f'{datetime.now():%Y%m%d_%H%M%S_%f}.jpg'
                        )

                        try:

                            photo_time, image_stamp = camera.capture(
                                run_dir / name
                            )

                            photo = name

                            print(f'사진 저장 완료: {name}')

                        except Exception as exc:

                            status = 'PHOTO_FAILED'

                            print(f'사진 촬영 실패: {exc}')

                    # ==================================
                    # 시간 및 위치 기록
                    # ==================================

                    writer.writerow([
                        cycle,
                        number,
                        x,
                        y,
                        yaw,
                        arrival,
                        photo_time,
                        image_stamp,
                        fx,
                        fy,
                        photo,
                        status
                    ])

                    f.flush()

                    if status != 'SUCCESS':

                        print(f'순찰 중단: {status}')

                        return

                print(f'\n{cycle}회차 순찰 및 기록 완료!')

                cycle += 1

        print(f'전체 순찰 완료: {run_dir}')

    except KeyboardInterrupt:

        print('\n사용자 요청으로 순찰 종료')

    finally:

        if moving and rclpy.ok():

            nav.cancelTask()

        camera.destroy_node()
        nav.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':

    main()