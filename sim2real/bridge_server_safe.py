from __future__ import annotations

import argparse
import csv
import json
import math
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5005
DEFAULT_SERIAL_PORT = "/dev/ttyAMA0"
DEFAULT_BAUD = 115200
DEFAULT_MAX_SPEED = 100
DEFAULT_BUFFER_SIZE = 4096
DEFAULT_SERVO_PIN = 18
DEFAULT_OPEN_ANGLE = 30
DEFAULT_CLOSE_ANGLE = 130
DEFAULT_PWM_HZ = 50
DEFAULT_SERVO_SETTLE_SECONDS = 0.8
DEFAULT_EE_LOG_DIR = "logs/real_ee_bridge"
DEFAULT_TCP_OFFSET_MM = [0.0, 0.0, 75.0]

ANGLE_COLUMNS = [f"angle_j{index}" for index in range(1, 7)]
TARGET_COLUMNS = [f"target_j{index}" for index in range(1, 7)]
COORD_COLUMNS = ["coord_x", "coord_y", "coord_z", "coord_rx", "coord_ry", "coord_rz"]
RAW_COORD_COLUMNS = [
    "raw_coord_x",
    "raw_coord_y",
    "raw_coord_z",
    "raw_coord_rx",
    "raw_coord_ry",
    "raw_coord_rz",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple UDP bridge from laptop to MyCobot."
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--serial-port", default=DEFAULT_SERIAL_PORT)
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--max-speed", type=int, default=DEFAULT_MAX_SPEED)
    parser.add_argument(
        "--gpio-gripper",
        action="store_true",
        help="Use Raspberry Pi GPIO PWM servo for SET_GRIPPER instead of pymycobot.",
    )
    parser.add_argument("--servo-pin", type=int, default=DEFAULT_SERVO_PIN)
    parser.add_argument("--open-angle", type=float, default=DEFAULT_OPEN_ANGLE)
    parser.add_argument("--close-angle", type=float, default=DEFAULT_CLOSE_ANGLE)
    parser.add_argument(
        "--servo-settle", type=float, default=DEFAULT_SERVO_SETTLE_SECONDS
    )
    parser.add_argument(
        "--ee-log-path",
        default=DEFAULT_EE_LOG_DIR,
        help=(
            "Directory or .csv file path for real end-effector coord logs. "
            "Default creates a timestamped CSV under logs/real_ee_bridge."
        ),
    )
    parser.add_argument(
        "--ee-log-delay",
        type=float,
        default=0.0,
        help="Seconds to wait after SET_ANGLES before reading/logging robot coords.",
    )
    parser.add_argument(
        "--no-ee-log",
        action="store_true",
        help="Disable per-SET_ANGLES end-effector coord logging.",
    )
    parser.add_argument(
        "--tcp-offset-mm",
        nargs=3,
        type=float,
        default=DEFAULT_TCP_OFFSET_MM,
        metavar=("X", "Y", "Z"),
        help="Tool/TCP offset from reported flange coords in millimeters.",
    )
    parser.add_argument(
        "--no-rotate-tcp-offset",
        action="store_true",
        help="Add TCP offset directly in world axes instead of rotating by reported rx/ry/rz.",
    )
    return parser.parse_args()


def send_json(sock: socket.socket, addr, payload: dict) -> None:
    sock.sendto(json.dumps(payload).encode(), addr)


def sanitize_speed(speed: int | float, max_speed: int) -> int:
    return max(1, min(int(speed), int(max_speed)))


def rotate_xyz_euler_deg(vector: list[float], rx: float, ry: float, rz: float) -> list[float]:
    ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    x, y, z = vector

    # R = Rz * Ry * Rx, using MyCobot's reported rx/ry/rz attitude as degrees.
    x1, y1, z1 = x, cx * y - sx * z, sx * y + cx * z
    x2, y2, z2 = cy * x1 + sy * z1, y1, -sy * x1 + cy * z1
    return [cz * x2 - sz * y2, sz * x2 + cz * y2, z2]


def apply_tcp_offset(
    coords: list[float],
    offset_mm: list[float],
    *,
    rotate_offset: bool,
) -> list[float]:
    offset = [float(value) for value in offset_mm]
    if rotate_offset:
        offset = rotate_xyz_euler_deg(offset, coords[3], coords[4], coords[5])
    corrected = [float(value) for value in coords]
    corrected[0] += offset[0]
    corrected[1] += offset[1]
    corrected[2] += offset[2]
    return corrected


def get_robot_state(
    mc: Any,
    *,
    tcp_offset_mm: list[float],
    rotate_tcp_offset: bool,
) -> tuple[list[float], list[float], list[float]]:
    angles = mc.get_angles()
    raw_coords = mc.get_coords()
    if not isinstance(angles, list) or len(angles) != 6:
        raise ValueError(f"Invalid robot joint state: {angles}")
    if not isinstance(raw_coords, list) or len(raw_coords) != 6:
        raise ValueError(f"Invalid robot Cartesian state: {raw_coords}")
    angles = [float(value) for value in angles]
    raw_coords = [float(value) for value in raw_coords]
    coords = apply_tcp_offset(
        raw_coords,
        tcp_offset_mm,
        rotate_offset=rotate_tcp_offset,
    )
    return angles, coords, raw_coords


def parse_angles_payload(payload: dict) -> tuple[list[float], int, int | None]:
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError("SET_ANGLES data harus berupa object.")

    angles = data.get("angles")
    speed = data.get("speed", 20)
    seq = data.get("seq")

    if not isinstance(angles, list) or len(angles) != 6:
        raise ValueError("SET_ANGLES membutuhkan 6 joint angles.")

    return [float(angle) for angle in angles], int(speed), seq


def parse_gripper_payload(payload: dict) -> tuple[int, int]:
    data = payload.get("data")
    if isinstance(data, dict):
        state = int(data.get("state", 0))
        speed = int(data.get("speed", 50))
    else:
        state = int(data)
        speed = 50

    if state not in (0, 1):
        raise ValueError("SET_GRIPPER state harus 0 atau 1.")
    return state, speed


class EEPositionLogger:
    def __init__(self, path_arg: str | Path):
        path = Path(path_arg).expanduser()
        if path.suffix.lower() != ".csv":
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            path = path / f"ee_positions_{stamp}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)

        self.path = path
        self.step = 0
        self.file = path.open("a", newline="", encoding="utf-8")
        self.fieldnames = [
            "timestamp",
            "step",
            "seq",
            "speed",
            *TARGET_COLUMNS,
            *ANGLE_COLUMNS,
            *RAW_COORD_COLUMNS,
            *COORD_COLUMNS,
            "ok",
            "error",
        ]
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)
        if path.stat().st_size == 0:
            self.writer.writeheader()
            self.file.flush()

    def log_set_angles(
        self,
        *,
        seq: int | None,
        speed: int,
        target_angles: list[float],
        actual_angles: list[float] | None,
        coords: list[float] | None,
        raw_coords: list[float] | None,
        error: str = "",
    ) -> None:
        self.step += 1
        row: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "step": self.step,
            "seq": "" if seq is None else seq,
            "speed": speed,
            "ok": not bool(error),
            "error": error,
        }
        for column, value in zip(TARGET_COLUMNS, target_angles):
            row[column] = float(value)
        for column, value in zip(ANGLE_COLUMNS, actual_angles or []):
            row[column] = float(value)
        for column, value in zip(RAW_COORD_COLUMNS, raw_coords or []):
            row[column] = float(value)
        for column, value in zip(COORD_COLUMNS, coords or []):
            row[column] = float(value)
        self.writer.writerow(row)
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class GripperController:
    def __init__(
        self,
        mc: Any,
        *,
        use_gpio: bool,
        servo_pin: int,
        open_angle: float,
        close_angle: float,
        settle_seconds: float,
    ):
        self.mc = mc
        self.use_gpio = bool(use_gpio)
        self.servo_pin = int(servo_pin)
        self.open_angle = float(open_angle)
        self.close_angle = float(close_angle)
        self.settle_seconds = float(settle_seconds)
        self._gpio = None
        self._pwm = None

        if self.use_gpio:
            import RPi.GPIO as GPIO

            self._gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.servo_pin, GPIO.OUT)
            self._pwm = GPIO.PWM(self.servo_pin, DEFAULT_PWM_HZ)
            self._pwm.start(0)

    @staticmethod
    def angle_to_duty(angle: float) -> float:
        return 2.5 + (float(angle) / 18.0)

    def _move_gpio_servo(self, angle: float) -> None:
        if self._pwm is None:
            raise RuntimeError("GPIO PWM gripper belum diinisialisasi.")
        duty = self.angle_to_duty(angle)
        print(f"GPIO gripper angle={angle:.1f} duty={duty:.2f}")
        self._pwm.ChangeDutyCycle(duty)
        time.sleep(max(0.0, self.settle_seconds))
        self._pwm.ChangeDutyCycle(0)

    def set_state(self, state: int, speed: int) -> None:
        if self.use_gpio:
            angle = self.close_angle if int(state) == 1 else self.open_angle
            self._move_gpio_servo(angle)
            return

        self.mc.set_gripper_state(state, speed)
        self.mc.set_gripper_state(state, speed)

    def cleanup(self) -> None:
        if self._pwm is not None:
            self._pwm.stop()
        if self._gpio is not None:
            self._gpio.cleanup()


def main() -> None:
    args = parse_args()

    from pymycobot import MyCobot280

    mc = MyCobot280(args.serial_port, args.baud)
    gripper = GripperController(
        mc,
        use_gpio=args.gpio_gripper,
        servo_pin=args.servo_pin,
        open_angle=args.open_angle,
        close_angle=args.close_angle,
        settle_seconds=args.servo_settle,
    )
    ee_logger = None if args.no_ee_log else EEPositionLogger(args.ee_log_path)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))

    print(
        "Simple bridge active "
        f"[udp={args.host}:{args.port} serial={args.serial_port} baud={args.baud} "
        f"gripper={'gpio' if args.gpio_gripper else 'pymycobot'}]"
    )
    if ee_logger is not None:
        print(f"EE coord log: {ee_logger.path}")
    print(
        "TCP offset mm: "
        f"{[float(value) for value in args.tcp_offset_mm]} "
        f"rotate={not args.no_rotate_tcp_offset}"
    )

    try:
        while True:
            raw_data, addr = sock.recvfrom(DEFAULT_BUFFER_SIZE)
            cmd = None

            try:
                payload = json.loads(raw_data.decode())
                cmd = payload.get("command")

                if cmd == "GET_STATE":
                    angles, coords, raw_coords = get_robot_state(
                        mc,
                        tcp_offset_mm=args.tcp_offset_mm,
                        rotate_tcp_offset=not args.no_rotate_tcp_offset,
                    )
                    send_json(
                        sock,
                        addr,
                        {
                            "response": "STATE",
                            "ok": True,
                            "angles": angles,
                            "coords": coords,
                            "raw_coords": raw_coords,
                        },
                    )
                elif cmd == "SET_ANGLES":
                    angles, speed, seq = parse_angles_payload(payload)
                    speed = sanitize_speed(speed, args.max_speed)
                    print(f"SET_ANGLES seq={seq} angles={angles} speed={speed}")
                    mc.send_angles(angles, speed)
                    if ee_logger is not None:
                        if args.ee_log_delay > 0.0:
                            time.sleep(float(args.ee_log_delay))
                        try:
                            actual_angles, coords, raw_coords = get_robot_state(
                                mc,
                                tcp_offset_mm=args.tcp_offset_mm,
                                rotate_tcp_offset=not args.no_rotate_tcp_offset,
                            )
                            ee_logger.log_set_angles(
                                seq=seq,
                                speed=speed,
                                target_angles=angles,
                                actual_angles=actual_angles,
                                coords=coords,
                                raw_coords=raw_coords,
                            )
                        except Exception as log_exc:
                            ee_logger.log_set_angles(
                                seq=seq,
                                speed=speed,
                                target_angles=angles,
                                actual_angles=None,
                                coords=None,
                                raw_coords=None,
                                error=str(log_exc),
                            )
                            print(f"EE log error seq={seq}: {log_exc}")
                    send_json(
                        sock,
                        addr,
                        {
                            "response": "SET_ANGLES_ACK",
                            "ok": True,
                            "seq": seq,
                            "angles": angles,
                            "speed": speed,
                        },
                    )
                elif cmd == "SET_GRIPPER":
                    state, speed = parse_gripper_payload(payload)
                    speed = sanitize_speed(speed, args.max_speed)
                    gripper.set_state(state, speed)
                    send_json(
                        sock,
                        addr,
                        {
                            "response": "SET_GRIPPER_ACK",
                            "ok": True,
                            "state": state,
                            "speed": speed,
                        },
                    )
                else:
                    raise ValueError(f"Unknown command: {cmd}")
            except Exception as exc:
                print(f"Bridge error ({cmd}): {exc}")
                response_type = {
                    "GET_STATE": "STATE",
                    "SET_ANGLES": "SET_ANGLES_ACK",
                    "SET_GRIPPER": "SET_GRIPPER_ACK",
                }.get(cmd, "ERROR")
                send_json(
                    sock,
                    addr,
                    {"response": response_type, "ok": False, "error": str(exc)},
                )
    finally:
        gripper.cleanup()
        if ee_logger is not None:
            ee_logger.close()
        sock.close()


if __name__ == "__main__":
    main()
