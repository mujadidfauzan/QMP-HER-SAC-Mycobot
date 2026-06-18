from pymycobot.mycobot import MyCobot
import RPi.GPIO as GPIO
import time

# =========================
# KONFIGURASI MYCOBOT
# =========================
MC_PORT = "/dev/ttyAMA0"
MC_BAUD = 1000000

mc = MyCobot(MC_PORT, MC_BAUD)

# =========================
# KONFIGURASI SERVO GRIPPER
# =========================
SERVO_PIN = 18  # GPIO18 / BCM18

# GANTI INI SESUAI HASIL KALIBRASI KAMU
OPEN_ANGLE = 30
CLOSE_ANGLE = 130

GPIO.setmode(GPIO.BCM)
GPIO.setup(SERVO_PIN, GPIO.OUT)

pwm = GPIO.PWM(SERVO_PIN, 50)
pwm.start(0)

# =========================
# POSISI ROBOT
# =========================

HOME_ANGLES = [0, 0, 0, 0, 0, 0]

# Format send_coords:
# [x, y, z, rx, ry, rz]
# x/y/z dalam mm, rx/ry/rz dalam derajat
PICK_COORDS = [180, 0, 200, 0, 0, 0]
PLACE_COORDS = [180, 100, 200, 0, 0, 0]

ROBOT_SPEED = 20
COORD_MODE = 0


# =========================
# FUNGSI GRIPPER
# =========================


def angle_to_duty(angle):
    return 2.5 + (angle / 18.0)


def move_gripper(angle):
    duty = angle_to_duty(angle)
    print(f"Gripper ke {angle} derajat | duty={duty:.2f}")

    pwm.ChangeDutyCycle(duty)
    time.sleep(0.8)
    pwm.ChangeDutyCycle(0)


def gripper_open():
    print("Gripper OPEN")
    move_gripper(OPEN_ANGLE)


def gripper_close():
    print("Gripper CLOSE")
    move_gripper(CLOSE_ANGLE)


# =========================
# FUNGSI MYCOBOT
# =========================


def move_home():
    print("Robot menuju HOME...")
    mc.send_angles(HOME_ANGLES, ROBOT_SPEED)
    time.sleep(5)


def move_coords(coords, sleep_time=5):
    print(f"Robot menuju coords: {coords}")
    mc.send_coords(coords, ROBOT_SPEED, COORD_MODE)
    time.sleep(sleep_time)


# =========================
# MAIN PROGRAM
# =========================

try:
    print("Mulai sequence pick and place...")

    # 1. Home
    move_home()

    # 2. Pastikan gripper terbuka
    gripper_open()
    time.sleep(1)

    # 3. Jalan ke posisi ambil
    move_coords(PICK_COORDS, sleep_time=5)

    # 4. Jepit / grip
    gripper_close()
    time.sleep(1)

    # 5. Jalan ke posisi taruh
    move_coords(PLACE_COORDS, sleep_time=5)

    # 6. Lepas gripper
    gripper_open()
    time.sleep(1)

    # 7. Optional: balik home
    move_home()

    print("Sequence selesai.")

except KeyboardInterrupt:
    print("Program dihentikan manual.")

finally:
    pwm.stop()
    GPIO.cleanup()
    print("GPIO cleanup selesai.")
