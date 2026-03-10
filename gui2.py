import sys
import time
import math
import cv2
import numpy as np
import mediapipe as mp
import pyautogui
from PyQt5 import QtCore, QtGui, QtWidgets

# ==========================================================================================
#   HAND GESTURE WORKER THREAD
# ==========================================================================================
class GestureWorker(QtCore.QThread):
    frame_updated = QtCore.pyqtSignal(np.ndarray)
    status_updated = QtCore.pyqtSignal(str)
    handedness_updated = QtCore.pyqtSignal(str)
    fps_updated = QtCore.pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.running = False
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.85,
            min_tracking_confidence=0.85
        )
        self.screen_w, self.screen_h = pyautogui.size()

        # Timing + thresholds
        self.gesture_cooldown = 1.0
        self.tap_threshold = 0.03
        self.tap_cooldown = 0.5
        self.zoom_cooldown = 0.5
        self.zoom_threshold_in = 0.09
        self.zoom_threshold_out = 0.18
        self.alpha = 0.2

        # Gesture tracking states
        self.last_gesture_time = time.time()
        self.last_swipe_time = 0
        self.last_tap_time = 0
        self.last_zoom_time = 0
        self.last_zoom_distance = None
        self.zoom_confirm_frames = 0
        self.zoom_stability_threshold = 0.015
        self.thumb_velocity = (0, 0)
        self.smooth_x, self.smooth_y = 0, 0
        self._last_frame_time = None
        self.cap = cv2.VideoCapture(0)

        # New variables for timing and gesture separation
        self.last_minimize_time = 0
        self.last_maximize_time = 0
        self.minimize_cooldown = 2.0  # seconds
        self.swipe_cooldown = 1.0     # seconds
        self.fist_start_time = None

    def stop(self):
        self.running = False

    def move_mouse(self, landmark):
        x = int(landmark.x * self.screen_w)
        y = int(landmark.y * self.screen_h)
        x = max(1, min(self.screen_w - 1, x))
        y = max(1, min(self.screen_h - 1, y))
        self.smooth_x = self.alpha * x + (1 - self.alpha) * self.smooth_x
        self.smooth_y = self.alpha * y + (1 - self.alpha) * self.smooth_y
        try:
            pyautogui.moveTo(self.smooth_x, self.smooth_y)
        except:
            pass

    def calculate_distance(self, lm1, lm2):
        return math.hypot(lm2.x - lm1.x, lm2.y - lm1.y)

    def detect_thumb_direction(self, tip, base):
        dx = tip.x - base.x
        dy = tip.y - base.y
        angle = math.degrees(math.atan2(dy, dx))
        if -45 <= angle <= 45:
            return "right"
        elif angle >= 135 or angle <= -135:
            return "left"
        elif 45 < angle < 135:
            return "down"
        elif -135 < angle < -45:
            return "up"
        return None

    def is_only_thumb_open(self, hand_landmarks):
        fingers = [8, 12, 16, 20]
        for i in fingers:
            if hand_landmarks.landmark[i].y < hand_landmarks.landmark[i - 2].y:
                return False
        return True

    def is_fist(self, lm):
        return (
            lm[8].y > lm[6].y and
            lm[12].y > lm[10].y and
            lm[16].y > lm[14].y and
            lm[20].y > lm[18].y
        )

    def is_all_fingers_open(self, lm):
        return (
            lm[8].y < lm[6].y and
            lm[12].y < lm[10].y and
            lm[16].y < lm[14].y and
            lm[20].y < lm[18].y
        )

    def run(self):
        self.running = True
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.hands.process(rgb)
            handedness_label = None

            if result.multi_handedness:
                try:
                    handedness_label = result.multi_handedness[0].classification[0].label
                except:
                    handedness_label = None

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    lm = hand_landmarks.landmark
                    self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                    index_tip = lm[8]
                    thumb_tip = lm[4]
                    thumb_base = lm[2]
                    middle_tip = lm[12]
                    self.move_mouse(index_tip)

                    # ------------------- CLICK CONTROL -------------------
                    dist = self.calculate_distance(index_tip, thumb_tip)
                    if dist < self.tap_threshold and (time.time() - self.last_tap_time > self.tap_cooldown):
                        try:
                            pyautogui.click()
                            self.status_updated.emit("Click (Tap Gesture)")
                        except:
                            pass
                        self.last_tap_time = time.time()

                    # ------------------- MINIMIZE / MAXIMIZE -------------------
                    current_time = time.time()
                    if self.is_fist(lm):
                        if self.fist_start_time is None:
                            self.fist_start_time = current_time
                        elif (current_time - self.fist_start_time > 5) and (
                            current_time - self.last_minimize_time > self.minimize_cooldown
                        ):
                            pyautogui.hotkey("win", "down")
                            self.status_updated.emit("Window Minimized (Fist)")
                            self.last_minimize_time = current_time
                            self.fist_start_time = None
                    else:
                        self.fist_start_time = None

                    if self.is_all_fingers_open(lm) and (current_time - self.last_maximize_time > self.minimize_cooldown):
                        pyautogui.hotkey("win", "up")
                        self.status_updated.emit("Window Maximized (Open Hand)")
                        self.last_maximize_time = current_time

                    # ------------------- ZOOM CONTROL -------------------
                    if handedness_label == "Left":
                        zoom_distance = self.calculate_distance(thumb_tip, middle_tip)
                        if self.last_zoom_distance is not None:
                            diff = abs(zoom_distance - self.last_zoom_distance)
                            if diff > self.zoom_stability_threshold:
                                self.zoom_confirm_frames += 1
                                if self.zoom_confirm_frames >= 2 and (
                                    time.time() - self.last_zoom_time > self.zoom_cooldown
                                ):
                                    if zoom_distance < self.zoom_threshold_in:
                                        pyautogui.hotkey("ctrl", "+")
                                        self.status_updated.emit("Zoom In (Stable)")
                                    elif zoom_distance > self.zoom_threshold_out:
                                        pyautogui.hotkey("ctrl", "-")
                                        self.status_updated.emit("Zoom Out (Stable)")
                                    self.last_zoom_time = time.time()
                                    self.zoom_confirm_frames = 0
                        self.last_zoom_distance = zoom_distance

                    # ------------------- SWIPE CONTROL -------------------
                    if (current_time - self.last_minimize_time > 1.5) and (current_time - self.last_maximize_time > 1.5):
                        if not self.is_fist(lm) and not self.is_all_fingers_open(lm):
                            if self.is_only_thumb_open(hand_landmarks):
                                direction = self.detect_thumb_direction(thumb_tip, thumb_base)
                                if not hasattr(self, "last_thumb_pos"):
                                    self.last_thumb_pos = (thumb_tip.x, thumb_tip.y)
                                    self.thumb_velocity = (0, 0)

                                dx = thumb_tip.x - self.last_thumb_pos[0]
                                dy = thumb_tip.y - self.last_thumb_pos[1]
                                self.thumb_velocity = (
                                    0.6 * self.thumb_velocity[0] + 0.4 * dx,
                                    0.6 * self.thumb_velocity[1] + 0.4 * dy
                                )
                                self.last_thumb_pos = (thumb_tip.x, thumb_tip.y)
                                velocity_mag = math.hypot(*self.thumb_velocity)

                                if direction and velocity_mag > 0.012 and (
                                    time.time() - self.last_swipe_time > self.swipe_cooldown
                                ):
                                    if direction == "left":
                                        pyautogui.hotkey("ctrl", "left")
                                        self.status_updated.emit("Swipe Left (Stable)")
                                    elif direction == "right":
                                        pyautogui.hotkey("ctrl", "right")
                                        self.status_updated.emit("Swipe Right (Stable)")
                                    elif direction == "up":
                                        pyautogui.scroll(300)
                                        self.status_updated.emit("Swipe Up (Stable)")
                                    elif direction == "down":
                                        pyautogui.scroll(-300)
                                        self.status_updated.emit("Swipe Down (Stable)")
                                    self.last_swipe_time = time.time()

            # ------------------- FPS + FRAME -------------------
            if handedness_label:
                self.handedness_updated.emit(handedness_label)
            else:
                self.handedness_updated.emit("None")

            if self._last_frame_time is None:
                fps = 0.0
            else:
                fps = 1.0 / (time.time() - self._last_frame_time)
            self._last_frame_time = time.time()
            self.fps_updated.emit(fps)
            self.frame_updated.emit(frame)
            time.sleep(0.01)

        self.cap.release()


# ==========================================================================================
#   MAIN PYQT5 WINDOW
# ==========================================================================================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI-Based Hand Gesture Control System")
        self.setGeometry(200, 100, 1200, 700)

        # Layout setup
        self.central = QtWidgets.QWidget()
        self.setCentralWidget(self.central)
        self.layout = QtWidgets.QHBoxLayout(self.central)

        # Left panel
        left = QtWidgets.QVBoxLayout()
        self.layout.addLayout(left, 3)
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background-color:black;")
        left.addWidget(self.video_label)

        # Buttons
        btns = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton("Start")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        left.addLayout(btns)

        # Status box
        self.status_box = QtWidgets.QTextEdit()
        self.status_box.setReadOnly(True)
        self.status_box.setFixedHeight(120)
        left.addWidget(self.status_box)

        # Right panel
        right = QtWidgets.QVBoxLayout()
        self.layout.addLayout(right, 1)
        self.handedness_label = QtWidgets.QLabel("Handedness: None")
        self.fps_label = QtWidgets.QLabel("FPS: 0")
        right.addWidget(self.handedness_label)
        right.addWidget(self.fps_label)
        right.addSpacing(15)

        # Sliders
        def add_slider(label, min_v, max_v, val):
            right.addWidget(QtWidgets.QLabel(label))
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setMinimum(min_v)
            slider.setMaximum(max_v)
            slider.setValue(val)
            right.addWidget(slider)
            return slider

        self.tap_slider = add_slider("Tap Threshold", 1, 100, int(0.03 * 1000))
        self.zin_slider = add_slider("Zoom In Threshold", 1, 300, int(0.09 * 1000))
        self.zout_slider = add_slider("Zoom Out Threshold", 1, 500, int(0.18 * 1000))
        self.alpha_slider = add_slider("Movement Smoothing", 1, 90, int(0.2 * 100))
        right.addStretch()

        # Worker setup
        self.worker = GestureWorker()
        self.start_btn.clicked.connect(self.start_worker)
        self.stop_btn.clicked.connect(self.stop_worker)
        self.worker.frame_updated.connect(self.update_frame)
        self.worker.status_updated.connect(self.append_status)
        self.worker.handedness_updated.connect(self.update_handedness)
        self.worker.fps_updated.connect(self.update_fps)

        self.tap_slider.valueChanged.connect(self.sl_tap)
        self.zin_slider.valueChanged.connect(self.sl_zin)
        self.zout_slider.valueChanged.connect(self.sl_zout)
        self.alpha_slider.valueChanged.connect(self.sl_alpha)

        self.append_status("Ready. Press Start to begin.")

    # ------------------- Worker Control -------------------
    def start_worker(self):
        if not self.worker.isRunning():
            self.worker = GestureWorker()
            self.worker.frame_updated.connect(self.update_frame)
            self.worker.status_updated.connect(self.append_status)
            self.worker.handedness_updated.connect(self.update_handedness)
            self.worker.fps_updated.connect(self.update_fps)
            self.worker.tap_threshold = self.tap_slider.value() / 1000.0
            self.worker.zoom_threshold_in = self.zin_slider.value() / 1000.0
            self.worker.zoom_threshold_out = self.zout_slider.value() / 1000.0
            self.worker.alpha = self.alpha_slider.value() / 100.0
            self.worker.start()
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.append_status("Camera started.")

    def stop_worker(self):
        try:
            self.worker.stop()
            self.worker.wait(1000)
        except:
            pass
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.append_status("Camera stopped.")

    # ------------------- UI Updates -------------------
    def update_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qt_img).scaled(
            self.video_label.width(), self.video_label.height(), QtCore.Qt.KeepAspectRatio
        )
        self.video_label.setPixmap(pix)

    def append_status(self, text):
        ts = time.strftime("%H:%M:%S")
        self.status_box.append(f"[{ts}] {text}")

    def update_handedness(self, label):
        self.handedness_label.setText(f"Handedness: {label}")

    def update_fps(self, fps):
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def sl_tap(self, v): self.worker.tap_threshold = v / 1000.0
    def sl_zin(self, v): self.worker.zoom_threshold_in = v / 1000.0
    def sl_zout(self, v): self.worker.zoom_threshold_out = v / 1000.0
    def sl_alpha(self, v): self.worker.alpha = v / 100.0

    def closeEvent(self, event):
        try:
            self.worker.stop()
            self.worker.wait(1000)
        except:
            pass
        event.accept()


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
