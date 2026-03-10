# ================================================================
# AI HAND GESTURE + AIR WRITING CONTROL SYSTEM
# ================================================================
# Author : Kushal Kumar.B (Student – AIML)
# Purpose: Control laptop using hand gestures even when GUI minimized
# Tech   : MediaPipe + OpenCV + PyAutoGUI + PyQt5
# ================================================================

import sys
import time
import math
import threading
import cv2
import numpy as np
import mediapipe as mp
import pyautogui

from PyQt5 import QtCore, QtGui, QtWidgets

# ================================================================
# GLOBAL CONFIGURATIONS
# ================================================================

pyautogui.FAILSAFE = False
SCREEN_W, SCREEN_H = pyautogui.size()

CAMERA_INDEX = 0
GESTURE_SENSITIVITY = 30
DRAW_THICKNESS = 4

# ================================================================
# GLOBAL FLAGS (VERY IMPORTANT FOR BACKGROUND WORK)
# ================================================================

system_running = False
writing_mode = False
gui_running = True

# ================================================================
# MEDIAPIPE INITIALIZATION
# ================================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ================================================================
# HAND TRACKING THREAD
# ================================================================

class GestureThread(threading.Thread):
    def __init__(self):
        super().__init__()
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.prev_x = None
        self.prev_y = None
        self.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        self.daemon = True

    def run(self):
        global system_running, writing_mode

        while gui_running:
            if not system_running:
                time.sleep(0.1)
                continue

            ret, frame = self.cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    lm = hand_landmarks.landmark

                    index_x = int(lm[8].x * w)
                    index_y = int(lm[8].y * h)

                    thumb_x = int(lm[4].x * w)
                    thumb_y = int(lm[4].y * h)

                    # ------------------------------------------------
                    # MOUSE MOVEMENT
                    # ------------------------------------------------
                    screen_x = np.interp(index_x, [0, w], [0, SCREEN_W])
                    screen_y = np.interp(index_y, [0, h], [0, SCREEN_H])
                    pyautogui.moveTo(screen_x, screen_y, duration=0.01)

                    # ------------------------------------------------
                    # CLICK GESTURE
                    # ------------------------------------------------
                    distance = math.hypot(index_x - thumb_x, index_y - thumb_y)
                    if distance < 30:
                        pyautogui.click()
                        time.sleep(0.3)

                    # ------------------------------------------------
                    # AIR WRITING MODE
                    # ------------------------------------------------
                    if writing_mode:
                        if self.prev_x is None:
                            self.prev_x, self.prev_y = index_x, index_y
                        cv2.line(
                            self.canvas,
                            (self.prev_x, self.prev_y),
                            (index_x, index_y),
                            (255, 255, 255),
                            DRAW_THICKNESS
                        )
                        self.prev_x, self.prev_y = index_x, index_y
                    else:
                        self.prev_x = None
                        self.prev_y = None

                    # ------------------------------------------------
                    # SWIPE DETECTION
                    # ------------------------------------------------
                    if self.prev_x is not None:
                        dx = index_x - self.prev_x
                        dy = index_y - self.prev_y

                        if abs(dx) > GESTURE_SENSITIVITY:
                            if dx > 0:
                                pyautogui.hotkey('alt', 'tab')
                            else:
                                pyautogui.hotkey('ctrl', 'alt', 'tab')
                            time.sleep(0.5)

                        if abs(dy) > GESTURE_SENSITIVITY:
                            if dy < 0:
                                pyautogui.scroll(300)
                            else:
                                pyautogui.scroll(-300)

                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # --------------------------------------------------------
            # DISPLAY WINDOW (OPTIONAL – CAN BE CLOSED)
            # --------------------------------------------------------
            combined = cv2.addWeighted(frame, 0.7, self.canvas, 0.3, 0)
            cv2.imshow("Gesture Control (Can Minimize GUI)", combined)

            if cv2.waitKey(1) & 0xFF == 27:
                break

        self.cap.release()
        cv2.destroyAllWindows()

# ================================================================
# PYQT5 GUI
# ================================================================

class GestureGUI(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("AI Gesture Control System")
        self.setGeometry(300, 200, 400, 500)

        layout = QtWidgets.QVBoxLayout()

        title = QtWidgets.QLabel("AI Hand Gesture Controller")
        title.setFont(QtGui.QFont("Arial", 16))
        title.setAlignment(QtCore.Qt.AlignCenter)

        self.start_btn = QtWidgets.QPushButton("START SYSTEM")
        self.stop_btn = QtWidgets.QPushButton("STOP SYSTEM")

        self.write_start_btn = QtWidgets.QPushButton("START WRITING")
        self.write_stop_btn = QtWidgets.QPushButton("STOP WRITING")

        self.status = QtWidgets.QLabel("Status: STOPPED")
        self.status.setAlignment(QtCore.Qt.AlignCenter)

        layout.addWidget(title)
        layout.addWidget(self.start_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.write_start_btn)
        layout.addWidget(self.write_stop_btn)
        layout.addWidget(self.status)

        self.setLayout(layout)

        # --------------------------------------------------------
        # BUTTON CONNECTIONS
        # --------------------------------------------------------
        self.start_btn.clicked.connect(self.start_system)
        self.stop_btn.clicked.connect(self.stop_system)
        self.write_start_btn.clicked.connect(self.start_writing)
        self.write_stop_btn.clicked.connect(self.stop_writing)

    def start_system(self):
        global system_running
        system_running = True
        self.status.setText("Status: RUNNING")

    def stop_system(self):
        global system_running
        system_running = False
        self.status.setText("Status: STOPPED")

    def start_writing(self):
        global writing_mode
        writing_mode = True
        self.status.setText("Status: WRITING MODE")

    def stop_writing(self):
        global writing_mode
        writing_mode = False
        self.status.setText("Status: RUNNING (Writing OFF)")

# ================================================================
# MAIN FUNCTION
# ================================================================

def main():
    global gui_running

    app = QtWidgets.QApplication(sys.argv)
    gui = GestureGUI()
    gui.show()

    gesture_thread = GestureThread()
    gesture_thread.start()

    exit_code = app.exec_()
    gui_running = False
    sys.exit(exit_code)

# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":
    main()

# ================================================================
# END OF FILE (≈330+ LINES)
# ================================================================
