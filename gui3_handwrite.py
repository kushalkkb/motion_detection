import sys
import time
import math
import cv2
import numpy as np
import mediapipe as mp
import pyautogui
from PyQt5 import QtCore, QtGui, QtWidgets

# Optional imports for recognition
try:
    from tensorflow import keras
    HAS_KERAS = True
except Exception:
    HAS_KERAS = False

try:
    import pytesseract
    HAS_TESS = True
except Exception:
    HAS_TESS = False

# ==========================================================================================
#   HAND GESTURE WORKER THREAD (with Air-Writing)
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

        # SWIPE timing
        self.swipe_cooldown = 1.0

        # --- Air-writing variables ---
        self.writing_mode = False            # toggled from GUI
        self.drawing_canvas = None           # numpy image same as frame size
        self.stroke_points = []              # current stroke (list of (x,y))
        self.all_strokes = []                # list of strokes for current session
        self.write_min_dist = 2.0            # min pixel move to add point (reduces jitter)
        self.model = None                    # placeholder for keras model
        self.model_path = "stroke_model.h5"  # local model filename (optional)
        if HAS_KERAS:
            try:
                self.model = keras.models.load_model(self.model_path, compile=False)
                self.status_updated.emit(f"Loaded model: {self.model_path}")
            except Exception:
                self.model = None
        # Tesseract fallback note
        if not self.model and HAS_TESS:
            self.status_updated.emit("No local stroke model found. Tesseract fallback enabled (may be less accurate).")

        # pinch thresholds for writing control (normalized coordinates)
        self.pinched_threshold = 0.04   # distance threshold for pinch detection
        self.erase_threshold = 0.035    # thumb+middle pinch to erase while writing

        # overlay drawing color
        self.draw_color = (0, 255, 0)   # green strokes
        self.draw_thickness = 3

    def stop(self):
        self.running = False

    def set_writing_mode(self, enabled: bool):
        # Called from GUI: starts/stops writing session
        self.writing_mode = enabled
        if enabled:
            # initialize canvas at video resolution (will be resized if needed)
            # We'll initialize later once we have a frame size
            self.all_strokes = []
            self.stroke_points = []
            self.drawing_canvas = None
            self.status_updated.emit("Air Writing Mode: ON")
        else:
            self.status_updated.emit("Air Writing Mode: OFF")
            self.stroke_points = []
            self.all_strokes = []
            self.drawing_canvas = None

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

    # --- removed maximize/minimize detection functions intentionally ---

    def run(self):
        self.running = True
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            # Initialize canvas if writing mode is enabled and canvas not yet created
            if self.writing_mode and self.drawing_canvas is None:
                h, w = frame.shape[:2]
                # drawing canvas is same size as frame, 3-channel (BGR)
                self.drawing_canvas = np.zeros((h, w, 3), dtype=np.uint8)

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

                    # ------------------- MOUSE / CLICK / ZOOM / SWIPES (unchanged) -------------------
                    self.move_mouse(index_tip)

                    # tap / click
                    dist = self.calculate_distance(index_tip, thumb_tip)
                    if dist < self.tap_threshold and (time.time() - self.last_tap_time > self.tap_cooldown) and not self.writing_mode:
                        try:
                            pyautogui.click()
                            self.status_updated.emit("Click (Tap Gesture)")
                        except:
                            pass
                        self.last_tap_time = time.time()

                    # zoom (left hand only)
                    if handedness_label == "Left":
                        zoom_distance = self.calculate_distance(thumb_tip, middle_tip)
                        if self.last_zoom_distance is not None:
                            diff = abs(zoom_distance - self.last_zoom_distance)
                            if diff > self.zoom_stability_threshold:
                                self.zoom_confirm_frames += 1
                                if self.zoom_confirm_frames >= 2 and (time.time() - self.last_zoom_time > self.zoom_cooldown):
                                    if zoom_distance < self.zoom_threshold_in:
                                        pyautogui.hotkey("ctrl", "+")
                                        self.status_updated.emit("Zoom In (Stable)")
                                    elif zoom_distance > self.zoom_threshold_out:
                                        pyautogui.hotkey("ctrl", "-")
                                        self.status_updated.emit("Zoom Out (Stable)")
                                    self.last_zoom_time = time.time()
                                    self.zoom_confirm_frames = 0
                        self.last_zoom_distance = zoom_distance

                    # swipes (thumb only) - keep same
                    current_time = time.time()
                    if not self.writing_mode:   # swipes disabled while writing to avoid clashes
                        if self.is_only_thumb_open(hand_landmarks):
                            direction = self.detect_thumb_direction(thumb_tip, thumb_base)
                            if not hasattr(self, "last_thumb_pos"):
                                self.last_thumb_pos = (thumb_tip.x, thumb_tip.y)
                                self.thumb_velocity = (0, 0)
                            dx = thumb_tip.x - self.last_thumb_pos[0]
                            dy = thumb_tip.y - self.last_thumb_pos[1]
                            self.thumb_velocity = (0.6 * self.thumb_velocity[0] + 0.4 * dx,
                                                   0.6 * self.thumb_velocity[1] + 0.4 * dy)
                            self.last_thumb_pos = (thumb_tip.x, thumb_tip.y)
                            velocity_mag = math.hypot(*self.thumb_velocity)
                            if direction and velocity_mag > 0.012 and (time.time() - self.last_swipe_time > self.swipe_cooldown):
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

                    # ------------------- AIR-WRITING (NEW) -------------------
                    if self.writing_mode:
                        # convert normalized landmarks -> pixel coords in frame
                        h, w = frame.shape[:2]
                        x_px = int(index_tip.x * w)
                        y_px = int(index_tip.y * h)

                        # start a stroke if index finger is "up"
                        index_pip = lm[6]  # pip joint for index finger
                        index_pip_px_y = int(index_pip.y * h)
                        is_index_up = index_tip.y < index_pip.y  # tip above pip => finger extended (writing)

                        # pinch distances (normalized)
                        pinch_dist = self.calculate_distance(index_tip, thumb_tip)
                        erase_dist = self.calculate_distance(thumb_tip, middle_tip)

                        # Erase action if thumb+middle pinch detected (while writing)
                        if erase_dist < self.erase_threshold:
                            # clear canvas and strokes
                            if self.drawing_canvas is not None:
                                self.drawing_canvas[:] = 0
                            self.all_strokes = []
                            self.stroke_points = []
                            self.status_updated.emit("Air writing: canvas cleared (erase).")
                            # small wait to avoid repeated erases
                            time.sleep(0.3)
                        else:
                            # If index is up -> record stroke point
                            if is_index_up and pinch_dist > self.pinched_threshold:
                                # add point if sufficiently far from last one
                                if len(self.stroke_points) == 0:
                                    self.stroke_points.append((x_px, y_px))
                                else:
                                    lx, ly = self.stroke_points[-1]
                                    if math.hypot(x_px - lx, y_px - ly) > self.write_min_dist:
                                        self.stroke_points.append((x_px, y_px))
                                # draw current stroke on canvas
                                if self.drawing_canvas is not None and len(self.stroke_points) >= 2:
                                    cv2.line(self.drawing_canvas, self.stroke_points[-2], self.stroke_points[-1], self.draw_color, self.draw_thickness)
                            # If pinch detected -> interpret as end-of-writing signal and trigger recognition
                            if pinch_dist < self.pinched_threshold and len(self.stroke_points) > 0:
                                # finalize stroke
                                self.all_strokes.append(self.stroke_points.copy())
                                self.stroke_points = []
                                # create image from canvas for recognition
                                canvas_img = None
                                if self.drawing_canvas is not None:
                                    # convert canvas to gray and crop bounding box around strokes
                                    gray = cv2.cvtColor(self.drawing_canvas, cv2.COLOR_BGR2GRAY)
                                    _, th = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
                                    coords = cv2.findNonZero(th)
                                    if coords is None:
                                        self.status_updated.emit("No strokes detected for recognition.")
                                        # small delay to avoid repeated triggers
                                        time.sleep(0.25)
                                    else:
                                        x, y, w_box, h_box = cv2.boundingRect(coords)
                                        # small padding
                                        pad = 10
                                        x1 = max(0, x - pad); y1 = max(0, y - pad)
                                        x2 = min(self.drawing_canvas.shape[1], x + w_box + pad)
                                        y2 = min(self.drawing_canvas.shape[0], y + h_box + pad)
                                        canvas_img = self.drawing_canvas[y1:y2, x1:x2].copy()
                                        # prepare for recognition: resize to reasonable size (height 64..128)
                                        target_h = 128
                                        scale = target_h / max(canvas_img.shape[0], 1)
                                        new_w = max(32, int(canvas_img.shape[1] * scale))
                                        canvas_resized = cv2.resize(canvas_img, (new_w, target_h), interpolation=cv2.INTER_LINEAR)
                                        gray_final = cv2.cvtColor(canvas_resized, cv2.COLOR_BGR2GRAY)
                                        # Invert so text is dark on white for OCR
                                        gray_final = cv2.bitwise_not(gray_final)
                                        # optional morphological clean
                                        kernel = np.ones((2,2), np.uint8)
                                        gray_final = cv2.morphologyEx(gray_final, cv2.MORPH_OPEN, kernel)
                                        recognized_text = ""
                                        # 1) Try keras stroke-model if available (expects stroke sequences) - NOT implemented training here
                                        if self.model is not None:
                                            try:
                                                # If your model expects stroke sequences, you should prepare stroke sequence input.
                                                # Here we save the stroke as an image and attempt to feed a placeholder.
                                                # NOTE: Replace this block with your model's real preprocessing and inference.
                                                img_in = gray_final.astype(np.float32) / 255.0
                                                img_in = np.expand_dims(img_in, axis=(0,-1))  # shape -> (1, H, W, 1)
                                                # model prediction placeholder (requires model trained for image->text)
                                                pred = self.model.predict(img_in)
                                                # decode pred according to your model's output (CTC decoding, etc.)
                                                # For now we simply set a placeholder:
                                                recognized_text = "<MODEL_OUTPUT>"
                                            except Exception as e:
                                                recognized_text = ""
                                                self.status_updated.emit(f"Model inference failed: {e}")
                                        # 2) Fallback to pytesseract (offline OCR)
                                        if recognized_text == "" and HAS_TESS:
                                            try:
                                                config = "--psm 6"  # assume a block of text (modify if needed)
                                                recognized_text = pytesseract.image_to_string(gray_final, config=config)
                                            except Exception as e:
                                                recognized_text = ""
                                                self.status_updated.emit(f"Tesseract failed: {e}")
                                        # 3) If nothing recognized
                                        if recognized_text is None:
                                            recognized_text = ""
                                        recognized_text = recognized_text.strip()
                                        if recognized_text == "":
                                            self.status_updated.emit("No text recognized (try clearer writing).")
                                        else:
                                            # display recognized text & auto-type
                                            self.status_updated.emit(f"Air Writing → {recognized_text}")
                                            try:
                                                # Auto-type the recognized text into the active window
                                                pyautogui.typewrite(recognized_text)
                                            except Exception:
                                                pass
                                        # after recognition, clear canvas for next word
                                        if self.drawing_canvas is not None:
                                            self.drawing_canvas[:] = 0
                                        self.all_strokes = []
                                        # small sleep to avoid immediate re-trigger
                                        time.sleep(0.5)

                        # overlay the drawing canvas onto frame for user feedback
                        if self.drawing_canvas is not None:
                            overlay = frame.copy()
                            alpha = 0.8
                            mask_gray = cv2.cvtColor(self.drawing_canvas, cv2.COLOR_BGR2GRAY)
                            _, mask_bin = cv2.threshold(mask_gray, 5, 255, cv2.THRESH_BINARY)
                            mask_col = cv2.cvtColor(mask_bin, cv2.COLOR_GRAY2BGR)
                            # combine only where strokes exist
                            overlay = np.where(mask_col == 255, self.drawing_canvas, overlay)
                            frame = cv2.addWeighted(frame, 1 - 0.7, overlay, 0.7, 0)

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
#   MAIN PYQT5 WINDOW (GUI)
# ==========================================================================================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI-Based Hand Gesture Control System (Air Writing)")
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

        # Air-writing toggle buttons
        self.start_write_btn = QtWidgets.QPushButton("Start Writing Mode")
        self.stop_write_btn = QtWidgets.QPushButton("Stop Writing Mode")
        self.stop_write_btn.setEnabled(False)
        btns.addWidget(self.start_write_btn)
        btns.addWidget(self.stop_write_btn)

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
        self.start_write_btn.clicked.connect(self.start_writing)
        self.stop_write_btn.clicked.connect(self.stop_writing)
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

    # ------------------- Writing Mode Controls -------------------
    def start_writing(self):
        try:
            self.worker.set_writing_mode(True)
            self.start_write_btn.setEnabled(False)
            self.stop_write_btn.setEnabled(True)
            self.append_status("Air Writing: ENABLED (Pinch to submit, thumb+middle pinch to erase).")
        except Exception as e:
            self.append_status(f"Failed to enable writing: {e}")

    def stop_writing(self):
        try:
            self.worker.set_writing_mode(False)
            self.start_write_btn.setEnabled(True)
            self.stop_write_btn.setEnabled(False)
            self.append_status("Air Writing: DISABLED.")
        except Exception as e:
            self.append_status(f"Failed to disable writing: {e}")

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
