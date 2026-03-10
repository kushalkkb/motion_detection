import cv2
import mediapipe as mp
import pyautogui
import math
import time

pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.85, min_tracking_confidence=0.85)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
screen_width, screen_height = pyautogui.size()

gesture_cooldown = 1.0
last_gesture_time = time.time()

tap_threshold = 0.03
tap_cooldown = 0.5
last_tap_time = time.time()

zoom_cooldown = 0.5  # cooldown between zoom actions
last_zoom_time = time.time()
zoom_threshold_in = 0.09   # distance to trigger zoom in
zoom_threshold_out = 0.18  # distance to trigger zoom out

smooth_x, smooth_y = 0, 0
alpha = 0.2

def move_mouse(landmark):
    global smooth_x, smooth_y
    x = int(landmark.x * screen_width)
    y = int(landmark.y * screen_height)
    x = max(1, min(screen_width - 1, x))
    y = max(1, min(screen_height - 1, y))
    smooth_x = alpha * x + (1 - alpha) * smooth_x
    smooth_y = alpha * y + (1 - alpha) * smooth_y
    pyautogui.moveTo(smooth_x, smooth_y)

def calculate_distance(lm1, lm2):
    return math.hypot(lm2.x - lm1.x, lm2.y - lm1.y)

def detect_thumb_direction(tip, base):
    dx = tip.x - base.x
    dy = tip.y - base.y
    angle = math.degrees(math.atan2(dy, dx))
    if -45 <= angle <= 45:
        return "right"
    elif 135 <= angle or angle <= -135:
        return "left"
    elif 45 < angle < 135:
        return "down"
    elif -135 < angle < -45:
        return "up"
    return None

def is_only_thumb_open(hand_landmarks):
    fingers = [8, 12, 16, 20]
    for i in fingers:
        if hand_landmarks.landmark[i].y < hand_landmarks.landmark[i - 2].y:
            return False
    return True

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]
            thumb_tip = hand_landmarks.landmark[4]
            thumb_base = hand_landmarks.landmark[2]

            move_mouse(index_tip)

            # --- Tap (click) detection ---
            distance = calculate_distance(index_tip, thumb_tip)
            if distance < tap_threshold and (time.time() - last_tap_time > tap_cooldown):
                print("Tap Detected")
                pyautogui.click()
                last_tap_time = time.time()

            # --- Zoom detection (Thumb + Middle Finger) ---
            zoom_distance = calculate_distance(thumb_tip, middle_tip)
            current_time = time.time()
            if current_time - last_zoom_time > zoom_cooldown:
                if zoom_distance < zoom_threshold_in:
                    print("Zoom In Detected")
                    pyautogui.hotkey('ctrl', '+')
                    last_zoom_time = current_time
                elif zoom_distance > zoom_threshold_out:
                    print("Zoom Out Detected")
                    pyautogui.hotkey('ctrl', '-')
                    last_zoom_time = current_time

            # --- Thumb-only gestures (swipe) ---
            if is_only_thumb_open(hand_landmarks):
                direction = detect_thumb_direction(thumb_tip, thumb_base)
                if direction and (time.time() - last_gesture_time > gesture_cooldown):
                    if direction == "left":
                        print("Swipe Left")
                        pyautogui.hotkey('ctrl', 'left')
                    elif direction == "right":
                        print("Swipe Right")
                        pyautogui.hotkey('ctrl', 'right')
                    elif direction == "up":
                        print("Swipe Up")
                        pyautogui.scroll(300)
                    elif direction == "down":
                        print("Swipe Down")
                        pyautogui.scroll(-300)
                    last_gesture_time = time.time()

    cv2.imshow("Gesture Control", frame)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
