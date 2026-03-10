import cv2
import mediapipe as mp
import pyautogui
import math
import time

# =========================================================================================
#   BASIC SETUP
# =========================================================================================

pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Detect hands + handedness (Left/Right detection enabled)
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.85,
    min_tracking_confidence=0.85
)

cap = cv2.VideoCapture(0)
screen_width, screen_height = pyautogui.size()

# =========================================================================================
#   VARIABLES
# =========================================================================================

gesture_cooldown = 1.0
last_gesture_time = time.time()

tap_threshold = 0.03
tap_cooldown = 0.5
last_tap_time = time.time()

zoom_cooldown = 0.5
last_zoom_time = time.time()

zoom_threshold_in = 0.09
zoom_threshold_out = 0.18

# Smoothening
smooth_x, smooth_y = 0, 0
alpha = 0.2

# New variables for better zoom stability
last_zoom_distance = None
zoom_stability_threshold = 0.015
zoom_confirm_frames = 0


# =========================================================================================
#   FUNCTIONS
# =========================================================================================

def move_mouse(landmark):
    """Smooth mouse movement."""
    global smooth_x, smooth_y
    x = int(landmark.x * screen_width)
    y = int(landmark.y * screen_height)

    x = max(1, min(screen_width - 1, x))
    y = max(1, min(screen_height - 1, y))

    smooth_x = alpha * x + (1 - alpha) * smooth_x
    smooth_y = alpha * y + (1 - alpha) * smooth_y

    pyautogui.moveTo(smooth_x, smooth_y)


def calculate_distance(lm1, lm2):
    """Calculate distance between two landmarks."""
    return math.hypot(lm2.x - lm1.x, lm2.y - lm1.y)


def detect_thumb_direction(tip, base):
    """Detect direction of thumb movement."""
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
    """Check if only thumb is open (used for swipes)."""
    fingers = [8, 12, 16, 20]
    for i in fingers:
        if hand_landmarks.landmark[i].y < hand_landmarks.landmark[i - 2].y:
            return False
    return True


# =========================================================================================
#   MAIN LOOP
# =========================================================================================

while cap.isOpened():

    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Ensure handedness is available
    handedness_label = None
    if result.multi_handedness:
        handedness_label = result.multi_handedness[0].classification[0].label  # "Left" / "Right"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            lm = hand_landmarks.landmark
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_tip = lm[8]
            middle_tip = lm[12]
            thumb_tip = lm[4]
            thumb_base = lm[2]

            # ------------------------------------------------------------------------------
            # ✅ SMOOTH MOUSE MOVEMENT
            # ------------------------------------------------------------------------------
            move_mouse(index_tip)

            # ------------------------------------------------------------------------------
            # ✅ TAP (CLICK)
            # ------------------------------------------------------------------------------
            distance = calculate_distance(index_tip, thumb_tip)
            if distance < tap_threshold and (time.time() - last_tap_time > tap_cooldown):
                print("Tap Detected")
                pyautogui.click()
                last_tap_time = time.time()

            # ------------------------------------------------------------------------------
            # ✅ ZOOM (ONLY LEFT HAND)
            # ------------------------------------------------------------------------------
            if handedness_label == "Left":  # ✅ Zoom enabled only for LEFT hand

                zoom_distance = calculate_distance(thumb_tip, middle_tip)
                current_time = time.time()

                if last_zoom_distance is not None:
                    diff = abs(zoom_distance - last_zoom_distance)

                    # Check stability (small jitter ignored)
                    if diff > zoom_stability_threshold:
                        zoom_confirm_frames += 1

                        if zoom_confirm_frames >= 2:  # More stable zoom confirmation
                            if current_time - last_zoom_time > zoom_cooldown:
                                if zoom_distance < zoom_threshold_in:
                                    print("Zoom In (Left Hand Only)")
                                    pyautogui.hotkey("ctrl", "+")
                                elif zoom_distance > zoom_threshold_out:
                                    print("Zoom Out (Left Hand Only)")
                                    pyautogui.hotkey("ctrl", "-")

                                last_zoom_time = current_time
                                zoom_confirm_frames = 0

                last_zoom_distance = zoom_distance

            # ------------------------------------------------------------------------------
            # ✅ SWIPES (THUMB ONLY)
            # ------------------------------------------------------------------------------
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

    # =========================================================================================
    #   DISPLAY WINDOW
    # =========================================================================================

    cv2.imshow("Gesture Control", frame)
    if cv2.waitKey(5) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
