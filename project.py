
# GESTURE CONTROLLED PHOTO APP
# ---------- STEP 1: IMPORT LIBRARIES ----------
import cv2
import time
import numpy as np
import mediapipe as mp
from datetime import datetime

# ---------- STEP 2: SETUP MEDIAPIPE ----------
H = mp.solutions.hands
TIP = H.HandLandmark

ids = {
    "thumb": TIP.THUMB_TIP,
    "index": TIP.INDEX_FINGER_TIP,
    "middle": TIP.MIDDLE_FINGER_TIP,
    "ring": TIP.RING_FINGER_TIP,
    "pinky": TIP.PINKY_TIP
}

hands = H.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)

draw = mp.solutions.drawing_utils

# ---------- STEP 3: SETTINGS ----------
FILTERS = ["GRAYSCALE", "SEPIA", "NEGATIVE", "BLUR"]

current_filter = "GRAYSCALE"
pinky_toggle = 0

DEBOUNCE = 1.0
DISTANCE_LIMIT = 45
CAPTURE_LIMIT = 35

last_action = 0
previous_gesture = None
message = "Show your hand to the camera!"
message_time = 0

# ---------- STEP 4: IMAGE FILTERS ----------
def apply_filter(img, filter_name):

    if filter_name == "GRAYSCALE":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    elif filter_name == "SEPIA":
        matrix = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393]
        ])

        return np.clip(
            cv2.transform(img, matrix),
            0, 255
        ).astype(np.uint8)

    elif filter_name == "NEGATIVE":
        return cv2.bitwise_not(img)

    elif filter_name == "BLUR":
        return cv2.GaussianBlur(img, (15, 15), 0)

    return img

# ---------- STEP 5: DISTANCE CALCULATION ----------
def distance(point1, point2):

    return np.sqrt(
        (point1[0] - point2[0]) ** 2 +
        (point1[1] - point2[1]) ** 2
    )

# ---------- STEP 6: CAPTURE PHOTO ----------
def capture_photo(img):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    filename = "photo_" + timestamp + ".jpg"

    cv2.imwrite(filename, img)

    return filename

# ---------- STEP 7: START WEBCAM ----------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access webcam.")
    hands.close()
    raise SystemExit

MAIN = "Gesture Controlled Photo App"

cv2.namedWindow(MAIN, cv2.WINDOW_NORMAL)

# ---------- STEP 8: MAIN LOOP ----------
while True:

    success, img = cap.read()

    if not success:
        print("Could not read camera.")
        break

    img = cv2.flip(img, 1)

    h, w = img.shape[:2]

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    now = time.time()

    gesture = None
    captured = False

    # ---------- DETECT HAND ----------
    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        draw.draw_landmarks(
            img,
            hand,
            H.HAND_CONNECTIONS
        )

        lm = hand.landmark

        tips = {
            name: (
                int(lm[index].x * w),
                int(lm[index].y * h)
            )
            for name, index in ids.items()
        }

        thumb = tips["thumb"]

        # Calculate distances between thumb and fingers
        distances = {
            name: distance(thumb, tips[name])
            for name in ["index", "middle", "ring", "pinky"]
        }

        # ---------- THUMB + INDEX: CAPTURE ----------
        if distances["index"] < CAPTURE_LIMIT:

            gesture = "capture"

        else:

            # ---------- FILTER GESTURES ----------
            finger = min(
                ["middle", "ring", "pinky"],
                key=lambda name: distances[name]
            )

            if distances[finger] < DISTANCE_LIMIT:
                gesture = finger

        # ---------- PERFORM GESTURE ----------
        if gesture != previous_gesture and gesture is not None:

            if now - last_action >= DEBOUNCE:

                if gesture == "capture":

                    filtered = apply_filter(img.copy(), current_filter)

                    filename = capture_photo(filtered)

                    message = "PHOTO SAVED: " + filename

                    print(message)

                    captured = True

                elif gesture == "middle":

                    current_filter = "GRAYSCALE"

                    message = "Grayscale filter applied!"

                    print(message)

                elif gesture == "ring":

                    current_filter = "SEPIA"

                    message = "Sepia filter applied!"

                    print(message)

                elif gesture == "pinky":

                    # Alternate between Negative and Blur
                    if pinky_toggle == 0:
                        current_filter = "NEGATIVE"
                        pinky_toggle = 1
                    else:
                        current_filter = "BLUR"
                        pinky_toggle = 0

                    message = current_filter + " filter applied!"

                    print(message)

                last_action = now
                message_time = now

        previous_gesture = gesture

    else:

        previous_gesture = None

    # ---------- STEP 9: APPLY FILTER ----------
    output = apply_filter(img, current_filter)

    # ---------- STEP 10: DISPLAY INFORMATION ----------
    cv2.putText(
        output,
        "FILTER: " + current_filter,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        "Thumb + Index: Capture",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "Middle: Gray | Ring: Sepia",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "Pinky: Negative / Blur",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # Show temporary feedback
    if now - message_time < 2.5:

        cv2.putText(
            output,
            message[:65],
            (20, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    cv2.imshow(MAIN, output)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------- STEP 11: CLEANUP ----------
cap.release()

cv2.destroyAllWindows()

hands.close()

print("Gesture Photo App closed.")
