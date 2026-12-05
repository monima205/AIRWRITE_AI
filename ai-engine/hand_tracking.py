
import cv2
import mediapipe as mp
import numpy as np
import math
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. SETTINGS
# ==========================================

HEIGHT = 700
CANVAS_WIDTH = 800
CAMERA_WIDTH = 400

BRUSH_SIZE = 5
BRUSH_COLOR = (0, 0, 0)

# Pinch sensitivity
PINCH_START = 0.30
PINCH_RELEASE = 0.42

# Smoothing: lower = smoother, higher = faster response
SMOOTHING = 0.35

canvas = np.ones(
    (HEIGHT, CANVAS_WIDTH, 3),
    dtype=np.uint8
) * 255


# ==========================================
# 2. MEDIAPIPE MODEL
# ==========================================

MODEL_PATH = "ai-engine/models/hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.7
)

landmarker = vision.HandLandmarker.create_from_options(
    options
)


# ==========================================
# 3. WEBCAM SETUP
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("ERROR: Webcam not found!")
    landmarker.close()
    exit()

previous_point = None
smoothed_point = None

is_drawing = False
last_timestamp = 0

print("====================================")
print("       AIRWRITE AI - VERSION 2")
print("====================================")
print("Pinch thumb and index finger to draw")
print("Release fingers to stop drawing")
print("C = Clear canvas")
print("Q = Quit")


# ==========================================
# 4. MAIN LOOP
# ==========================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Webcam frame error!")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Unique increasing timestamp
        timestamp = max(
            last_timestamp + 1,
            int(time.monotonic() * 1000)
        )

        last_timestamp = timestamp

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        drawing_active = False
        pinch_ratio = 0.0

        # ==================================
        # 5. HAND DETECTION
        # ==================================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Draw all 21 landmarks
            for landmark in hand:

                px = int(landmark.x * frame.shape[1])
                py = int(landmark.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (px, py),
                    4,
                    (0, 255, 0),
                    -1
                )

            # Finger landmarks
            thumb = hand[4]
            index = hand[8]

            wrist = hand[0]
            middle_mcp = hand[9]

            # Palm size for adaptive detection
            palm_size = math.hypot(
                wrist.x - middle_mcp.x,
                wrist.y - middle_mcp.y
            )

            finger_distance = math.hypot(
                thumb.x - index.x,
                thumb.y - index.y
            )

            if palm_size > 0.0001:

                pinch_ratio = finger_distance / palm_size

            # Hysteresis: different start/release thresholds
            if not is_drawing:

                if pinch_ratio < PINCH_START:
                    is_drawing = True

            else:

                if pinch_ratio > PINCH_RELEASE:
                    is_drawing = False

            drawing_active = is_drawing

            # Finger positions on webcam
            thumb_x = int(thumb.x * frame.shape[1])
            thumb_y = int(thumb.y * frame.shape[0])

            index_x = int(index.x * frame.shape[1])
            index_y = int(index.y * frame.shape[0])

            # ==================================
            # 6. DRAWING WITH SMOOTHING
            # ==================================

            if drawing_active:

                target_x = int(index.x * CANVAS_WIDTH)
                target_y = int(index.y * HEIGHT)

                target_x = max(
                    0,
                    min(CANVAS_WIDTH - 1, target_x)
                )

                target_y = max(
                    0,
                    min(HEIGHT - 1, target_y)
                )

                if smoothed_point is None:

                    smoothed_point = (
                        float(target_x),
                        float(target_y)
                    )

                else:

                    smooth_x = (
                        SMOOTHING * target_x
                        + (1 - SMOOTHING) * smoothed_point[0]
                    )

                    smooth_y = (
                        SMOOTHING * target_y
                        + (1 - SMOOTHING) * smoothed_point[1]
                    )

                    smoothed_point = (
                        smooth_x,
                        smooth_y
                    )

                current_point = (
                    int(smoothed_point[0]),
                    int(smoothed_point[1])
                )

                if previous_point is not None:

                    cv2.line(
                        canvas,
                        previous_point,
                        current_point,
                        BRUSH_COLOR,
                        BRUSH_SIZE,
                        cv2.LINE_AA
                    )

                previous_point = current_point

                # Red fingertip indicator
                cv2.circle(
                    frame,
                    (index_x, index_y),
                    10,
                    (0, 0, 255),
                    -1
                )

            else:

                previous_point = None
                smoothed_point = None

            # Thumb-index connection
            cv2.line(
                frame,
                (thumb_x, thumb_y),
                (index_x, index_y),
                (255, 0, 0),
                2
            )

            # Pinch ratio debug information
            cv2.putText(
                frame,
                f"Pinch: {pinch_ratio:.2f}",
                (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

        else:

            # Reset if hand disappears
            is_drawing = False
            previous_point = None
            smoothed_point = None

        # ==================================
        # 7. STATUS DISPLAY
        # ==================================

        if drawing_active:

            status = "DRAWING"
            status_color = (0, 200, 0)

        elif result.hand_landmarks:

            status = "HAND DETECTED - READY"
            status_color = (0, 200, 255)

        else:

            status = "NO HAND DETECTED"
            status_color = (0, 0, 255)

        cv2.putText(
            frame,
            status,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            status_color,
            2
        )

        # ==================================
        # 8. CANVAS PANEL
        # ==================================

        canvas_display = canvas.copy()

        cv2.putText(
            canvas_display,
            "AIRWRITE AI - WHITE CANVAS",
            (25, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (120, 120, 120),
            2
        )

        # ==================================
        # 9. SPLIT SCREEN
        # ==================================

        camera_panel = cv2.resize(
            frame,
            (CAMERA_WIDTH, HEIGHT)
        )

        workspace = np.hstack(
            (canvas_display, camera_panel)
        )

        cv2.imshow(
            "AirWrite AI - Virtual Writing Workspace",
            workspace
        )

        # ==================================
        # 10. KEYBOARD CONTROLS
        # ==================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('c'):

            canvas[:] = 255
            previous_point = None
            smoothed_point = None

            print("Canvas cleared!")

finally:

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()

    print("AirWrite AI Closed!")
