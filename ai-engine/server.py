
import base64
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

app = FastAPI(title="AirWrite AI Hand Tracking API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "hand_landmarker.task"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Hand model not found: {MODEL_PATH}"
    )


# --------------------------------------------------
# MEDIAPIPE CONFIGURATION
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.45,
    min_hand_presence_confidence=0.45,
    min_tracking_confidence=0.45
)

landmarker = HandLandmarker.create_from_options(options)


# --------------------------------------------------
# API ROUTES
# --------------------------------------------------

@app.get("/")
async def home():
    return {
        "success": True,
        "message": "AirWrite AI Hand Tracking API is running",
        "hand_tracking": True,
        "model_loaded": MODEL_PATH.exists()
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "hand_tracking": "ready",
        "model": "MediaPipe Hand Landmarker"
    }


# --------------------------------------------------
# IMAGE DECODER
# --------------------------------------------------

def decode_camera_image(message):

    # Frontend sends JSON: {"image": "data:image/jpeg;base64,..."}
    try:
        payload = json.loads(message)

        if isinstance(payload, dict):
            image_data = payload.get("image", "")
        else:
            image_data = message

    except json.JSONDecodeError:
        # Also support sending a raw data URL.
        image_data = message

    if not image_data:
        raise ValueError("No image received from frontend")

    # Remove data URL prefix.
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    image_bytes = base64.b64decode(image_data)

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise ValueError("Could not decode camera image")

    return frame


# --------------------------------------------------
# HAND LANDMARK CONVERTER
# --------------------------------------------------

def convert_landmarks(hand):

    return [
        {
            "x": float(point.x),
            "y": float(point.y),
            "z": float(point.z)
        }
        for point in hand
    ]


# --------------------------------------------------
# WEBSOCKET HAND TRACKING
# --------------------------------------------------

@app.websocket("/ws/hand")
async def hand_tracking(websocket: WebSocket):

    await websocket.accept()

    timestamp_ms = 0

    print("AirWrite AI hand tracking connected")

    try:

        while True:

            message = await websocket.receive_text()

            try:

                frame = decode_camera_image(message)

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                rgb_frame = np.ascontiguousarray(rgb_frame)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # Frontend sends a frame approximately every 80 ms.
                timestamp_ms += 80

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                if result.hand_landmarks:

                    # Select the first detected hand.
                    hand = result.hand_landmarks[0]

                    landmarks = convert_landmarks(hand)

                    handedness = "Unknown"

                    if result.handedness and result.handedness[0]:
                        handedness = (
                            result.handedness[0][0].category_name
                        )

                    await websocket.send_json({
                        "success": True,
                        "detected": True,
                        "handedness": handedness,
                        "landmarks": landmarks
                    })

                else:

                    await websocket.send_json({
                        "success": True,
                        "detected": False,
                        "handedness": None,
                        "landmarks": None
                    })

            except Exception as error:

                print("Frame processing error:", str(error))

                await websocket.send_json({
                    "success": False,
                    "detected": False,
                    "handedness": None,
                    "landmarks": None,
                    "message": str(error)
                })

    except WebSocketDisconnect:

        print("Hand tracking client disconnected")

    except Exception as error:

        print("WebSocket error:", str(error))

    finally:

        print("Tracking session ended")


# --------------------------------------------------
# SHUTDOWN
# --------------------------------------------------

@app.on_event("shutdown")
def shutdown_event():

    landmarker.close()
    print("MediaPipe hand tracker closed")
