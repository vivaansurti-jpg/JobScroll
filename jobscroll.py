"""
JobScroll — a tiny, calm doomscrolling nudge.

Watches your webcam. If your head stays tilted down (phone-in-lap posture)
for a few seconds straight, it opens a McDonald's job application in your
browser. That's it. No data is stored or sent anywhere; everything happens
locally in this one process, and the camera feed never leaves your machine.

Head-pose math (solvePnP + 3D face model) is adapted from the approach used
in open-source head-pose / drowsiness-detection projects, e.g.:
  - https://github.com/KarimIbrahim11/Drowsiness-Detection-and-Head-pose-Estimation
  - https://github.com/hanifabd/realtime-head-pose-detection
Landmark detection uses Google's MediaPipe Face Landmarker (Tasks API). The
model file (~4 MB) is downloaded automatically next to this script the first
time you run it.

Run:
    pip install -r requirements.txt
    python jobscroll.py

Quit anytime with 'q' in the preview window, or Ctrl+C in the terminal.
"""

import os
import sys

sys.dont_write_bytecode = True  # never write a __pycache__ folder

# Quiet down MediaPipe/TensorFlow's C++ logging before those libraries load.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import json
import subprocess
import time
import urllib.request
import webbrowser
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ---- tune these if it fires too eagerly / not eagerly enough ----
PITCH_DOWN_THRESHOLD_DEG = 10   # how far "down" counts as doomscrolling
HOLD_SECONDS = 1                # how long you have to hold that pose
COOLDOWN_SECONDS = 3            # minimum gap between triggers (just enough to avoid double-firing on one glance)
RESET_PITCH_DEG = 5             # lift your head back below this angle to "re-arm" the next trigger
APPLICATION_URL = "https://jobs.mchire.com/"

# Camera to use. Leave as None to auto-detect the built-in webcam and skip
# any camera with "iPhone" in its name (Continuity Camera). If auto-detect
# ever picks the wrong one, set this to a specific number (0, 1, 2...) to
# override it.
CAMERA_INDEX = None

MODEL_FILENAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def ensure_model():
    """Download the face landmark model next to this script if it's missing."""
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILENAME)
    if not os.path.exists(model_path):
        print("First run: downloading face landmark model (~4 MB)...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("Done.")
    return model_path


def pick_camera_index():
    """Auto-pick the built-in webcam, skipping anything named like an iPhone
    (Continuity Camera). Falls back to CAMERA_INDEX (or 0) if this fails for
    any reason, e.g. non-Mac systems where system_profiler doesn't exist."""
    if CAMERA_INDEX is not None:
        return CAMERA_INDEX
    try:
        out = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True, text=True, timeout=5,
        )
        cameras = json.loads(out.stdout).get("SPCameraDataType", [])
        for i, cam in enumerate(cameras):
            name = cam.get("_name", "")
            if "iphone" not in name.lower():
                print(f"Using camera: {name} (index {i})")
                return i
    except Exception:
        pass
    return 0

# Generic 3D face model points (mm), used with solvePnP to estimate pose.
# Order must match the MediaPipe landmark indices below.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # nose tip           -> landmark 1
    (0.0, -63.6, -12.5),      # chin                -> landmark 152
    (-43.3, 32.7, -26.0),     # left eye left corner-> landmark 33
    (43.3, 32.7, -26.0),      # right eye right corner -> landmark 263
    (-28.9, -28.9, -24.1),    # left mouth corner   -> landmark 61
    (28.9, -28.9, -24.1),     # right mouth corner  -> landmark 291
], dtype=np.float64)

LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


def get_pitch_degrees(landmarks, frame_w, frame_h):
    """Return head pitch in degrees; positive = tilted down."""
    image_points = np.array([
        (landmarks[i].x * frame_w, landmarks[i].y * frame_h)
        for i in LANDMARK_IDS
    ], dtype=np.float64)

    focal_length = frame_w
    center = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    ok, rotation_vec, _ = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    pose_mat = cv2.hconcat((rotation_mat, np.zeros((3, 1))))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    pitch = float(euler_angles[0])

    # normalize into a -90..90 range where positive = looking down
    if pitch < -90:
        pitch += 180
    elif pitch > 90:
        pitch -= 180
    return pitch


def main():
    model_path = ensure_model()

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(pick_camera_index())
    if not cap.isOpened():
        print("Couldn't open the webcam. Is another app using it?")
        return

    down_since = None
    last_triggered = 0.0
    start_time = time.time()
    last_print = 0.0
    pitch_history = deque(maxlen=8)  # smooths out single noisy frames
    armed = True  # must return near level before it can fire again

    print("JobScroll is watching. Press 'q' in the preview window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            status = "no face"
            if result.face_landmarks:
                pitch = get_pitch_degrees(result.face_landmarks[0], w, h)
                if pitch is not None:
                    pitch_history.append(pitch)
                    smoothed_pitch = sum(pitch_history) / len(pitch_history)
                    is_down = smoothed_pitch > PITCH_DOWN_THRESHOLD_DEG
                    status = f"pitch {pitch:.0f} (avg {smoothed_pitch:.0f}) deg"

                    now = time.time()
                    if smoothed_pitch < RESET_PITCH_DEG:
                        armed = True
                    if now - last_print > 1:
                        print(status + (" | armed" if armed else " | waiting for reset"))
                        last_print = now
                    if is_down:
                        if down_since is None:
                            down_since = now
                        held = now - down_since
                        status += f" | down {held:.1f}s"

                        if armed and held >= HOLD_SECONDS and (now - last_triggered) > COOLDOWN_SECONDS:
                            print("Caught you doomscrolling. Opening a job application...")
                            # Open in the system's actual default browser
                            # (Safari, Chrome, Firefox, whatever you have set),
                            # rather than assuming a specific one is installed.
                            open_result = subprocess.run(
                                ["open", APPLICATION_URL],
                                capture_output=True, text=True,
                            )
                            if open_result.returncode != 0:
                                print("Open failed, falling back:", open_result.stderr.strip())
                                webbrowser.open(APPLICATION_URL)
                            last_triggered = now
                            down_since = None
                            armed = False  # won't fire again until you lift your head back up
                    else:
                        down_since = None

            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
            cv2.imshow("JobScroll (press q to quit)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
