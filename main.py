import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageSequence
import time
import urllib.request
import os

# ── MediaPipe 0.10.x Tasks API ──────────────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# ── Model download helpers ───────────────────────────────────────────────────
HAND_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
FACE_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
HAND_MODEL_PATH = "hand_landmarker.task"
FACE_MODEL_PATH = "face_landmarker.task"

def _download(url, path):
    if not os.path.exists(path):
        print(f"Downloading {path} …")
        urllib.request.urlretrieve(url, path)
        print("Done.")

_download(HAND_MODEL_URL, HAND_MODEL_PATH)
_download(FACE_MODEL_URL, FACE_MODEL_PATH)

# ── GIF / WebP loader ───────────────────────────────────────────────────────
def load_image_frames(path):
    try:
        img = Image.open(path)
        frames = []
        for frame in ImageSequence.Iterator(img):
            frame = frame.convert("RGBA")
            cv_img = np.array(frame)
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_RGBA2BGRA)
            frames.append(cv_img)
        return frames
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return []

images = {
    'default': load_image_frames('cats/default.webp'),
    'chup':    load_image_frames('cats/chup.gif'),
    'lick':    load_image_frames('cats/lick.gif'),
    'rocked':  load_image_frames('cats/rocked.gif'),
}

def get_current_frame(frames, start_time, fps=10):
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]
    elapsed = time.time() - start_time
    frame_index = int(elapsed * fps) % len(frames)
    return frames[frame_index]

# ── Gesture detectors (same logic, new landmark wrapper) ────────────────────
def is_shaka_gesture(lm):
    index_folded  = lm[8].y  > lm[6].y
    middle_folded = lm[12].y > lm[10].y
    ring_folded   = lm[16].y > lm[14].y
    pinky_extended = lm[20].y < lm[18].y
    thumb_extended = abs(lm[4].x - lm[17].x) > abs(lm[3].x - lm[17].x)
    return index_folded and middle_folded and ring_folded and pinky_extended and thumb_extended

def is_shh_gesture(hand_lm, face_lm):
    index_extended = hand_lm[8].y  < hand_lm[6].y
    middle_folded  = hand_lm[12].y > hand_lm[10].y
    ring_folded    = hand_lm[16].y > hand_lm[14].y
    pinky_folded   = hand_lm[20].y > hand_lm[18].y

    if index_extended and middle_folded and ring_folded and pinky_folded:
        if face_lm:
            index_tip  = hand_lm[8]
            mouth_top  = face_lm[13]
            mouth_bot  = face_lm[14]
            dist_x = abs(index_tip.x - (mouth_top.x + mouth_bot.x) / 2)
            dist_y = abs(index_tip.y - (mouth_top.y + mouth_bot.y) / 2)
            if dist_x < 0.2 and dist_y < 0.2:
                return True
        else:
            return True
    return False

def is_tongue_out(face_lm):
    top_lip   = face_lm[13]
    bottom_lip = face_lm[14]
    return (bottom_lip.y - top_lip.y) > 0.05

# ── Drawing helper (replaces mp_drawing.draw_landmarks) ─────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

def draw_hand_landmarks(image, landmarks, h, w):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(image, pts[a], pts[b], (0, 255, 0), 2)
    for pt in pts:
        cv2.circle(image, pt, 4, (255, 0, 0), -1)

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    # Build detectors
    hand_opts = mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    hand_cfg  = mp_vision.HandLandmarkerOptions(
        base_options=hand_opts,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    hand_detector = mp_vision.HandLandmarker.create_from_options(hand_cfg)

    face_opts = mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
    face_cfg  = mp_vision.FaceLandmarkerOptions(
        base_options=face_opts,
        num_faces=1,
        min_face_detection_confidence=0.7,
        min_face_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    face_detector = mp_vision.FaceLandmarker.create_from_options(face_cfg)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera index 0 failed, trying index 1 …")
        cap = cv2.VideoCapture(1)

    current_gesture   = 'default'
    gesture_start_time = time.time()
    print("Press 'q' or ESC to exit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        hand_result = hand_detector.detect(mp_img)
        face_result = face_detector.detect(mp_img)

        # Extract flat landmark lists
        hand_lm = hand_result.hand_landmarks[0] if hand_result.hand_landmarks else None
        face_lm = face_result.face_landmarks[0] if face_result.face_landmarks else None

        detected_gesture = 'default'

        if hand_lm:
            draw_hand_landmarks(frame, hand_lm, h, w)
            if is_shaka_gesture(hand_lm):
                detected_gesture = 'rocked'
            elif is_shh_gesture(hand_lm, face_lm):
                detected_gesture = 'chup'

        if detected_gesture == 'default' and face_lm:
            if is_tongue_out(face_lm):
                detected_gesture = 'lick'

        if detected_gesture != current_gesture:
            current_gesture    = detected_gesture
            gesture_start_time = time.time()

        cat_img_bgra = get_current_frame(images[current_gesture], gesture_start_time)
        if cat_img_bgra is not None:
            cv2.imshow('Cat Reaction', cat_img_bgra)

        cv2.imshow('Webcam Feed', frame)

        key = cv2.waitKey(5) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
