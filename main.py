import math
import random
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template_string


app = Flask(__name__)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

frame_lock = threading.Lock()
latest_frame = None
camera_error = ""

rains = [
    [random.randint(0, 1280), random.randint(-720, 720), random.randint(15, 30)]
    for _ in range(400)
]
hearts = []
lightning_bolts = []
flash = 0
current_filter = "NONE"
filter_text = ""
last_switch = 0
last_thunder = 0
finger_total = 0


def count_fingers(lm):
    count = 0
    if lm.landmark[4].x < lm.landmark[3].x:
        count += 1
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if lm.landmark[tip].y < lm.landmark[pip].y:
            count += 1
    return count


def finger_extended(lm, tip, pip):
    return lm.landmark[tip].y < lm.landmark[pip].y - 0.025


def detect_thumb_down(lm):
    return (
        lm.landmark[4].y > lm.landmark[2].y + 0.08
        and lm.landmark[4].y > lm.landmark[0].y
        and not finger_extended(lm, 8, 6)
        and not finger_extended(lm, 12, 10)
        and not finger_extended(lm, 16, 14)
        and not finger_extended(lm, 20, 18)
    )


def detect_laser_club(lm):
    return (
        finger_extended(lm, 8, 6)
        and finger_extended(lm, 12, 10)
        and not finger_extended(lm, 16, 14)
        and not finger_extended(lm, 20, 18)
    )


def detect_heart_gesture(hands_landmarks):
    if len(hands_landmarks) >= 2:
        for i in range(len(hands_landmarks)):
            for j in range(i + 1, len(hands_landmarks)):
                first = hands_landmarks[i].landmark
                second = hands_landmarks[j].landmark
                thumb_distance = math.hypot(
                    first[4].x - second[4].x,
                    first[4].y - second[4].y,
                )
                index_distance = math.hypot(
                    first[8].x - second[8].x,
                    first[8].y - second[8].y,
                )
                if thumb_distance < 0.18 and index_distance < 0.18:
                    return True

    for lm in hands_landmarks:
        thumb_index_distance = math.hypot(
            lm.landmark[4].x - lm.landmark[8].x,
            lm.landmark[4].y - lm.landmark[8].y,
        )
        if (
            thumb_index_distance < 0.08
            and finger_extended(lm, 12, 10)
            and finger_extended(lm, 16, 14)
            and finger_extended(lm, 20, 18)
        ):
            return True
    return False


def draw_heart(img, x, y, size, color):
    cv2.circle(img, (x - size // 2, y - size // 4), size // 2, color, -1)
    cv2.circle(img, (x + size // 2, y - size // 4), size // 2, color, -1)
    pts = np.array(
        [[x - size, y - size // 4], [x + size, y - size // 4], [x, y + size]],
        np.int32,
    )
    cv2.fillPoly(img, [pts], color)


def make_lightning(x_start):
    pts = [(x_start, 0)]
    x, y = x_start, 0
    while y < 500:
        y += random.randint(30, 80)
        x += random.randint(-60, 60)
        pts.append((x, y))
    return pts


def process_camera():
    global latest_frame, camera_error, rains, hearts, lightning_bolts
    global flash, current_filter, filter_text, last_switch, last_thunder, finger_total

    if not camera.isOpened():
        camera_error = "Kamera tidak tersedia"
        return

    while True:
        ret, frame = camera.read()
        if not ret:
            camera_error = "Tidak dapat membaca frame kamera"
            time.sleep(0.1)
            continue

        camera_error = ""
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        finger_total = 0
        centers = []
        fingertips = []
        thumb_down = False
        laser_club = False

        if results.multi_hand_landmarks:
            for lm in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    lm,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(180, 255, 0), thickness=2),
                )
                finger_total += count_fingers(lm)
                thumb_down = thumb_down or detect_thumb_down(lm)
                laser_club = laser_club or detect_laser_club(lm)
                centers.append(
                    (int(lm.landmark[9].x * w), int(lm.landmark[9].y * h))
                )
                for idx in [8, 12, 16, 20, 4]:
                    fingertips.append(
                        (int(lm.landmark[idx].x * w), int(lm.landmark[idx].y * h))
                    )

        now = time.time()
        if now - last_switch > 0.8:
            if detect_heart_gesture(
                results.multi_hand_landmarks if results.multi_hand_landmarks else []
            ):
                current_filter = "LOVE"
                filter_text = "FILTER: FLYING LOVE"
                last_switch = now
            elif thumb_down:
                current_filter = "STORM"
                filter_text = "FILTER: EXTREME THUNDERSTORM"
                last_switch = now
            elif laser_club:
                current_filter = "CYBER"
                filter_text = "FILTER: CYBERPUNK LASER CLUB"
                last_switch = now

        if current_filter == "STORM":
            frame = cv2.addWeighted(
                frame, 0.55, np.full_like(frame, (90, 50, 10)), 0.45, 0
            )
            for rain in rains:
                rain[0] -= 4
                rain[1] += rain[2]
                if rain[1] > h:
                    rain[1] = random.randint(-100, 0)
                    rain[0] = random.randint(0, w)
                if rain[0] < 0:
                    rain[0] = w
                cv2.line(
                    frame,
                    (rain[0], rain[1]),
                    (rain[0] - 6, rain[1] + 18),
                    (200, 220, 255),
                    1,
                )
            if now - last_thunder > random.randint(2, 4):
                last_thunder = now
                flash = 120
                lightning_bolts.append(make_lightning(random.randint(200, w - 200)))
            for pts in lightning_bolts:
                for i in range(len(pts) - 1):
                    cv2.line(frame, pts[i], pts[i + 1], (255, 255, 255), 3)
            if len(lightning_bolts) > 3:
                lightning_bolts.pop(0)
            if flash > 0:
                frame = cv2.addWeighted(
                    frame,
                    1,
                    np.full_like(frame, (255, 255, 255)),
                    flash / 255 * 0.6,
                    0,
                )
                flash -= 15

        elif current_filter == "LOVE":
            frame = cv2.addWeighted(
                frame, 0.75, np.full_like(frame, (180, 80, 200)), 0.25, 0
            )
            for fx, fy in fingertips:
                if random.random() < 0.6:
                    hearts.append(
                        [
                            fx,
                            fy,
                            random.randint(15, 35),
                            random.randint(-4, -1),
                            random.randint(-2, 2),
                            255,
                        ]
                    )
            new_hearts = []
            for hx, hy, size, vy, vx, life in hearts:
                hy += vy
                hx += vx
                life -= 2
                if life > 0 and hy > -50:
                    draw_heart(frame, hx, hy, size, (255, 0, 200))
                    new_hearts.append([hx, hy, size, vy, vx, life])
            hearts = new_hearts[-150:]
            for cx, cy in centers:
                draw_heart(frame, cx, cy - 90, 45, (0, 0, 255))

        elif current_filter == "CYBER":
            frame = cv2.applyColorMap(frame, cv2.COLORMAP_TURBO)
            frame = cv2.addWeighted(
                frame, 1.15, np.full_like(frame, (20, 5, 30)), 0.35, 0
            )
            cx, cy = w // 2, h // 2
            for radius in range(85, 260, 35):
                pulse = int(radius + math.sin(time.time() * 8) * 18)
                cv2.circle(frame, (cx, cy), pulse, (255, 0, 255), 5)
                cv2.circle(frame, (cx, cy), pulse - 12, (255, 255, 0), 2)
            for hx, hy in centers:
                for _ in range(24):
                    col = random.choice(
                        [(255, 0, 255), (255, 255, 0), (0, 255, 255)]
                    )
                    x2 = random.randint(0, w)
                    y2 = random.randint(0, h)
                    cv2.line(frame, (hx, hy), (x2, y2), col, random.randint(1, 5))
                cv2.circle(frame, (hx, hy), 48, (255, 255, 255), 3)
            for i in range(48):
                bh = int(
                    (math.sin(time.time() * 18 + i * 1.8) * 0.5 + 0.5) * 180 + 35
                )
                col = [(255, 0, 255), (255, 255, 0), (20, 255, 20)][i % 3]
                cv2.rectangle(
                    frame,
                    (i * 27, h - bh),
                    (i * 27 + 18, h),
                    col,
                    -1,
                )

        cv2.rectangle(frame, (0, 0), (w, 75), (0, 0, 0), -1)
        cv2.putText(
            frame,
            "Hand Tracking - Flying Love & High-FPS-Async",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        if filter_text:
            cv2.putText(
                frame,
                filter_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
        cv2.putText(
            frame,
            f"Jari: {finger_total}",
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        with frame_lock:
            latest_frame = frame.copy()


camera_thread = threading.Thread(target=process_camera, daemon=True)
camera_thread.start()


PAGE = """
<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Hand Tracking Filter</title>
  <style>
    :root { color-scheme: dark; }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      overflow: hidden;
      background: #090b10;
      font-family: Arial, Helvetica, sans-serif;
    }
    .stage {
      position: relative;
      width: 100vw;
      height: 100vh;
      background: #050505;
    }
    #feed {
      width: 100%;
      height: 100%;
      display: block;
      object-fit: contain;
    }
    .status {
      position: absolute;
      right: 14px;
      bottom: 14px;
      min-width: 210px;
      padding: 10px 12px;
      border: 1px solid rgba(0, 255, 255, 0.45);
      border-radius: 8px;
      background: rgba(0, 0, 0, 0.72);
      color: #fff;
      font-size: 13px;
      line-height: 1.7;
      backdrop-filter: blur(5px);
    }
    .status strong { color: #00ffff; }
  </style>
</head>
<body>
  <main class="stage">
    <img id="feed" src="/video_feed" alt="Tampilan kamera hand tracking">
    <div class="status">
      <div>Jari terdeteksi: <strong id="fingers">0</strong></div>
      <div>Filter: <strong id="filter">NONE</strong></div>
    </div>
  </main>
  <script>
    async function refreshStatus() {
      try {
        const response = await fetch('/status');
        const data = await response.json();
        document.getElementById('fingers').textContent = data.fingers;
        document.getElementById('filter').textContent = data.filter;
      } catch (_) {}
    }
    setInterval(refreshStatus, 400);
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/status")
def status():
    return jsonify(
        {
            "fingers": finger_total,
            "filter": current_filter,
            "error": camera_error,
        }
    )


def mjpeg_frames():
    while True:
        with frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()
        if frame is None:
            time.sleep(0.03)
            continue
        ok, jpeg = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    return Response(
        mjpeg_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)