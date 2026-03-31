from flask import Flask, render_template, Response, request, redirect
import cv2
import mediapipe as mp
import numpy as np
import math
import os

app = Flask(__name__)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker_lite.task")


def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


def draw_text(img, text, pos, color=(255, 255, 255), scale=0.8, thickness=2):
    cv2.putText(
        img,
        text,
        pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_landmarks(frame, landmarks, connections):
    h, w, _ = frame.shape

    for start_idx, end_idx in connections:
        x1 = int(landmarks[start_idx].x * w)
        y1 = int(landmarks[start_idx].y * h)
        x2 = int(landmarks[end_idx].x * w)
        y2 = int(landmarks[end_idx].y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
    (27, 31), (28, 32)
]


def get_landmarker():
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return PoseLandmarker.create_from_options(options)


def generate_frames(mode):
    cap = cv2.VideoCapture(0)
    counter = 0
    stage = None
    frame_timestamp_ms = 0

    with get_landmarker() as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            frame_timestamp_ms += 33

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                draw_landmarks(frame, landmarks, POSE_CONNECTIONS)

                try:
                    if mode == "left":
                        shoulder = [landmarks[11].x, landmarks[11].y]
                        elbow = [landmarks[13].x, landmarks[13].y]
                        wrist = [landmarks[15].x, landmarks[15].y]

                        angle = calculate_angle(shoulder, elbow, wrist)

                        if angle > 160:
                            stage = "down"
                        if angle < 40 and stage == "down":
                            stage = "up"
                            counter += 1

                        draw_text(frame, f"LEFT CURLS: {counter}", (20, 40), (0, 255, 255))
                        draw_text(frame, f"ANGLE: {int(angle)}", (20, 80), (0, 255, 255))
                        draw_text(frame, f"STAGE: {stage}", (20, 120), (0, 255, 255))

                    elif mode == "right":
                        shoulder = [landmarks[12].x, landmarks[12].y]
                        elbow = [landmarks[14].x, landmarks[14].y]
                        wrist = [landmarks[16].x, landmarks[16].y]

                        angle = calculate_angle(shoulder, elbow, wrist)

                        if angle > 160:
                            stage = "down"
                        if angle < 40 and stage == "down":
                            stage = "up"
                            counter += 1

                        draw_text(frame, f"RIGHT CURLS: {counter}", (20, 40), (255, 255, 0))
                        draw_text(frame, f"ANGLE: {int(angle)}", (20, 80), (255, 255, 0))
                        draw_text(frame, f"STAGE: {stage}", (20, 120), (255, 255, 0))

                    elif mode == "squat":
                        hip = [landmarks[24].x, landmarks[24].y]
                        knee = [landmarks[26].x, landmarks[26].y]
                        ankle = [landmarks[28].x, landmarks[28].y]

                        angle = calculate_angle(hip, knee, ankle)

                        if angle > 160:
                            stage = "up"
                        if angle < 90 and stage == "up":
                            stage = "down"
                            counter += 1

                        draw_text(frame, f"SQUATS: {counter}", (20, 40), (255, 0, 255))
                        draw_text(frame, f"ANGLE: {int(angle)}", (20, 80), (255, 0, 255))
                        draw_text(frame, f"STAGE: {stage}", (20, 120), (255, 0, 255))

                    elif mode == "pushup":
                        shoulder = [landmarks[12].x, landmarks[12].y]
                        elbow = [landmarks[14].x, landmarks[14].y]
                        wrist = [landmarks[16].x, landmarks[16].y]

                        angle = calculate_angle(shoulder, elbow, wrist)

                        if angle > 160:
                            stage = "up"
                        if angle < 90 and stage == "up":
                            stage = "down"
                            counter += 1

                        draw_text(frame, f"PUSHUPS: {counter}", (20, 40), (0, 165, 255))
                        draw_text(frame, f"ANGLE: {int(angle)}", (20, 80), (0, 165, 255))
                        draw_text(frame, f"STAGE: {stage}", (20, 120), (0, 165, 255))

                except Exception:
                    pass

            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
            )

    cap.release()

@app.route('/')
def home():
    return redirect('/api')
@app.route('/api', methods=['GET'])
def index():
    return render_template('request_page.html')


@app.route('/video_feed_left')
def video_feed_left():
    return Response(generate_frames("left"), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed_right')
def video_feed_right():
    return Response(generate_frames("right"), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed_pushup')
def video_feed_pushup():
    return Response(generate_frames("pushup"), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed_squat')
def video_feed_squat():
    return Response(generate_frames("squat"), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/show')
def show():
    subject = request.args.get('sub')
    return redirect(f'/video_feed_{subject}')


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=False)