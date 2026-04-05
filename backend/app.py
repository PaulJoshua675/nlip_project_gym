from flask import Flask, render_template, Response, request, redirect, url_for, session, flash
import cv2
import mediapipe as mp
import numpy as np
import math
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this to a random secret key
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker_lite.task")

# Simple user database (in production, use a real database)
users = {'admin': 'password'}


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

    cap.release()

@app.route('/')
def index():
    if 'username' in session:
        return redirect(url_for('home'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and users[username] == password:
            session['username'] = username
            return redirect(url_for('home'))
        else:
            flash('Invalid credentials')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/home')
def home():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('home.html')

@app.route('/api', methods=['GET'])
def api():
    if 'username' not in session:
        return redirect(url_for('login'))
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
    return render_template('index.html', subject=subject)

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    if 'video' not in request.files:
        flash('No video file')
        return redirect(url_for('home'))
    
    file = request.files['video']
    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('home'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return redirect(url_for('analyze', filename=filename))
    
    flash('Invalid file type')
    return redirect(url_for('home'))

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'mp4', 'avi', 'mov', 'mkv'}

@app.route('/analyze/<filename>')
def analyze(filename):
    if 'username' not in session:
        return redirect(url_for('login'))
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        flash('File not found')
        return redirect(url_for('home'))
    
    # Analyze the video
    analysis_results = analyze_video(filepath)
    
    return render_template('results.html', results=analysis_results, filename=filename)

def analyze_video(filepath):
    cap = cv2.VideoCapture(filepath)
    angles_data = []
    frame_count = 0
    
    with get_landmarker() as landmarker:
        while cap.isOpened() and frame_count < 100:  # Limit to 100 frames for demo
            ret, frame = cap.read()
            if not ret:
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(mp_image, frame_count * 33)
            
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                try:
                    # Calculate key angles
                    left_elbow = calculate_angle(
                        [landmarks[11].x, landmarks[11].y],  # shoulder
                        [landmarks[13].x, landmarks[13].y],  # elbow
                        [landmarks[15].x, landmarks[15].y]   # wrist
                    )
                    right_elbow = calculate_angle(
                        [landmarks[12].x, landmarks[12].y],
                        [landmarks[14].x, landmarks[14].y],
                        [landmarks[16].x, landmarks[16].y]
                    )
                    left_knee = calculate_angle(
                        [landmarks[23].x, landmarks[23].y],  # hip
                        [landmarks[25].x, landmarks[25].y],  # knee
                        [landmarks[27].x, landmarks[27].y]   # ankle
                    )
                    right_knee = calculate_angle(
                        [landmarks[24].x, landmarks[24].y],
                        [landmarks[26].x, landmarks[26].y],
                        [landmarks[28].x, landmarks[28].y]
                    )
                    
                    angles_data.append({
                        'frame': frame_count,
                        'left_elbow': left_elbow,
                        'right_elbow': right_elbow,
                        'left_knee': left_knee,
                        'right_knee': right_knee
                    })
                except:
                    pass
            
            frame_count += 1
    
    cap.release()
    
    if not angles_data:
        return {'error': 'No pose detected in video'}
    
    # Calculate averages and provide suggestions
    avg_left_elbow = np.mean([d['left_elbow'] for d in angles_data])
    avg_right_elbow = np.mean([d['right_elbow'] for d in angles_data])
    avg_left_knee = np.mean([d['left_knee'] for d in angles_data])
    avg_right_knee = np.mean([d['right_knee'] for d in angles_data])
    
    suggestions = []
    
    # Elbow suggestions (for bicep curls)
    if avg_left_elbow < 30 or avg_left_elbow > 170:
        suggestions.append("Left arm: Ensure full range of motion in bicep curls - curl until arms are fully flexed and extended.")
    if avg_right_elbow < 30 or avg_right_elbow > 170:
        suggestions.append("Right arm: Ensure full range of motion in bicep curls - curl until arms are fully flexed and extended.")
    
    # Knee suggestions (for squats)
    if avg_left_knee > 120:
        suggestions.append("Left leg: In squats, bend knees more deeply to engage glutes and hamstrings properly.")
    if avg_right_knee > 120:
        suggestions.append("Right leg: In squats, bend knees more deeply to engage glutes and hamstrings properly.")
    
    if avg_left_knee < 60:
        suggestions.append("Left leg: Avoid bending knees too much in squats to prevent strain.")
    if avg_right_knee < 60:
        suggestions.append("Right leg: Avoid bending knees too much in squats to prevent strain.")
    
    # General posture
    elbow_diff = abs(avg_left_elbow - avg_right_elbow)
    knee_diff = abs(avg_left_knee - avg_right_knee)
    
    if elbow_diff > 20:
        suggestions.append("Work on balancing both arms - they should move symmetrically.")
    if knee_diff > 20:
        suggestions.append("Ensure both legs are working equally in exercises like squats.")
    
    if not suggestions:
        suggestions.append("Great form! Keep up the good work.")
    
    return {
        'avg_angles': {
            'left_elbow': round(avg_left_elbow, 1),
            'right_elbow': round(avg_right_elbow, 1),
            'left_knee': round(avg_left_knee, 1),
            'right_knee': round(avg_right_knee, 1)
        },
        'suggestions': suggestions,
        'frames_analyzed': len(angles_data)
    }