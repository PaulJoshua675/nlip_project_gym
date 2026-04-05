<<<<<<< HEAD
# GymJam AI - Your AI-Powered Fitness Assistant

<img src="/assets/app.logomakr.com28ja6E-ezgif.com-crop.gif" style="width: 1000px;">

<div style="display: flex; justify-content: center;">
  <img src="assets/combo.jpg" alt="Squats" style="width: 100%; height: auto; margin-right: 5px;">
</div>

## 🚀 Features

- **🔐 Secure Login System**: User authentication with session management
- **📹 Video Upload & Analysis**: Upload workout videos for AI-powered pose analysis
- **💡 Intelligent Feedback**: Get personalized suggestions for improving your form
- **📊 Real-time Pose Detection**: Live camera feedback with angle measurements
- **🎯 Exercise Tracking**: Rep counting and form correction for multiple exercises
- **📱 Modern UI**: Beautiful, responsive web interface

## 🎯 Supported Exercises

- 💪 Bicep Curls (Left & Right arms)
- 🏋️ Push-ups
- 🦵 Squats

## 🛠️ Getting Started

### Prerequisites

- Python >= 3.9
- Webcam (for live exercises)
- Modern web browser with JavaScript enabled

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Sovik-Ghosh/GymJam-AI-assistant-using-mediapipe.git
   cd GymJam-AI-assistant-using-mediapipe
   ```

2. **Navigate to backend directory:**
   ```bash
   cd backend
   ```

3. **Create and activate virtual environment:**
   ```bash
   python -m venv my_env
   my_env\Scripts\activate  # On Windows
   # source my_env/bin/activate  # On macOS/Linux
   ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the application:**
   ```bash
   python app.py
   ```

6. **Open your browser and go to:**
   ```
   http://localhost:5000
   ```

## 📋 Usage

### For New Users
1. **Login**: Use demo credentials (username: `admin`, password: `password`)
2. **Upload Video**: Click "Analyze Your Workout Video" and select a video file
3. **View Results**: Get detailed analysis with angle measurements and improvement suggestions
4. **Live Exercises**: Try real-time pose detection with your camera

### Demo Credentials
- **Username**: admin
- **Password**: password

## 🔧 How It Works

### Video Analysis
1. Upload your workout video (MP4, AVI, MOV, MKV supported)
2. AI processes each frame using MediaPipe Pose Detection
3. Calculates joint angles for elbows and knees
4. Provides personalized feedback based on form analysis

### Real-time Detection
1. Grant camera permissions
2. Select your exercise
3. Perform the movement in front of your camera
4. Get live feedback on angles and rep counting

## 📊 Analysis Features

- **Joint Angle Measurement**: Precise calculation of elbow and knee angles
- **Form Assessment**: Automatic detection of proper exercise execution
- **Improvement Suggestions**: AI-generated tips for better technique
- **Rep Counting**: Automatic counting based on movement patterns

## 🏗️ Project Structure

```
GymJam-AI-assistant-using-mediapipe/
├── backend/
│   ├── app.py                 # Main Flask application
│   ├── pose_landmarker_lite.task  # MediaPipe model
│   ├── templates/             # HTML templates
│   │   ├── login.html        # Login page
│   │   ├── home.html         # Home dashboard
│   │   ├── results.html      # Analysis results
│   │   ├── index.html        # Live exercise page
│   │   └── request_page.html # Exercise selection
│   ├── uploads/              # Uploaded video storage
│   └── requirements.txt      # Python dependencies
├── assets/                   # Static assets
└── README.md
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- MediaPipe for pose detection capabilities
- Flask for the web framework
- OpenCV for video processing
   ```bash
   pip3 -r requirements.txt
   ```
## Framework

### Mediapipe:

![](assets/pipe.jpeg)

MediaPipe is an open-source framework developed by Google that provides a comprehensive solution for building machine learning (ML) pipelines to process multimedia data, including video, audio, and image streams. It is designed to facilitate the development of real-time perception and processing pipelines, particularly for tasks related to computer vision and media processing.

## Running the Simulation

1. Go to backend directory

2. Activate the virtual environment:
    ```bash
    source my_env/bin/activate
    ```
    

3. Run the code:
    ```bash
    python app.py
    ```

4. Copy and paste anyone of the url in a browser.
    - Left Bicep Curl:
        ```
        http://localhost:5000/video_feed_left
        ```
    - Right Bicep Curl:
        ```
        http://localhost:5000/video_feed_right
        ```
    - Pushup:
        ```
        http://localhost:5000/video_feed_pushup
        ```
    - Squat:
        ```
        http://localhost:5000/video_feed_squat
        ```

5. Observe and follow the instructions on the browser for the correct form of exercise.

## Exercise Overview

<div style="display: flex; justify-content: center;">
  <img src="assets/squats.jpg" alt="Squats" style="width: 55%; height: 240px; margin-right: 5px;">
  <img src="assets/pushup.png" alt="Pushup" style="width: 43%; margin-left: 5px;">
</div>

## Customizing and Extending

Feel free to customize the project to implement your strategies and behaviors for extending exercise variations.

You can modify the existing controllers or create new ones.
1. [PoseModule.py](backend/PoseModule.py) is the base file containing different functions for calculating angle, tracking position, capturing video feed.
2. [app.py](backend/app.py) uses flask to render captured webcame frames to webpage
3. [pose_left.py](backend/pose_left.py) calculates and corrects left arm bicep curl
4. [pose_right.py](backend/pose_right.py) calculates and corrects right arm bicep curl
5. [pose_pushup.py](backend/pose_pushup.py) calculates and corrects pushup using coordinates from the left side
6. [pose_squat.py](backend/pose_squat.py) calculates and corrects squat using coordinates from the left side

Additionally, you can explore advanced features provided by [Mediapipe](https://developers.google.com/mediapipe).

## Contributing

If you would like to contribute to this project, please follow our [contribution guidelines](CONTRIBUTING.md). We welcome bug reports, feature requests, and pull requests.

## License

This project is licensed under the [Apache License 2.0](LICENSE).
=======
# nlip_project_gym
>>>>>>> ba3b56814f444306f4e00377dbe2e0daf0c2d15d
