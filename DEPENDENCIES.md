Dependencies for ironmetrics-ai

- mediapipe (>=0.10)
- numpy
- opencv-python (or opencv-python-headless for headless environments)
- streamlit-webrtc

Install via pip:

pip install mediapipe numpy opencv-python streamlit-webrtc

Notes:

- The app auto-downloads the Mediapipe Pose Landmarker model (`pose_landmarker_lite.task`) to `models/` the first time it runs when using the newer `mediapipe.tasks` API. If you prefer the legacy `mp.solutions` API, install a legacy mediapipe version (not recommended): `pip install 'mediapipe==0.8.10'`.

Or add to `requirements.txt`:

mediapipe
numpy
opencv-python
streamlit-webrtc
