import numpy as np
try:
    import mediapipe as mp
except ImportError:
    try:
        import streamlit as st
        st.error("Vision engine unavailable: mediapipe is required. Please check requirements.txt")
    except Exception:
        # streamlit may not be available in non-app contexts; ignore if it fails
        pass
    mp = None

class IronVision:
    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    MODEL_PATH = "models/pose_landmarker_lite.task"

    def __init__(self):
        # If mediapipe isn't available, fail gracefully (don't raise) so the Streamlit app stays alive.
        if mp is None:
            self.api = None
            return

        # Figure out which API is available and initialize accordingly.
        if hasattr(mp, "solutions"):
            # Legacy API (mp.solutions.pose)
            self.api = "solutions"
            self.mp_pose = mp.solutions.pose
            # Create a Pose processor for drawing from frames
            self._pose = self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        elif hasattr(mp, "tasks"):
            # New Tasks API
            self.api = "tasks"
            # Ensure model is available
            self._ensure_model()
            # Import required helpers
            from mediapipe.tasks.python.vision import pose_landmarker
            from mediapipe.tasks.python.vision.core import image as mp_image

            self._pose_landmarker_module = pose_landmarker
            self._mp_image = mp_image

            # Create a PoseLandmarker in IMAGE mode by default
            try:
                self.pose = pose_landmarker.PoseLandmarker.create_from_model_path(self.MODEL_PATH)
            except Exception as e:
                # Make failures here non-fatal to keep app running; surface the message via streamlit when possible.
                try:
                    import streamlit as st
                    st.error(f"Failed to create PoseLandmarker from model: {e}")
                except Exception:
                    pass
                self.api = None
                self.pose = None
        else:
            # Unsupported mediapipe layout -- surface via Streamlit and disable vision
            try:
                import streamlit as st
                st.error("Unsupported mediapipe installation: no 'solutions' or 'tasks' API was found")
            except Exception:
                pass
            self.api = None
            return

    def _ensure_model(self):
        """Ensure the model file exists locally; download it if missing."""
        import os
        if not os.path.exists("models"):
            os.makedirs("models", exist_ok=True)
        if not os.path.exists(self.MODEL_PATH):
            # Download model
            try:
                from urllib.request import urlopen
                with urlopen(self.MODEL_URL, timeout=30) as r:
                    data = r.read()
                with open(self.MODEL_PATH, "wb") as f:
                    f.write(data)
            except Exception as e:
                raise RuntimeError(f"Could not download pose model from {self.MODEL_URL}: {e}")

    def calculate_angle(self, a, b, c):
        """Calculates the angle between three points."""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)

        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians*180.0/np.pi)

        if angle > 180.0:
            angle = 360-angle
        return angle

    def get_landmarks(self, landmarks):
        """Extracts coordinates for key joints from normalized landmarks list."""
        # Right Side Landmarks (expects normalized landmarks list)
        def _get(idx):
            lm = landmarks[idx]
            return [lm.x, lm.y]

        r_shoulder = _get(self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
        r_elbow = _get(self.mp_pose.PoseLandmark.RIGHT_ELBOW.value)
        r_wrist = _get(self.mp_pose.PoseLandmark.RIGHT_WRIST.value)
        r_hip = _get(self.mp_pose.PoseLandmark.RIGHT_HIP.value)
        r_knee = _get(self.mp_pose.PoseLandmark.RIGHT_KNEE.value)
        r_ankle = _get(self.mp_pose.PoseLandmark.RIGHT_ANKLE.value)

        return r_shoulder, r_elbow, r_wrist, r_hip, r_knee, r_ankle

    def process_frame(self, frame):
        """Process an av.VideoFrame or numpy image and return an annotated frame (BGR numpy array)."""
        # If mediapipe is not available or the engine wasn't initialized, return the raw frame to avoid crashing the app.
        if mp is None or getattr(self, 'api', None) is None:
            try:
                return frame.to_ndarray(format="bgr24")
            except Exception:
                return frame

        try:
            import cv2
        except Exception:
            raise ImportError("opencv-python is required for process_frame. Install with 'pip install opencv-python'")

        # Accept av.VideoFrame or numpy array
        try:
            # av.VideoFrame -> ndarray
            img = frame.to_ndarray(format="bgr24")
        except Exception:
            img = frame

        h, w = img.shape[:2]
        annotated = img.copy()

        if self.api == "solutions":
            # Convert BGR to RGB for solns
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self._pose.process(rgb)
            if results.pose_landmarks:
                for lm in results.pose_landmarks.landmark:
                    x, y = int(lm.x * w), int(lm.y * h)
                    cv2.circle(annotated, (x, y), 3, (0, 255, 0), -1)
        elif self.api == "tasks" and getattr(self, 'pose', None) is not None:
            # Tasks API expects an Image object in RGB order
            rgb = img[:, :, ::-1]
            Image = self._mp_image.Image
            image_obj = Image(self._mp_image.ImageFormat.SRGB, rgb)
            detection = self.pose.detect(image_obj)
            if detection.pose_landmarks:
                # detection.pose_landmarks is list of pose(s)
                for pose in detection.pose_landmarks:
                    for lm in pose:
                        x, y = int(lm.x * w), int(lm.y * h)
                        cv2.circle(annotated, (x, y), 3, (0, 255, 0), -1)

        return annotated

    def close(self):
        """Safely release any mediapipe resources (works for both APIs)."""
        try:
            # Legacy solutions API
            if hasattr(self, '_pose') and self._pose is not None:
                try:
                    self._pose.close()
                except Exception:
                    pass
                self._pose = None

            # Tasks API (PoseLandmarker)
            if hasattr(self, 'pose') and self.pose is not None:
                try:
                    self.pose.close()
                except Exception:
                    pass
                self.pose = None
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Suppress any destructor errors to avoid noisy tracebacks during interpreter shutdown
            pass
        
    def calculate_angle(self, a, b, c):
        """Calculates the angle between three points."""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians*180.0/np.pi)
        
        if angle > 180.0:
            angle = 360-angle
        return angle

    def get_landmarks(self, landmarks):
        """Extracts coordinates for key joints from a list of normalized landmarks.

        This function is robust to missing mediapipe enums and uses standard indices
        of the 33-point pose model (right-side landmarks):
          RIGHT_SHOULDER=12, RIGHT_ELBOW=14, RIGHT_WRIST=16, RIGHT_HIP=24, RIGHT_KNEE=26, RIGHT_ANKLE=28
        """
        if landmarks is None:
            return (None,)*6

        # Standard indices for the right side in MediaPipe's 33-landmark model
        idx = {
            'r_shoulder': 12,
            'r_elbow': 14,
            'r_wrist': 16,
            'r_hip': 24,
            'r_knee': 26,
            'r_ankle': 28,
        }

        def _safe_get(i):
            try:
                lm = landmarks[i]
                return [lm.x, lm.y]
            except Exception:
                return None

        r_shoulder = _safe_get(idx['r_shoulder'])
        r_elbow = _safe_get(idx['r_elbow'])
        r_wrist = _safe_get(idx['r_wrist'])
        r_hip = _safe_get(idx['r_hip'])
        r_knee = _safe_get(idx['r_knee'])
        r_ankle = _safe_get(idx['r_ankle'])

        return r_shoulder, r_elbow, r_wrist, r_hip, r_knee, r_ankle

    def get_coaching_feedback(self, exercise, angle):
        """Returns real-time text feedback based on joint angles."""
        feedback = "Good Form"

        if exercise == "Squat":
            if angle > 100 and angle < 140:
                feedback = "Go Deeper!"
            elif angle <= 90:
                feedback = "Perfect Depth!"

        elif exercise == "Pushup":
            if angle > 110:
                feedback = "Lower your chest!"

        return feedback