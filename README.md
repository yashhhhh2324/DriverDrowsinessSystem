# Driver Drowsiness Detection System

A real-time computer vision system designed to enhance road safety by monitoring a driver's facial features and alerting them when signs of fatigue, drowsiness, or distraction are detected.

## 📌 Project Overview
Driver fatigue is one of the leading causes of road accidents globally. This project leverages computer vision and deep learning to monitor a driver’s state through a standard webcam feed. By tracking specific facial landmarks, the system calculates fatigue metrics in real-time and triggers an audible alarm if the driver closes their eyes for an extended period or exhibits excessive yawning.

## ⚙️ How It Works
The system follows a structured pipeline to process video frames and assess driver alertness:

1. **Camera Feed:** Captures live video stream from the vehicle's webcam or dashboard camera.
2. **Image Pre-Processing & Face Detection:** Detects the driver's face within the frame using computer vision models.
3. **Facial Landmark Tracking:** pinpoints specific coordinates around critical facial regions, focusing primarily on the **Eyes** and the **Mouth**.
4. **Drowsiness Detection Logic:** 
   * Tracks the **Eye Aspect Ratio (EAR)** to detect prolonged eye closure (blinking vs. sleeping).
   * Tracks the **Mouth Aspect Ratio (MAR)** to identify excessive yawning.
5. **Alarm Generation:** If the EAR drops below a specific threshold for a set number of consecutive frames, the system flags the driver as "Drowsy" and plays an audio warning to alert them.

## 🚀 Key Features
* **Real-Time Processing:** Low-latency video analysis suitable for live, in-vehicle deployment.
* **Audio Alerts:** Instant buzzer/alarm playback to wake up or alert a drifting driver.
* **Dual-Metric Tracking:** Monitors both eye closure rates and yawning patterns for higher detection accuracy.
* **Adaptive Thresholds:** Can be tuned to accommodate different lighting conditions or individual driver baselines.

## 🛠️ Tech Stack & Libraries
* **Language:** Python
* **Computer Vision:** OpenCV (for image processing and video feed handling)
* **Facial Landmarks:** Dlib / MediaPipe (for high-accuracy face mesh and coordinate mapping)
* **Audio Management:** Pygame / Playsound (for triggering the alert system)
* **Data Manipulation:** NumPy
