import time
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# 1. Callback obligatorio para el modo LIVE_STREAM (detect_async)
def print_result(result, output_image, timestamp_ms):
    if result.hand_landmarks:
        print(f"Manos detectadas: {len(result.hand_landmarks)}")

# 2. Configuración en modo LIVE_STREAM
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=print_result,
)

def stream_webcam(hand_landmarker: HandLandmarker, camera_index: int = 1):
    cap = cv2.VideoCapture(camera_index)
    last_timestamp_ms = -1  # Guardar el último timestamp
    try:
        while cap.isOpened():
            ok, bgr_frame = cap.read()
            if not ok:
                break

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            timestamp_ms = time.perf_counter_ns() // 1_000_000
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            hand_landmarker.detect_async(mp_image, timestamp_ms)

            cv2.imshow("Webcam", bgr_frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

# 4. Crear el detector y pasarlo como argumento a la función
with HandLandmarker.create_from_options(options) as landmarker:
    stream_webcam(landmarker)