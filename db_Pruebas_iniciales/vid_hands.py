import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

mp_drawing = mp.tasks.vision.drawing_utils
mp_hands = mp.tasks.vision.HandLandmarker

cap = cv2.VideoCapture(1)

# 1 Static si mantenerlo activo o cambiar por optimo
# 2 max num hands
# 3 val min confianza
# 4 min track confidence
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5
)

with mp_hands.create_from_options(options) as Hands:

    while True:
        ret, frame = cap.read()
        if  ret == False:
            break
        height, width, _ = frame.shape

        frame = cv2.flip(frame, 1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = Hands.detect(mp_image)
        
        if results.hand_landmarks is not None:
            for hand_landmark in results.hand_landmarks:
                
                mp_drawing.draw_landmarks(frame, hand_landmark, mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(200,0,0), thickness=4, circle_radius=5),
                mp_drawing.DrawingSpec(color=(0,255,120), thickness=4))
        


        #frame = cv2.flip(frame, 1)
        cv2.imshow("Frame", frame)
        if cv2.waitKey(1) & 0XFF ==27:
            break

cap.release()
cv2.destroyAllWindows()