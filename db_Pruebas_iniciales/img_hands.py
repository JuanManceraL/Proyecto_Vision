import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

mp_drawing = mp.tasks.vision.drawing_utils
mp_hands = mp.tasks.vision.HandLandmarker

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
    image = cv2.imread("Elem_Prueba\\prueba_2.jpg")
    height, width, _ = image.shape
    imgage = cv2.flip(image, 1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    results = Hands.detect(mp_image)
    
    print("\n\n")
    #Handedness
    #print('\n\nHandedness:', results.handedness)
    #Hand Landmark
    #print("Hand Landmarks: ", results.hand_landmarks)

    if results.hand_landmarks is not None:
        for hand_landmark in results.hand_landmarks:
            #print(hand_landmark)
            #print("\n\n")
            '''
            mp_drawing.draw_landmarks(image, hand_landmark, mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(200,0,0), thickness=4, circle_radius=5),
            mp_drawing.DrawingSpec(color=(0,255,120), thickness=4))
            '''
            
            x1 = int(hand_landmark[HandLandmark.THUMB_TIP].x * width)
            y1 = int(hand_landmark[HandLandmark.THUMB_TIP].y * height)

            x2 = int(hand_landmark[HandLandmark.INDEX_FINGER_TIP].x * width)
            y2 = int(hand_landmark[HandLandmark.INDEX_FINGER_TIP].y * height)

            x3 = int(hand_landmark[HandLandmark.MIDDLE_FINGER_TIP].x * width)
            y3 = int(hand_landmark[HandLandmark.MIDDLE_FINGER_TIP].y * height)

            x4 = int(hand_landmark[HandLandmark.RING_FINGER_TIP].x * width)
            y4 = int(hand_landmark[HandLandmark.RING_FINGER_TIP].y * height)

            x5 = int(hand_landmark[HandLandmark.PINKY_TIP].x * width)
            y5 = int(hand_landmark[HandLandmark.PINKY_TIP].y * height)

            print(x1, y1)

            cv2.circle(image, (x1,y1), 3, (255,0,0), 3)
            cv2.circle(image, (x2,y2), 3, (255,0,0), 3)
            cv2.circle(image, (x3,y3), 3, (255,0,0), 3)
            cv2.circle(image, (x4,y4), 3, (255,0,0), 3)
            cv2.circle(image, (x5,y5), 3, (255,0,0), 3)


    imgage = cv2.flip(image, 1)
cv2.imshow("Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()