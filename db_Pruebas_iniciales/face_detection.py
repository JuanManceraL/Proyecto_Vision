import cv2
import mediapipe as mp

mp_face_detection = mp.tasks.vision.FaceDetector

options = mp.tasks.vision.FaceDetectorOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="blaze_face_short_range.tflite"),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    min_detection_confidence=0.5
)

with mp_face_detection.create_from_options(options) as face_detection:
    image = cv2.imread("Elem_Prueba\\prueba_2.jpg")
    height, width, _ = image.shape
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    results = face_detection.detect(mp_image)

    print("Detections:", results.detections)
    
    if results.detections:
        for detection in results.detections:
            # Bounding Box (ya viene en píxeles)
            bbox = detection.bounding_box
            print(bbox.origin_x)
            xmin = bbox.origin_x
            ymin = bbox.origin_y
            w = bbox.width
            h = bbox.height
            cv2.rectangle(image, (xmin, ymin), (xmin + w, ymin + h), (0, 255, 0), 7)

            # Ojo derecho
            x_RE = int(detection.keypoints[0].x * width)
            y_RE = int(detection.keypoints[0].y * height)
            cv2.circle(image, (x_RE, y_RE), 3, (0, 0, 255), 7)

            # Ojo izquierdo
            x_LE = int(detection.keypoints[1].x * width)
            y_LE = int(detection.keypoints[1].y * height)
            cv2.circle(image, (x_LE, y_LE), 3, (255, 0, 255), 7)

            # Punta de la nariz
            x_NT = int(detection.keypoints[2].x * width)
            y_NT = int(detection.keypoints[2].y * height)
            cv2.circle(image, (x_NT, y_NT), 3, (255, 0, 0), 7)

            # Centro de la boca
            x_MC = int(detection.keypoints[3].x * width)
            y_MC = int(detection.keypoints[3].y * height)
            cv2.circle(image, (x_MC, y_MC), 3, (0, 255, 0), 7)

            # Trago de la oreja derecha
            x_RET = int(detection.keypoints[4].x * width)
            y_RET = int(detection.keypoints[4].y * height)
            cv2.circle(image, (x_RET, y_RET), 3, (0, 255, 255), 7)

            # Trago de la oreja izquierda
            x_LET = int(detection.keypoints[5].x * width)
            y_LET = int(detection.keypoints[5].y * height)
            cv2.circle(image, (x_LET, y_LET), 3, (255, 255, 0), 7)

    cv2.imshow("Image", image)
    cv2.waitKey(0)
cv2.destroyAllWindows()