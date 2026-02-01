import cv2
import mediapipe as mp
from ultralytics import YOLO

# -----------------------------
# Load YOLO model (Person detection)
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# MediaPipe Face Detection (NOT Face Mesh)
# -----------------------------
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(
    min_detection_confidence=0.5
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -----------------------------
    # Detect persons using YOLO
    # -----------------------------
    results = model(frame, conf=0.4, verbose=False)

    for box in results[0].boxes:
        if int(box.cls[0]) == 0:  # class 0 = person

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw person bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (255, 0, 0), 2)

            # Crop person region
            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size == 0:
                continue

            # Convert to RGB for MediaPipe
            rgb_person = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)

            # Detect faces inside person

            face_results = face_detector.process(rgb_person)

            if face_results.detections:
                for detection in face_results.detections:

                    bbox = detection.location_data.relative_bounding_box
                    h, w, _ = person_crop.shape

                    fx1 = int(bbox.xmin * w)
                    fy1 = int(bbox.ymin * h)
                    fx2 = int((bbox.xmin + bbox.width) * w)
                    fy2 = int((bbox.ymin + bbox.height) * h)

                    # Convert face coords to main frame
                    face_x1 = x1 + fx1
                    face_y1 = y1 + fy1
                    face_x2 = x1 + fx2
                    face_y2 = y1 + fy2

                    # Draw face bounding box on main frame
                    cv2.rectangle(frame,
                                  (face_x1, face_y1),
                                  (face_x2, face_y2),
                                  (0, 255, 0), 2)

    
    # Show single CCTV window
    cv2.imshow("Women Safety Analytics - CCTV View", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
