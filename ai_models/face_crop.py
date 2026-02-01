from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4)

    for box in results[0].boxes:
        cls = int(box.cls[0])

        if cls == 0:  # person
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Crop upper body (approx face region)
            face_crop = frame[y1:y1 + (y2 - y1)//3, x1:x2]

            if face_crop.size != 0:
                cv2.imshow("Face Crop", face_crop)

            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (255, 0, 0), 2)

    cv2.imshow("People Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
