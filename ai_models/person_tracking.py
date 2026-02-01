import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO with tracking
    results = model.track(
        frame,
        conf=0.4,
        persist=True,
        verbose=False
    )

    # Check if tracking IDs exist
    if results[0].boxes.id is not None:

        for box, track_id in zip(results[0].boxes, results[0].boxes.id):

            # Only person class
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                person_id = int(track_id)

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

                # Draw ID
                cv2.putText(
                    frame,
                    f"ID {person_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    cv2.imshow("CCTV - Tracking", frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
