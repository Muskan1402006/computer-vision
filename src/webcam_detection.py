
import cv2
import time
from pathlib import Path
from ultralytics import YOLO

# 1. Load YOLO model
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "yolo weights" / "yolov8n.pt"

model = YOLO(str(MODEL_PATH))

# 2. Initialize webcam
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Could not access webcam.")
    exit()

# 3. Set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("YOLO Webcam Detection Started")
print("Press Q to quit")

# 4. Main detection loop
while True:

    # Capture frame
    success, frame = cap.read()

    if not success:
        print("Error: Could not read frame")
        break

    # Start timer
    start_time = time.perf_counter()

    # 5. Perform object detection
    results = model.predict(
        source=frame,
        conf=0.25,
        verbose=False
    )

    # 6. Draw bounding boxes
    annotated_frame = results[0].plot()

    # 7. Calculate FPS
    elapsed_time = time.perf_counter() - start_time
    fps = 1 / elapsed_time if elapsed_time > 0 else 0

    # Display FPS
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # 8. Display output
    cv2.imshow("Vision - YOLO Detection", annotated_frame)

    # 9. Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 10. Release resources
cap.release()
cv2.destroyAllWindows()

print("Detection stopped.")
