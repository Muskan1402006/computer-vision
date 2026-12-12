from ultralytics import YOLO
import cv2

model = YOLO('../yolo-weights/yolov8l.pt')

results = model("running yolo/Images/3.png")

cv2.imshow("YOLO Detection", results[0].plot())
cv2.waitKey(0)
cv2.destroyAllWindows()