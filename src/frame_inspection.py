import cv2

cap=cv2.VideoCapture(1)

if not cap.isOpened():
    print("Camera not accessible")
    exit()


while True:

    success,frame=cap.read()


    if not success:
        break


    height,width,channels=frame.shape

    print("height: ",height)
    print("width: ",width)
    print("channels: ",channels)


    pixel=frame[100,200]

    print("pixel BGR values: ",pixel)

    cv2.imshow("frame inspection",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()