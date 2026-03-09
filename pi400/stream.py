import cv2

# Open the UDP stream
cap = cv2.VideoCapture("udp://0.0.0.0:5000", cv2.CAP_FFMPEG)
# cap = cv2.VideoCapture("tcp://0.0.0.0:12345", cv2.CAP_FFMPEG)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to receive frame.")
        continue
    cv2.imshow("RealSense Stream from Pi", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
