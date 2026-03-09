import socket
import pickle
import os
import time
import threading
import queue
import csv
import cv2
import numpy as np
from ultralytics import YOLO

# Configuration
HOST = '0.0.0.0'
PORT = 5555
QUEUE_SIZE = 10

model = YOLO("yolov8s-face-lindevs.pt")
sensor_log_path = None

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 1))
        ip = s.getsockname()[0]
    except:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip

def draw_detections(frame, detections):
    for obj in detections:
        x1, y1, x2, y2 = obj['bbox']
        label = obj['label']
        depth = obj['depth']

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label} | {depth if depth != -1 else 'N/A'}"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 2)
    return frame

def display_video(stop_event, frame_queue, detection_queue):
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=1)
            detections = detection_queue.get(timeout=1)
            frame = draw_detections(frame, detections)

            cv2.imshow("Live Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
        except queue.Empty:
            continue
    cv2.destroyAllWindows()

def process_frame(frame):
    h, w = frame.shape[:2]
    if w < 2:
        print("[Error] Frame too narrow to split")
        return frame, []

    left = frame[:, :w // 2]
    right = frame[:, w // 2:]

    # Upscale left image for better YOLO detection
    resized = cv2.resize(left, (640, 480))
    results = model(resized)[0]

    scale_x = left.shape[1] / 640
    scale_y = left.shape[0] / 480

    # Depth map using StereoSGBM
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    stereo = cv2.StereoSGBM_create(numDisparities=64, blockSize=20)
    disparity = stereo.compute(gray_left, gray_right)

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1 = int(x1 * scale_x)
        x2 = int(x2 * scale_x)
        y1 = int(y1 * scale_y)
        y2 = int(y2 * scale_y)
        label = model.names[int(box.cls[0])]

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        focal_length_px = 226  # in pixels
        baseline_cm = 5.9      # between left/right camera

        disparity_val = disparity[cy, cx]
        if disparity_val > 0:
            depth_cm = (focal_length_px * baseline_cm) / disparity_val
        else:
            depth_cm = -1  # invalid


        detections.append({
            "label": label,
            "bbox": [x1, y1, x2, y2],
            "depth": depth_cm
        })

    return left, detections

def start_socket_server():
    global sensor_log_path

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 922840)

    os.makedirs('vehicle_data', exist_ok=True)
    sensor_log_path = os.path.join('vehicle_data', f'sensor_data_{int(time.time())}.csv')
    with open(sensor_log_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "acceleration_x", "acceleration_y", "acceleration_z",
                         "gyro_x", "gyro_y", "gyro_z", "temp", "humidity"])

    frame_queue = queue.Queue(maxsize=QUEUE_SIZE)
    detection_queue = queue.Queue(maxsize=QUEUE_SIZE)
    stop_display_event = threading.Event()
    threading.Thread(target=display_video, args=(stop_display_event, frame_queue, detection_queue), daemon=True).start()

    try:
        server_socket.bind((HOST, PORT))
        server_socket.listen(1)
        print(f"[Socket] Listening on {get_local_ip()}:{PORT}")

        while True:
            client, address = server_socket.accept()
            print(f"[Socket] Connection from {address}")
            try:
                while True:
                    size_header = client.recv(4)
                    if not size_header:
                        break
                    total_size = int.from_bytes(size_header, 'big')
                    data = b''
                    while len(data) < total_size:
                        chunk = client.recv(min(4096, total_size - len(data)))
                        if not chunk:
                            raise ConnectionError("Connection lost during transfer")
                        data += chunk
                    client.sendall(b'ACK')

                    received = pickle.loads(data)
                    if 'image' in received:
                        img_array = np.frombuffer(received['image'], dtype=np.uint8)
                        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        if frame is None:
                            print("[Warning] Invalid image frame.")
                            continue

                        left_img, detections = process_frame(frame)
                        frame_queue.put_nowait(left_img)
                        detection_queue.put_nowait(detections)

                    if 'timestamp' in received:
                        with open(sensor_log_path, 'a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                received['timestamp'],
                                received.get('acceleration_x', 0.0),
                                received.get('acceleration_y', 0.0),
                                received.get('acceleration_z', 0.0),
                                received.get('gyro_x', 0.0),
                                received.get('gyro_y', 0.0),
                                received.get('gyro_z', 0.0),
                                received.get('temp', 0.0),
                                received.get('humidity', 0.0)
                            ])
            except Exception as e:
                print(f"[Socket] Client error: {e}")
            finally:
                client.close()
                print(f"[Socket] Disconnected from {address}")
    finally:
        server_socket.close()

if __name__ == "__main__":
    start_socket_server()

