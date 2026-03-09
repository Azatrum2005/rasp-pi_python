import socket
import pickle
import time
import csv
import os
import cv2
import numpy as np
import threading
import queue
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
# from turbojpeg import TurboJPEG
# jpeg = TurboJPEG()

# Configuration
HOST = '0.0.0.0'  # Listen on all interfaces
PORT = 5555
QUEUE_SIZE = 10
MAX_POINTS = 100  # For plotting last 100 distance readings

def get_local_ip():
    """Get the server's IP address"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 1))  # Google's DNS server
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip

def display_video(stop_event, frame_queue, trained_face_data):
    """Display received video frames"""
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=1)
            if frame is not None:
                grayscaleimg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                facecord = trained_face_data.detectMultiScale(grayscaleimg)
                for (x, y, w, h) in facecord:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                cv2.imshow("Vehicle Live Stream", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()

            clear_queue(frame_queue)

        except queue.Empty:
            continue

    cv2.destroyAllWindows()

def display_distance_graph(stop_event, distance_times, distance_values):
    """Live plot for streaming distance data"""
    fig, ax = plt.subplots()
    line, = ax.plot([], [], 'b-', lw=2)
    ax.set_title("Live Distance Data")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance (cm)")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 500)
    ax.grid(True)

    def init():
        line.set_data([], [])
        return line,

    def update(frame):
        if distance_times:
            t0 = distance_times[0]
            times = [t - t0 for t in distance_times]
            line.set_data(times, list(distance_values))
            ax.set_xlim(max(0, times[-1] - 10), times[-1] + 1)
        return line,

    ani = animation.FuncAnimation(fig, update, init_func=init, interval=20, blit=True)
    plt.tight_layout()
    plt.show()

    stop_event.set()

def add_frame(frame, frame_queue):
    try:
        if frame_queue.full():
            frame_queue.get_nowait()
        frame_queue.put_nowait(frame)
    except queue.Full:
        pass

def clear_queue(frame_queue):
    while frame_queue.qsize() > QUEUE_SIZE:
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            break

def start_server():
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 922840)

    os.makedirs('vehicle_data', exist_ok=True)
    csv_file = os.path.join('vehicle_data', f'sensor_data_{int(time.time())}.csv')
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "acceleration_x", "acceleration_y", "acceleration_z", "gyro_x", "gyro_y", "gyro_z", "distance", "temp", "humidity"])

    frame_queue = queue.Queue(maxsize=QUEUE_SIZE)
    distance_values = deque(maxlen=MAX_POINTS)
    distance_times = deque(maxlen=MAX_POINTS)
    trained_face_data = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

    stop_display_event = threading.Event()
    graph_stop_event = threading.Event()

    display_thread = threading.Thread(target=display_video, args=(stop_display_event, frame_queue, trained_face_data))
    display_thread.start()

    graph_thread = threading.Thread(target=display_distance_graph, args=(graph_stop_event, distance_times, distance_values))
    graph_thread.start()

    try:
        server_socket.bind((HOST, PORT))
        server_socket.listen(5)

        local_ip = get_local_ip()
        print(f"Server started on {local_ip}:{PORT}")
        print(f"Saving data to {os.path.abspath(csv_file)}")
        print("Waiting for connections...")

        while True:
            client, address = server_socket.accept()
            print(f"Connection from {address}")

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

                    received_data = pickle.loads(data)

                    if 'image' in received_data:
                        img_array = np.frombuffer(received_data['image'], dtype=np.uint8)
                        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        # frame = jpeg.decode(img_array)
                        add_frame(frame, frame_queue)

                    if 'timestamp' in received_data:
                        # print(f"Received: {received_data['timestamp']}")
                        with open(csv_file, 'a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                received_data['timestamp'],
                                received_data['acceleration_x'],
                                received_data['acceleration_y'],
                                received_data['acceleration_z'],
                                received_data['gyro_x'],
                                received_data['gyro_y'],
                                received_data['gyro_z'],
                                received_data['distance'],
                                received_data['temp'],
                                received_data['humidity'],
                            ])

                        # Add to live distance graph
                        distance_times.append(time.time())
                        distance_values.append(received_data['distance'])

            except Exception as e:
                print(f"Error handling client: {e}")
            finally:
                client.close()
                print(f"Connection with {address} closed")

    except KeyboardInterrupt:
        print("\nShutting down server...")
    except Exception as e:
        print(f"Server error: {e}")
    finally:
        stop_display_event.set()
        graph_stop_event.set()
        server_socket.close()
        display_thread.join()
        graph_thread.join()
        print("Server stopped")

if __name__ == "__main__":
    start_server()
