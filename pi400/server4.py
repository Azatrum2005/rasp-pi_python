import socket
import pickle
import time
import csv
import os
import cv2
import numpy as np
import threading
import queue

# Configuration
HOST = '0.0.0.0'  # Listen on all interfaces
PORT = 5555
QUEUE_SIZE=10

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

def display_video(stop_event,frame_queue,trained_face_data):
    """Display received video frames"""
    # cv2.namedWindow("Vehicle Live Stream", cv2.WINDOW_NORMAL)
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=1)
            if frame is not None:
                grayscaleimg=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                facecord=trained_face_data.detectMultiScale(grayscaleimg)
                x,y,w,h,c=0,0,0,0,0
                for [x,y,w,h] in facecord:
                    cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),3)
                cv2.imshow("Vehicle Live Stream", frame)
            
            # Break loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
            
            # Ensure queue is not growing too large
            clear_queue(frame_queue)
            
        except queue.Empty:
            # No frames in queue, just continue
            continue
    
    cv2.destroyAllWindows()

def add_frame(frame,frame_queue):
        """Add frame to queue, removing oldest if full"""
        try:
            # If queue is full, remove the oldest frame
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    pass
            
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass

def clear_queue(frame_queue):
        """Clear excess frames from queue"""
        while frame_queue.qsize() > QUEUE_SIZE:
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                break

def start_server():
    """Start the server"""
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 922840)
    
    # Ensure data directory exists
    os.makedirs('vehicle_data', exist_ok=True)
    # os.makedirs(os.path.join('vehicle_data','image_data'), exist_ok=True)
    
    # Create or open CSV file for data logging
    csv_file = os.path.join('vehicle_data', f'sensor_data_{int(time.time())}.csv')
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "acceleration_x", "acceleration_y", "acceleration_z", "gyro_x", "gyro_y", "gyro_z","distance", "temp", "humidity"])
    
    frame_queue = queue.Queue(maxsize=QUEUE_SIZE)
    trained_face_data=cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    # Event to control video display thread
    stop_display_event = threading.Event()
    # Start video display thread
    display_thread = threading.Thread(target=display_video, args=(stop_display_event,frame_queue,trained_face_data))
    display_thread.start()
    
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
                    # Get size header first
                    size_header = client.recv(4)
                    if not size_header:
                        break
                        
                    total_size = int.from_bytes(size_header, 'big')
                    data = b''
                    
                    # Receive in chunks until we get everything
                    while len(data) < total_size:
                        chunk = client.recv(min(4096, total_size - len(data)))
                        if not chunk:
                            raise ConnectionError("Connection lost during transfer")
                        data += chunk
                    
                    # Send acknowledgement
                    client.sendall(b'ACK')  
                    
                    # Deserialize received data
                    received_data = pickle.loads(data)
                    
                    # Convert image bytes back to numpy array
                    if 'image' in  received_data:
                        img_array = np.frombuffer(
                            received_data['image'], 
                            dtype=np.uint8
                        )#.reshape(received_data['imgshape'])
                        # jpg_data = np.frombuffer(data["image_data"], dtype=np.uint8)
                        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        add_frame(frame,frame_queue)

                    # Save latest frame for display
                    # latest_frame_path = os.path.join('vehicle_data', 'image_data', 'latest_frame.jpg')
                    # cv2.imwrite(latest_frame_path, img_array)
                    
                    # Save to CSV
                    if 'timestamp' in received_data:
                        print(f"Received: {received_data['timestamp']}")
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
                    
                    # Send response
                    # response = "Data received successfully"
                    # client.send(pickle.dumps(response))
            
            except Exception as e:
                print(f"Error handling client: {e}")
            finally:
                client.close()
                print(f"Connection with {address} closed")
                
    except KeyboardInterrupt:
        print("\nShutting down server...")
        stop_display_event.set()
    except Exception as e:
        print(f"Server error: {e}")
        stop_display_event.set()
    finally:
        server_socket.close()
        display_thread.join()
        print("Server stopped")

if __name__ == "__main__":
    start_server()