import socket
import pickle
import time
import os
import random
import json
import cv2 
import numpy as np
import threading
import csv
# from turbojpeg import TurboJPEG
# jpeg = TurboJPEG()

# Configuration
SERVER_IP = "10.30.78.135"  # Replace with your laptop's IP address
SERVER_PORT = 5555
SEND_SENSOR_INTERVAL = 0.5
SEND_STREAM_INTERVAL = 0.05
CONFIG_FILE = "vehicle_config.json"
SENSOR_DATA = "sensor_data.csv"
JPEG_QUALITY = 90

class VehicleClient:
    def __init__(self, server_ip=None, server_port=SERVER_PORT):
        self.server_ip = server_ip
        self.server_port = server_port
        self.running = False
        self.connected = False
        self.socket = None
        self.camera = None
        
        # Load configuration if exists
        self.load_config()
    
    def load_config(self):
        """Load configuration from file"""
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f:
                    config = json.load(f)
                    self.server_ip = config.get('server_ip', self.server_ip)
                    print(f"Loaded server IP: {self.server_ip}")
            except Exception as e:
                print(f"Error loading config: {e}")
    
    def save_config(self):
        """Save configuration to file"""
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump({'server_ip': self.server_ip}, f)
            print("Saved server IP to config file")
        except Exception as e:
            print(f"Error saving config: {e}")
    
    def capture_sensor_data(self):
        """Read or simulate sensor data"""
        with open(SENSOR_DATA, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row)==10:
                    data = {
                        "timestamp":row[0],
                        "acceleration_x":float(row[1]),
                        "acceleration_y":float(row[2]),
                        "acceleration_z":float(row[3]),
                        "gyro_x":float(row[4]),
                        "gyro_y":float(row[5]),
                        "gyro_z":float(row[6]),
                        "distance":float(row[7]),
                        "temp":float(row[8]),
                        "humidity":float(row[9])
                    }
                    self.lastdata = data
        # temp = round(20 + random.uniform(-5, 5), 2)
        # pressure = round(101.3 + random.uniform(-1, 1), 2)
        
        # data = {
        #     "temp": temp,
        #     "pressure": pressure,
        #     "timestamp": timestamp
        # }
        return self.lastdata
    
    def capture_stream(self, stop_stream_event):
        self.camera = cv2.VideoCapture(0)
        try:
            while not stop_stream_event.is_set():
                ret, frame = self.camera.read()
                if not ret:
                    print("Failed to capture frame")
                    self.connect()
                    time.sleep(2)
                    continue
                
                # enframe = jpeg.encode(frame, quality=90)
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
                success, enframe = cv2.imencode('.jpg', frame, encode_param)
                if not success:
                    print("JPEG encoding failed")
                    continue

                stream = {
                    "image": enframe.tobytes()
                }
                try:
                    serialized_data = pickle.dumps(stream)
                    total_size = len(serialized_data)
                    with threading.Lock():  # Only if using socket in parallel threads
                        self.socket.sendall(total_size.to_bytes(4, 'big'))
                        self.socket.sendall(serialized_data)
                        ack = self.socket.recv(3)
                        if ack != b'ACK':
                            raise ConnectionError("No acknowledgement from server")
                except Exception as e:
                    print(f"Error sending data: {e}")
                    self.connected = False
                    break   

                time.sleep(SEND_STREAM_INTERVAL)
        finally:
            self.camera.release()
            cv2.destroyAllWindows()
   
    def connect(self):
        """Connect to the server"""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.pt = 0
        self.lastdata = {}

        try:
            print(f"Connecting to {self.server_ip}:{self.server_port}...")
            self.socket.connect((self.server_ip, self.server_port))
            self.connected = True
            print("Connected successfully!")
            return True
        except Exception as e:
            self.connected = False
            print(f"Connection failed: {e}")
            return False
    
    def send_data(self, data):
        """Send data to the server"""
        if not self.connected:
            print("Not connected to server")
            return False
        
        try:
            serialized_data = pickle.dumps(data)
            total_size = len(serialized_data)
            # Send size header first (4 bytes)
            self.socket.sendall(total_size.to_bytes(4, 'big'))
            # Then send actual data
            self.socket.sendall(serialized_data)
            
            # Wait for acknowledgement
            ack = self.socket.recv(3)
            if ack != b'ACK':
                raise ConnectionError("No acknowledgement from server")
            
            # Get response
            # response = self.socket.recv(4096)
            # if response:
            #     received_data = pickle.loads(response)
                # print(f"Response: {received_data}")
            
            return True
        except Exception as e:
            print(f"Error sending data: {e}")
            self.connected = False
            return False
    
    def start_streaming(self):
        """Start the video streaming"""
        # Get server IP if not already set
        if not self.server_ip:
            self.server_ip = input("Enter server IP address: ")
            self.save_config()
        
        self.running = True

        self.stop_stream_event = threading.Event()
        # Start video display thread
        self.stream_thread = threading.Thread(target=self.capture_stream, args=(self.stop_stream_event,))
        self.stream_thread.start()
        
        while self.running:
            if not self.connected:
                if not self.connect():
                    print("Connection failed. Retrying in 5 seconds...")
                    time.sleep(5)
                    continue
            
            time_int = 2
            if time.time()-self.pt > time_int:
                data = self.capture_sensor_data()
                self.pt= time.time()
                # Send data to server
                if not self.send_data(data):
                    print("Failed to send data. Reconnecting...")
                    self.connected = False
                    continue
                time.sleep(0.01)
            
            # Wait for next interval
            time.sleep(SEND_SENSOR_INTERVAL)
    
    def stop(self):
        """Stop the client"""
        self.running = False
        if self.socket:
            self.socket.close()
        if self.camera:
            self.stop_stream_event.set()
            self.stream_thread.join()
            self.camera.release()
        print("Client stopped")

def main():
    try:
        client = VehicleClient()
        client.start_streaming()
    except KeyboardInterrupt:
        print("\nStopping client...")
        if 'client' in locals():
            client.stop()

if __name__ == "__main__":
    main()