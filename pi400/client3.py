import socket
import pickle
import time
import os
import random
import json
import cv2 
import numpy as np
# Configuration
SERVER_IP = "10.30.78.135"  # Will be set by user input
SERVER_PORT = 5555
SEND_INTERVAL = 0.01  # Seconds between data transmissions
CONFIG_FILE = "vehicle_config.json"

class SimpleVehicleClient:
    def __init__(self, server_ip=None, server_port=SERVER_PORT):
        self.server_ip = server_ip
        self.server_port = server_port
        self.running = False
        self.connected = False
        self.socket = None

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
    
    def capture_image(self):
        # Fallback to webcam
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        return frame if ret else np.zeros((480, 640, 3), dtype=np.uint8)
        
    def read_sensors(self):
        """Read or simulate sensor data"""
        # Simple simulated sensor data
        # cap = cv2.VideoCapture(0)
        temp = round(20 + random.uniform(-5, 5), 2)
        pressure = round(101.3 + random.uniform(-1, 1), 2)
        
        data = {
            "temp": temp,
            "pressure": pressure,
            "image":self.capture_image().tobytes(),
            "imgshape":self.capture_image().shape,
            "timestamp": time.time()
        }
        return data
    
    def connect(self):
        """Connect to the server"""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        h,w,c=self.capture_image().shape
        img_size = h*w*c  # Width x Height x Channels
        buffer_size = max(8192, img_size + 2048)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buffer_size)  # 8KB send buffer
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_size)
        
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
            print(f"Sent {total_size} bytes")
            self.socket.sendall(serialized_data)
            print(f"Sent: {data["timestamp"],data["imgshape"]}")

            ack = self.socket.recv(3)
            if ack != b'ACK':
                raise ConnectionError("No acknowledgement from server")
            
            # Get response
            response = self.socket.recv(4096)
            if response:
                received_data = pickle.loads(response)
                print(f"Response: {received_data}")
            
            return True
        except Exception as e:
            print(f"Error sending data: {e}")
            self.connected = False
            return False
    
    def start(self):
        """Start the client operation"""
        
        # Get server IP if not already set
        if not self.server_ip:
            self.server_ip = SERVER_IP#input("Enter server IP address: ")
            self.save_config()
        
        self.running = True
        
        while self.running:
            if not self.connected:
                if not self.connect():
                    print("Connection failed. Retrying in 5 seconds...")
                    time.sleep(5)
                    continue
            
            # Read sensor data
            data = self.read_sensors()
            # print(f"Sensor data: Temp={data['temp']}C, Pressure={data['pressure']}kPa")
            
            # Send data to server
            if not self.send_data(data):
                print("Failed to send data. Reconnecting...")
                self.connected = False
                continue
            
            # Wait for next interval
            time.sleep(SEND_INTERVAL)
    
    def stop(self):
        """Stop the client"""
        self.running = False
        if self.socket:
            self.socket.close()
        print("Client stopped")

if __name__ == "__main__":
    try:
        client = SimpleVehicleClient()
        client.start()
    except KeyboardInterrupt:
        print("\nStopping client...")
        if 'client' in locals():
            client.stop()