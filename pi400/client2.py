import socket
import pickle
import time
import os
import json
import threading
import random
from datetime import datetime
import signal
import sys

# Import sensor modules if available
try:
    import Adafruit_DHT  # DHT11/DHT22/AM2302 temperature and humidity sensor
    has_dht = True
except ImportError:
    has_dht = False

try:
    import board
    import busio
    import adafruit_bmp280  # BMP280 temperature and pressure sensor
    has_bmp280 = True
except ImportError:
    has_bmp280 = False

try:
    import picamera
    has_camera = True
except ImportError:
    has_camera = False

# Configuration
SERVER_IP = ""  # Set by user input or from config file
SERVER_PORT = 5555
SEND_INTERVAL = 2  # Seconds between data transmissions
RECONNECT_INTERVAL = 5  # Seconds between reconnection attempts
BUFFER_SIZE = 65536  # Increased for image data
VEHICLE_ID = f"pi-{socket.gethostname()}"
CONFIG_FILE = "vehicle_config.json"
IMAGE_CAPTURE_INTERVAL = 10  # Capture image every X transmissions
DATA_DIR = "vehicle_data_local"  # Local storage when offline

class AutonomousVehicleClient:
    def __init__(self, server_ip=None, server_port=SERVER_PORT):
        self.server_ip = server_ip
        self.server_port = server_port
        self.running = False
        self.connected = False
        self.socket = None
        self.image_counter = 0
        self.offline_data = []
        
        # Ensure local data directory exists
        os.makedirs(DATA_DIR, exist_ok=True)
        
        # Initialize sensors
        self.init_sensors()
        
        # Load or create config
        self.load_config()
    
    def load_config(self):
        """Load configuration from file or create default"""
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f:
                    config = json.load(f)
                    self.server_ip = config.get('server_ip', self.server_ip)
                    self.server_port = config.get('server_port', self.server_port)
                    print(f"Loaded configuration from {CONFIG_FILE}")
            except Exception as e:
                print(f"Error loading config: {e}")
        
    def save_config(self):
        """Save current configuration to file"""
        config = {
            'server_ip': self.server_ip,
            'server_port': self.server_port
        }
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump(config, f, indent=2)
            print(f"Saved configuration to {CONFIG_FILE}")
        except Exception as e:
            print(f"Error saving config: {e}")
    
    def init_sensors(self):
        """Initialize available sensors"""
        self.sensors = {}
        
        # Set up BMP280 for temperature and pressure readings
        if has_bmp280:
            try:
                i2c = busio.I2C(board.SCL, board.SDA)
                self.sensors['bmp280'] = adafruit_bmp280.Adafruit_BMP280_I2C(i2c)
                print("BMP280 temperature and pressure sensor initialized")
            except Exception as e:
                print(f"Failed to initialize BMP280 sensor: {e}")
        
        # Set up DHT sensor for humidity and temperature
        if has_dht:
            self.sensors['dht'] = {
                'type': Adafruit_DHT.DHT22,  # or DHT11
                'pin': 4  # GPIO pin number
            }
            print("DHT temperature and humidity sensor initialized")
        
        # Set up camera
        if has_camera:
            try:
                self.camera = picamera.PiCamera()
                self.camera.resolution = (640, 480)
                print("Pi Camera initialized")
            except Exception as e:
                print(f"Failed to initialize camera: {e}")
                has_camera = False
    
    def read_sensors(self):
        """Read data from all available sensors"""
        data = {
            'timestamp': time.time(),
            'vehicle_id': VEHICLE_ID
        }
        
        # Read from BMP280 sensor
        if has_bmp280 and 'bmp280' in self.sensors:
            try:
                data['temp'] = round(self.sensors['bmp280'].temperature, 2)
                data['pressure'] = round(self.sensors['bmp280'].pressure, 2)
            except Exception as e:
                print(f"Error reading BMP280: {e}")
                # Use fallback/simulated values
                data['temp'] = round(20 + random.uniform(-2, 2), 2)
                data['pressure'] = round(1013 + random.uniform(-5, 5), 2)
        else:
            # Simulated temperature and pressure data
            data['temp'] = round(20 + random.uniform(-2, 2), 2)
            data['pressure'] = round(1013 + random.uniform(-5, 5), 2)
        
        # Read from DHT sensor
        if has_dht and 'dht' in self.sensors:
            try:
                humidity, temperature = Adafruit_DHT.read_retry(
                    self.sensors['dht']['type'], 
                    self.sensors['dht']['pin']
                )
                if humidity is not None:
                    data['humidity'] = round(humidity, 2)
                if temperature is not None and 'temp' not in data:
                    data['temp'] = round(temperature, 2)
            except Exception as e:
                print(f"Error reading DHT sensor: {e}")
        
        # Add simulated GPS data
        data['gps'] = {
            'latitude': 37.7749 + random.uniform(-0.001, 0.001),
            'longitude': -122.4194 + random.uniform(-0.001, 0.001),
            'altitude': 10 + random.uniform(-1, 1)
        }
        
        # Add simulated speed
        data['speed'] = round(random.uniform(0, 30), 2)  # km/h
        
        return data
    
    def capture_image(self):
        """Capture an image from the Pi camera"""
        if not has_camera:
            return None
        
        try:
            # Capture to in-memory stream
            import io
            stream = io.BytesIO()
            self.camera.capture(stream, format='jpeg', quality=70)
            stream.seek(0)
            return stream.read()
        except Exception as e:
            print(f"Error capturing image: {e}")
            return None
    
    def connect(self):
        """Connect to the server"""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
            self.socket = None
        
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(10)  # 10 second timeout
            self.socket.connect((self.server_ip, self.server_port))
            self.connected = True
            print(f"Connected to server at {self.server_ip}:{self.server_port}")
            return True
        except Exception as e:
            self.connected = False
            print(f"Connection failed: {e}")
            return False
    
    def send_data(self, data):
        """Send data to the server with size prefix"""
        if not self.connected or not self.socket:
            return False
        
        try:
            # Add image data if needed
            if self.image_counter >= IMAGE_CAPTURE_INTERVAL:
                data['image'] = self.capture_image()
                self.image_counter = 0
            else:
                self.image_counter += 1
            
            # Serialize and send data
            serialized_data = pickle.dumps(data)
            size_prefix = len(serialized_data).to_bytes(4, byteorder='big')
            
            self.socket.sendall(size_prefix + serialized_data)
            
            # Wait for acknowledgment
            size_data = self.socket.recv(4)
            if not size_data:
                raise Exception("No response from server")
            
            size = int.from_bytes(size_data, byteorder='big')
            response_data = b''
            
            # Receive the full response
            while len(response_data) < size:
                chunk = self.socket.recv(min(BUFFER_SIZE, size - len(response_data)))
                if not chunk:
                    break
                response_data += chunk
                
            response = pickle.loads(response_data)
            print(f"Server response: {response}")
            
            # Send any stored offline data
            if self.offline_data:
                self.send_offline_data()
                
            return True
            
        except Exception as e:
            print(f"Error sending data: {e}")
            self.connected = False
            # Store data locally when offline
            self.store_offline_data(data)
            return False
    
    def store_offline_data(self, data):
        """Store data locally when connection is lost"""
        # Remove image data to save space
        if 'image' in data:
            del data['image']
        
        self.offline_data.append(data)
        
        # Save to local storage
        timestamp = datetime.fromtimestamp(data['timestamp']).strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(DATA_DIR, f"offline_{timestamp}.json")
        
        try:
            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"Stored offline data to {filename}")
            
            # Keep offline data list manageable
            if len(self.offline_data) > 100:
                self.offline_data = self.offline_data[-100:]
        except Exception as e:
            print(f"Error storing offline data: {e}")
    
    def send_offline_data(self):
        """Send stored offline data when connection is restored"""
        if not self.offline_data:
            return
            
        print(f"Sending {len(self.offline_data)} stored offline data points...")
        
        # Send oldest data first
        for data in self.offline_data[:]:
            try:
                serialized_data = pickle.dumps(data)
                size_prefix = len(serialized_data).to_bytes(4, byteorder='big')
                self.socket.sendall(size_prefix + serialized_data)
                
                # Wait for acknowledgment
                self.socket.recv(1024)
                
                # Remove from offline storage
                self.offline_data.remove(data)
                print(f"Successfully sent offline data from {datetime.fromtimestamp(data['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}")
                
                # Small delay to avoid overwhelming the server
                time.sleep(0.5)
                
            except Exception as e:
                print(f"Failed to send offline data: {e}")
                return False
        
        print(f"All offline data sent successfully")
        return True
    
    def load_offline_data(self):
        """Load any previously stored offline data"""
        offline_files = [f for f in os.listdir(DATA_DIR) if f.startswith('offline_') and f.endswith('.json')]
        
        for file in offline_files:
            try:
                with open(os.path.join(DATA_DIR, file), 'r') as f:
                    data = json.load(f)
                    self.offline_data.append(data)
            except Exception as e:
                print(f"Error loading offline data from {file}: {e}")
        
        if offline_files:
            print(f"Loaded {len(offline_files)} offline data files")
    
    def start(self):
        """Start the client operation"""
        print(f"===== Autonomous Vehicle Client =====")
        print(f"Vehicle ID: {VEHICLE_ID}")
        
        if not self.server_ip:
            self.server_ip = input("Enter server IP address: ")
            self.save_config()
        
        print(f"Connecting to server at {self.server_ip}:{self.server_port}")
        print("Press Ctrl+C to stop")
        print("=====================================")
        
        # Load any existing offline data
        self.load_offline_data()
        
        self.running = True
        
        while self.running:
            if not self.connected:
                if not self.connect():
                    print(f"Will retry in {RECONNECT_INTERVAL} seconds...")
                    time.sleep(RECONNECT_INTERVAL)
                    continue
            
            # Read sensor data
            data = self.read_sensors()
            print(f"Sensor data: Temp={data['temp']}°C, Pressure={data['pressure']}hPa")
            
            # Send data to server
            self.send_data(data)
            
            # Wait for next interval
            time.sleep(SEND_INTERVAL)
    
    def stop(self):
        """Stop the client and clean up"""
        self.running = False
        
        if has_camera:
            try:
                self.camera.close()
            except:
                pass
        
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
        
        print("Client stopped")

def signal_handler(sig, frame):
    print("\nStopping client...")
    if 'client' in globals():
        client.stop()
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    client = AutonomousVehicleClient()
    client.start()