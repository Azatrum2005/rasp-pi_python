import socket
import pickle
import time
import os
import csv
import threading
import json
from datetime import datetime
import signal
import sys

# Configuration
HOST = '0.0.0.0'  # Listen on all interfaces
PORT = 5555
BUFFER_SIZE = 65536  # Increased for image data
DATA_DIR = 'vehicle_data'
CONNECTION_TIMEOUT = 30  # Seconds

class AutonomousVehicleServer:
    def __init__(self, host=HOST, port=PORT):
        self.host = host
        self.port = port
        self.running = False
        self.clients = {}
        self.lock = threading.Lock()
        
        # Ensure data directory exists
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(os.path.join(DATA_DIR, 'images'), exist_ok=True)
        
        # Initialize CSV for sensor data
        self.csv_file = os.path.join(DATA_DIR, f'sensor_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
        with open(self.csv_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["timestamp", "vehicle_id", "temp", "pressure", "latitude", "longitude", "speed"])
    
    def _get_local_ip(self):
        """Get the server's IP address that other devices can connect to"""
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Doesn't need to be reachable
            s.connect(('10.255.255.255', 1))
            ip = s.getsockname()[0]
        except Exception:
            ip = '127.0.0.1'
        finally:
            s.close()
        return ip
    
    def handle_client(self, client_socket, client_address):
        """Handle each client connection in a separate thread"""
        print(f"New connection from {client_address}")
        vehicle_id = f"vehicle-{client_address[0]}"
        
        self.clients[vehicle_id] = {
            'address': client_address,
            'last_seen': time.time(),
            'status': 'connected'
        }
        
        try:
            client_socket.settimeout(CONNECTION_TIMEOUT)
            
            while self.running:
                try:
                    # Receive data with size prefix
                    size_data = client_socket.recv(4)
                    if not size_data:
                        break
                    
                    size = int.from_bytes(size_data, byteorder='big')
                    data = b''
                    
                    # Receive the full message in chunks
                    while len(data) < size:
                        chunk = client_socket.recv(min(BUFFER_SIZE, size - len(data)))
                        if not chunk:
                            break
                        data += chunk
                    
                    if not data:
                        break
                        
                    # Process received data
                    received_data = pickle.loads(data)
                    self.process_data(vehicle_id, received_data)
                    
                    # Update last seen
                    with self.lock:
                        self.clients[vehicle_id]['last_seen'] = time.time()
                    
                    # Send acknowledgment
                    response = {
                        "status": "ok",
                        "timestamp": time.time()
                    }
                    response_data = pickle.dumps(response)
                    size_prefix = len(response_data).to_bytes(4, byteorder='big')
                    client_socket.sendall(size_prefix + response_data)
                    
                except socket.timeout:
                    print(f"Connection to {vehicle_id} timed out")
                    break
                except Exception as e:
                    print(f"Error while handling client {vehicle_id}: {e}")
                    break
                    
        finally:
            with self.lock:
                if vehicle_id in self.clients:
                    self.clients[vehicle_id]['status'] = 'disconnected'
            client_socket.close()
            print(f"Connection with {vehicle_id} closed")
    
    def process_data(self, vehicle_id, data):
        """Process and store received data"""
        timestamp = time.time()
        
        # If there's image data, save it separately
        if 'image' in data:
            image_data = data.pop('image')
            if image_data:
                image_filename = os.path.join(DATA_DIR, 'images', f"{vehicle_id}_{int(timestamp)}.jpg")
                with open(image_filename, 'wb') as f:
                    f.write(image_data)
                print(f"Saved image: {image_filename}")
        
        # Log sensor data
        print(f"Data from {vehicle_id}: {data}")
        
        # Save to CSV
        with open(self.csv_file, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            row = [
                datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S.%f"),
                vehicle_id,
                data.get('temp', ''),
                data.get('pressure', ''),
                data.get('gps', {}).get('latitude', ''),
                data.get('gps', {}).get('longitude', ''),
                data.get('speed', '')
            ]
            writer.writerow(row)
        
        # Save complete data record as JSON for flexibility
        data_record = {**data, 'timestamp': timestamp, 'vehicle_id': vehicle_id}
        json_filename = os.path.join(DATA_DIR, f"{vehicle_id}_{int(timestamp)}.json")
        with open(json_filename, 'w') as f:
            json.dump(data_record, f, indent=2)
    
    def monitor_clients(self):
        """Monitor client connections and remove stale ones"""
        while self.running:
            time.sleep(10)  # Check every 10 seconds
            current_time = time.time()
            with self.lock:
                for vehicle_id, client_info in list(self.clients.items()):
                    if (current_time - client_info['last_seen'] > CONNECTION_TIMEOUT and 
                        client_info['status'] == 'connected'):
                        self.clients[vehicle_id]['status'] = 'timeout'
                        print(f"Client {vehicle_id} marked as timed out")
    
    def start(self):
        """Start the server"""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(5)
        self.server_socket.settimeout(1.0)  # Allow for clean shutdown
        
        self.running = True
        
        # Start client monitor thread
        monitor_thread = threading.Thread(target=self.monitor_clients)
        monitor_thread.daemon = True
        monitor_thread.start()
        
        local_ip = self._get_local_ip()
        print(f"====== Autonomous Vehicle Server ======")
        print(f"Server started on {local_ip}:{self.port}")
        print(f"Saving data to {os.path.abspath(DATA_DIR)}")
        print("Waiting for vehicle connections...")
        print("Press Ctrl+C to stop the server")
        print("=====================================")
        
        try:
            while self.running:
                try:
                    client_socket, client_address = self.server_socket.accept()
                    client_thread = threading.Thread(
                        target=self.handle_client,
                        args=(client_socket, client_address)
                    )
                    client_thread.daemon = True
                    client_thread.start()
                except socket.timeout:
                    continue
                except Exception as e:
                    if self.running:
                        print(f"Error accepting connection: {e}")
        except KeyboardInterrupt:
            print("\nShutting down server...")
        finally:
            self.stop()
    
    def stop(self):
        """Stop the server and clean up"""
        self.running = False
        
        try:
            self.server_socket.close()
        except:
            pass
        
        print("Server stopped")
        
        # Print summary
        print("\n===== Connection Summary =====")
        for vehicle_id, info in self.clients.items():
            print(f"{vehicle_id}: {info['status']}, last seen: {datetime.fromtimestamp(info['last_seen']).strftime('%H:%M:%S')}")

def signal_handler(sig, frame):
    print("\nShutting down server...")
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    server = AutonomousVehicleServer()
    server.start()