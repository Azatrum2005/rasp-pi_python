import socket
import pickle
import time
import csv
import os
import cv2
import numpy as np

# Configuration
HOST = '0.0.0.0'  # Listen on all interfaces
PORT = 5555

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

def start_server():
    """Start the server"""
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 922840*2)
    
    # Ensure data directory exists
    os.makedirs('vehicle_data', exist_ok=True)
    os.makedirs(os.path.join('vehicle_data','image_data'),exist_ok=True)
    # Create or open CSV file for data logging
    csv_file = os.path.join('vehicle_data', f'sensor_data_{int(time.time())}.csv')
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "temp", "pressure","imgshape"])
    
    try:
        server_socket.bind((HOST, PORT))
        server_socket.listen(5)
        
        local_ip = get_local_ip()
        # print(f"=== Vehicle Data Server ===")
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
                        return
                        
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
                    # # Receive data
                    # data = client.recv()
                    # if not data:
                    #     break
                    
                    received_data = pickle.loads(data)
                    img_array = np.frombuffer(
                        received_data['image'], 
                        dtype=np.uint8
                    ).reshape(received_data['imgshape'])
                    # cv2.imshow("recieved_img",img_array)
                    cv2.waitKey(1)

                    img_filename = f"image_{int(received_data['timestamp'])}.jpg"
                    img_path = os.path.join('image_data', img_filename)
                    img_path = os.path.join('vehicle_data',img_path)
                    cv2.imwrite(img_path, img_array)

                    print(f"Received: {received_data["timestamp"],received_data["imgshape"]}")
                    
                    # Save to CSV
                    with open(csv_file, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(received_data['timestamp'])),
                            received_data['temp'],
                            received_data['pressure'],
                            received_data['imgshape']
                        ])
                    
                    # Send response
                    response = "Data received successfully"
                    client.send(pickle.dumps(response))
            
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
        server_socket.close()
        print("Server stopped")

if __name__ == "__main__":
    start_server()