import socket
import pickle
import time
import subprocess
import re
import csv

def get_network_ip():
    try:
        # Run the hostname -I command
        result = subprocess.check_output(['hostname', '-I']).decode('utf-8').strip()
        # The first IP is typically the main network IP
        ips = result.split()
        if ips:
            return ips[0]
    except:
        pass
        
    # Fallback method
    try:
        # Create a socket to a public address
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return '0.0.0.0'  # Last resort

def start_server(port=5555):
    host = get_network_ip()
    print(f"Detected network IP: {host}")
    
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        print(f"Binding to {host}:{port}...")
        server_socket.bind((host, port))
        server_socket.listen(5)
        print(f"Server started on {host}:{port}")
        print("Waiting for connections...")
        
        with open('received_data.csv', 'w', newline='') as csvfile:  # 'a' for append mode
            writer = csv.writer(csvfile)
            writer.writerow(["temp","pressure","timestamp"])

        while True:
            client, address = server_socket.accept()
            # print(f"Connection established with {address}")
            
            # Receive data
            data = client.recv(4096)

            if data:
                received_data = pickle.loads(data)
                with open('received_data.csv', 'a', newline='') as csvfile:  # 'a' for append mode
                    writer = csv.writer(csvfile)
                    writer.writerow(received_data.values())
                print(f"Received: {received_data}")
                
                # Process the data (example)
                response = f"Server received: {received_data}"
                
                # Send response
                client.send(pickle.dumps(response))
            
            client.close()
            
    except KeyboardInterrupt:
        print("Server shutting down...")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        server_socket.close()

if __name__ == "__main__":
    start_server()