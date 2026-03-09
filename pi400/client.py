import socket
import pickle
import time

def send_data(host, port=5555, data=None):
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    
    try:
        client_socket.connect((host, port))
        print(f"Connected to {host}:{port}")
        
        # Send data
        serialized_data = pickle.dumps(data)
        client_socket.send(serialized_data)
        print(f"Sent: {data}")
        
        # Receive response
        response = client_socket.recv(4096)
        if response:
            received_data = pickle.loads(response)
            print(f"Response: {received_data}")
            return received_data
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client_socket.close()

if __name__ == "__main__":
    # You'll need to replace this with the actual IP of your server
    server_ip = input("Enter server IP address: ")
    
    # Example of sending different types of data
    while True:
        temp=int(input("enter temp"))
        pressure=int(input("enter pressure"))
        message = {"temp":temp,"pressure":pressure,"timestamp":time.time()}
        send_data(server_ip, data=message)