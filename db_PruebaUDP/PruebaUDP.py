import socket
import time
import json

UDP_IP = "127.0.0.1"
UDP_PORT = 5052

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

i = 0
while True:
    payload = json.dumps({"frame": i, "x": 1.25, "y": -0.5})
    sock.sendto(payload.encode("utf-8"), (UDP_IP, UDP_PORT))
    i += 1
    time.sleep(1 / 30)  # Simula envío a 30 FPS