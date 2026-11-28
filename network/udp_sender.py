import socket
import json
from typing import Any, Dict

class UDPSender:
    def __init__(self, ip: str = "127.0.0.1", port: int = 5052):
        self.address = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, data: Dict[str, Any]):
        payload = json.dumps(data).encode("utf-8")
        self.sock.sendto(payload, self.address)

    def close(self):
        self.sock.close()