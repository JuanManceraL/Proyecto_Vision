import socket
import json
from typing import Any, Dict

import config

class UDPSender:
    def __init__(self, ip: str = config.UDP_IP, port: int = config.UDP_PORT):
        self.address = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, data: Dict[str, Any]):
        payload = json.dumps(data).encode("utf-8")
        self.sock.sendto(payload, self.address)

    def close(self):
        self.sock.close()