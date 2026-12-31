"""Exercise the real TCP client, including Chinese history and reset."""
import socket
import sys

with socket.create_connection(("127.0.0.1", int(sys.argv[1]) if len(sys.argv)>1 else 18888), timeout=120) as client:
    client.sendall(("/max 48\n请记住数字7319，只回复收到。\n"
                    "刚才的数字是多少？只输出数字。\n/reset\n/think\n/quit\n").encode())
    data = b"".join(iter(lambda: client.recv(4096), b"")).decode()
    print(data)
    assert data.count("[A3 client") == 2
    assert "7319" in data.split("[DeepSeek-V4.1]> ")[2]
    assert "Context cleared" in data and "Thinking mode: ON" in data and "Bye!" in data
