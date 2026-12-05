import socket
import pickle
import struct
import sys
import numpy as np

# --- CONFIGURATION ---
JETSON_IP = "0.0.0.0"
PORT = 6006


def main():
    # Pre-inizializzazione del vettore random e del pacchetto di risposta prima della connessione
    dummy_qvalues = np.random.rand(20).astype(np.float32)
    dummy_action = int(np.argmax(dummy_qvalues))
    response_payload = pickle.dumps({
        "action": dummy_action,
        "output_data": dummy_qvalues
    }, protocol=2)
    response_packet = struct.pack(">I", len(response_payload)) + response_payload

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    except AttributeError:
        pass

    server_sock.bind((JETSON_IP, PORT))
    server_sock.listen(1)

    print(f"[READY] Single-shot dummy RTT server listening on port {PORT}...", flush=True)

    done = False

    while not done:
        conn = None
        try:
            conn, addr = server_sock.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            while True:
                # 1. Header reception (packet length)
                raw_size = conn.recv(4)
                if not raw_size:
                    break

                size = int.from_bytes(raw_size, "big")

                # --- HANDSHAKE HANDLING (PING/PONG) ---
                if size == 0:
                    conn.sendall((999).to_bytes(4, "big"))
                    print("[HANDSHAKE] Ping received -> PONG (999) sent.", flush=True)
                    continue

                # 2. Reception of the complete payload (pickle)
                data = b""
                while len(data) < size:
                    packet = conn.recv(size - len(data))
                    if not packet:
                        break
                    data += packet

                if len(data) < size:
                    print("[ERROR] Incomplete data packet.", flush=True)
                    done = True
                    break

                # 3. Deserialization of obs (CPU-only, no TensorRT/CUDA)
                _ = pickle.loads(data)

                # 4. Invio risposta pre-serializzata
                conn.sendall(response_packet)

                print(f"[SUCCESS] Obs received ({size} B) -> Dummy response sent (action={dummy_action}).", flush=True)
                done = True
                break

        except Exception as e:
            print(f"[ERROR] Session error: {e}", flush=True)
            done = True
        finally:
            if conn:
                conn.close()

    server_sock.close()
    print("[TERMINATED] Closing server and exiting.", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()