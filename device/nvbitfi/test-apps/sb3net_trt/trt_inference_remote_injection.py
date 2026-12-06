import socket
import pickle
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import os
import sys
import struct
#import time

# --- CONFIGURAZIONE ---
JETSON_IP = '0.0.0.0'
PORT = 5005
PLAN_PATH = "/home/g.galasso/g.galasso/nvbit_release/tools/nvbitfi/test-apps/sb3net_trt/sbnet.trt"
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def allocate_bindings_zero_copy(engine):
    """Alloca memoria unificata (Zero-Copy) per l'inferenza singola"""
    host_inout = {}
    bindings_ptrs = []
    np_dtype = np.float32

    # Input 1: Immagine (3 * 144 * 256)
    host_mem_img = cuda.pagelocked_empty(110592, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_img.base.get_device_pointer()))
    host_inout["input.1"] = {"buffer": host_mem_img}

    # Input 2: Vettore ausiliario (1 * 12)
    host_mem_vec = cuda.pagelocked_empty(12, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_vec.base.get_device_pointer()))
    host_inout["27"] = {"buffer": host_mem_vec}

    # Output (1 * 20)
    host_mem_out = cuda.pagelocked_empty(20, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_out.base.get_device_pointer()))
    host_inout["output"] = {"buffer": host_mem_out}

    return bindings_ptrs, host_inout

def main():
    '''
    # --- AVVIO CRONOMETRO ---
    start_time = time.perf_counter()
    '''

    # 1. Configurazione e apertura del Socket Server
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    # REUSEPORT e' cruciale per permettere al sistema operativo di riassegnare subito la porta 5005
    try:
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    except AttributeError:
        pass

    server_sock.bind((JETSON_IP, PORT))
    server_sock.listen(1)

    print(f"[READY] Server di iniezione NVBitFI in ascolto sulla porta {PORT}...")

    inference_done = False

    # Eseguiamo il ciclo finche' non abbiamo completato con successo l'unica inferenza richiesta
    while not inference_done:
        conn = None
        try:
            conn, addr = server_sock.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            
            while True:
                # 2. Ricezione dell'header (lunghezza pacchetto)
                raw_size = conn.recv(4)
                print(raw_size)
                if not raw_size:
                    break
                    
                size = int.from_bytes(raw_size, 'big')

                # --- GESTIONE HANDSHAKE (PING/PONG) ---
                if size == 0:
                    conn.sendall((999).to_bytes(4, 'big'))
                    print("[HANDSHAKE] Ricevuto ping dal PC. Risposto con PONG.")
                    continue 

                # --- GESTIONE INFERENZA REALE (L'unico step di questo run) ---
                print(f"[DATA] Ricezione dell'osservazione reale per l'iniezione ({size} byte)...")
                
                # 3. Ricezione del payload completo (pickle)
                data = b""
                while len(data) < size:
                    packet = conn.recv(size - len(data))
                    if not packet:
                        break
                    data += packet

                if len(data) < size:
                    print("[ERROR] Pacchetto dati incompleto.")
                    break

                # 4. Deserializzazione ed elaborazione
                obs = pickle.loads(data)
                img = obs['img'].astype(np.float32) / 255.0
                vec = obs['vec'].astype(np.float32)

                print("[ENGINE] Caricamento del modello TensorRT...")
                with open(PLAN_PATH, "rb") as f:
                    engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())
                
                context = engine.create_execution_context()
                bindings_ptrs, host_inout = allocate_bindings_zero_copy(engine)

                # Scrittura diretta dei dati nei buffer mappati (Zero-Copy)
                host_inout['input.1']['buffer'][:] = img.ravel()
                host_inout['27']['buffer'][:] = vec.ravel()

                print("[INFERENCE] Esecuzione dell'inferenza sotto Fault Injection...")
                ok = context.execute_v2(bindings_ptrs)
                if not ok:
                    raise RuntimeError("Errore critico durante l'inferenza TensorRT!")

                # Estrazione dell'azione risultante
                output_buffer = host_inout['output']['buffer']
                action = int(np.argmax(output_buffer))

                # Convertiamo il buffer host pagelocked in un array numpy standard per serializzarlo
                output_array = np.array(output_buffer, dtype=np.float32)

                # 6. Impacchettiamo azione e output_data in un dizionario serializzato
                response_payload = pickle.dumps({
                    'action': action,
                    'output_data': output_array
                }, protocol=2)

                # 7. Invio della risposta (Dimensione + Payload)
                response_size = struct.pack('>I', len(response_payload))
                conn.sendall(response_size + response_payload)
                
                print(f"[SUCCESS] Risposta inviata al PC (Azione: {action} | Output shape: {output_array.shape}).")
                
                # Segnamo che l'inferenza e' completata con successo
                inference_done = True
                break

        except Exception as e:
            print(f"[ERROR] Errore durante la sessione: {e}")
            # In caso di errore critico, usciamo comunque per non bloccare NVBitFI
            inference_done = True 
        finally:
            if conn:
                conn.close()

    # --- SPEGNIMENTO PULITO ---
    server_sock.close()
    
    '''
    print("[TERMINATED] Step completato. Chiusura del server e rilascio delle risorse.")
    # --- FINE CRONOMETRO ---
    end_time = time.perf_counter()
    elapsed_ms = (end_time - start_time) * 1000  # Convertito in millisecondi

    # --- SCRITTURA IN APPEND E CHIUSURA ---
    log_filename = "/home/g.galasso/g.galasso/nvbit_release/tools/nvbitfi/test-apps/sb3net_trt/injection_timings.txt"  # Scegli il nome o percorso del file
    with open(log_filename, "a") as f:
        f.write(f"{elapsed_ms:.2f}\n")

    print(f"[TIMING] Durata salvata: {elapsed_ms:.2f} ms in '{log_filename}'")
    '''
    
    sys.exit(0) # Comunica a NVBitFI che l'esecuzione e' terminata con successo
if __name__ == "__main__":
    main()
