import tensorrt as trt
import pycuda.driver as cuda
import numpy as np
import os
import time
import sys
import ctypes
import pycuda.autoinit

# CONFIGURAZIONE STRUTTURE PERSISTENTI (Svolta 1)
BATCH_SIZE = 1

def load_engine(plan_path):
    # Lettura e deserializzazione diretta senza rigenerare il Runtime ogni volta
    return 
    
# ALLOCAZIONE MEMORIA UNIFICATA (ZERO-COPY)
def allocate_bindings_zero_copy(engine, context):
    """Sfrutta la memoria unificata della Jetson Nano eliminando le copie esplicite"""
    host_inout = {}
    bindings_ptrs = []
    np_dtype = np.float32

    # Blocco 1: input.1
    host_mem = cuda.pagelocked_empty(
        110592,
        dtype=np_dtype,
        mem_flags=cuda.host_alloc_flags.PORTABLE
    )
    device_ptr = host_mem.base.get_device_pointer()
    bindings_ptrs.append(int(device_ptr))
    host_inout["input.1"] = {"is_input": True, "buffer": host_mem, "shape": (1, 3, 144, 256)}

    # Blocco 2: input ausiliario "27"
    host_mem = cuda.pagelocked_empty(
        12,
        dtype=np_dtype,
        mem_flags=cuda.host_alloc_flags.PORTABLE
    )
    device_ptr = host_mem.base.get_device_pointer()
    bindings_ptrs.append(int(device_ptr))
    host_inout["27"] = {"is_input": True, "buffer": host_mem, "shape": (1, 12)}

    # Blocco 3: output
    host_mem = cuda.pagelocked_empty(
        20,
        dtype=np_dtype,
        mem_flags=cuda.host_alloc_flags.PORTABLE
    )
    device_ptr = host_mem.base.get_device_pointer()
    bindings_ptrs.append(int(device_ptr))
    host_inout["output"] = {"is_input": False, "buffer": host_mem, "shape": (1, 20)}

    return bindings_ptrs, host_inout

def main():

    cuda_context = None
    try:
        # FASE 1: Inizializzazione Hardware CUDA
        t_cuda_start = time.perf_counter()
        cuda.init()
        #cuda_context = cuda.Device(0).make_context()
        t_cuda_end = time.perf_counter()

        plan_path = "sb3net.plan"
        #plan_path = "/tmp/sb3net.plan"
        #plan_path = "/mnt/ramdisk/sbnet.trt"
        np.random.seed(42)

        # FASE 2: Caricamento e Deserializzazione .plan
        t_load_start = time.perf_counter()
        engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(plan_path, "rb").read())
        t_load_end = time.perf_counter()
        t_context_start = time.perf_counter()
        context = engine.create_execution_context()
        t_context_end = time.perf_counter()

        # FASE 3: Allocazione Memoria Zero-Copy e Generazione Dati
        t_alloc_start = time.perf_counter()
        bindings_ptrs, host_inout = allocate_bindings_zero_copy(engine, context)
        
        host_inout["input.1"]["buffer"][:] = np.random.rand(1, 3, 144, 256).astype(np.float32).ravel()
        host_inout["27"]["buffer"][:] = np.random.rand(1, 12).astype(np.float32).ravel()
        t_alloc_end = time.perf_counter()

        # FASE 4: Esecuzione Inferenza Pura (Zero-Copy)
        t_inf_start = time.perf_counter()
        ok = context.execute_v2(bindings_ptrs)
        if not ok:
            raise RuntimeError("Errore durante l'inferenza TensorRT!")
        t_inf_end = time.perf_counter()

        # Post-processing rapido
        output_buffer = host_inout["output"]["buffer"]
        output_logits = output_buffer.reshape((BATCH_SIZE, -1))
        azioni_predette = np.argmax(output_logits, axis=1)

        # --- REPORT TEMPISTICA ---
        print("\n" + "="*40)
        print("        PROFILING APPLICAZIONE")
        print("="*40)
        print(f"1. Inizializzazione CUDA:    {(t_cuda_end - t_cuda_start) * 1000:.2f} ms")
        print(f"2. Deserializzazione .plan:  {(t_load_end - t_load_start) * 1000:.2f} ms")
        print(f"2.5. Creazione context:  {(t_context_end - t_context_start) * 1000:.2f} ms")
        print(f"3. Allocazione & Prep Input: {(t_alloc_end - t_alloc_start) * 1000:.2f} ms")
        print(f"4. Inferenza TRT (V2 Pura):  {(t_inf_end - t_inf_start) * 1000:.2f} ms")
        print("-" * 40)
        print(f"Azione predetta: {azioni_predette}")
        print("="*40 + "\n")

    except Exception as e:
        print(f"Errore: {e}")

    finally:
        if cuda_context:
            t_pop_start = time.time()
            cuda_context.pop()
            t_pop_end = time.time()
            
            # Calcolo e stampa del tempo di pop del contesto
            t_pop_ms = (t_pop_end - t_pop_start) * 1000
            print(f"5. Rimozione Contesto CUDA (Pop): {t_pop_ms:.2f} ms")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
