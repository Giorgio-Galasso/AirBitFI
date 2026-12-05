import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import time
import gc

BATCH_SIZE = 1
NUM_RUNS = 1
PLAN_PATH = "sb3net.plan"

DESER_FILE = "deserialization_times_ms.txt"
INF_FILE = "inference_times_ms.txt"


def allocate_bindings_zero_copy():
    """Sfrutta la memoria unificata della Jetson Nano eliminando le copie esplicite."""
    host_inout = {}
    bindings_ptrs = []
    np_dtype = np.float32

    specs = [
        ("input.1", True, 110592, (1, 3, 144, 256)),
        ("27", True, 12, (1, 12)),
        ("output", False, 20, (1, 20)),
    ]

    for name, is_input, size, shape in specs:
        host_mem = cuda.pagelocked_empty(
            size,
            dtype=np_dtype,
            mem_flags=cuda.host_alloc_flags.PORTABLE
        )
        device_ptr = host_mem.base.get_device_pointer()
        bindings_ptrs.append(int(device_ptr))
        host_inout[name] = {"is_input": is_input, "buffer": host_mem, "shape": shape}

    return bindings_ptrs, host_inout


def run_single_iteration(input_img, input_aux):
    # 1. Caricamento e Deserializzazione .trt
    t_load_start = time.perf_counter()
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(PLAN_PATH, "rb").read())
    t_load_end = time.perf_counter()

    context = engine.create_execution_context()

    # 2. Allocazione Zero-Copy e copia input
    bindings_ptrs, host_inout = allocate_bindings_zero_copy()
    host_inout["input.1"]["buffer"][:] = input_img
    host_inout["27"]["buffer"][:] = input_aux

    # 3. Esecuzione Inferenza TRT Pura
    cuda.Context.synchronize()
    t_inf_start = time.perf_counter()
    ok = context.execute_v2(bindings_ptrs)
    cuda.Context.synchronize()
    t_inf_end = time.perf_counter()

    if not ok:
        raise RuntimeError("Errore durante l'inferenza TensorRT!")

    # Lettura output (verifica funzionalita')
    output_logits = host_inout["output"]["buffer"].reshape((BATCH_SIZE, -1))
    _ = np.argmax(output_logits, axis=1)

    deser_ms = (t_load_end - t_load_start) * 1000.0
    inf_ms = (t_inf_end - t_inf_start) * 1000.0

    # Rilascio esplicito risorse per evitare saturazione RAM su 100 run
    del context
    del engine
    del host_inout
    gc.collect()

    return deser_ms, inf_ms


def main():
    np.random.seed(42)
    input_img = np.random.rand(1, 3, 144, 256).astype(np.float32).ravel()
    input_aux = np.random.rand(1, 12).astype(np.float32).ravel()

    

    deser_times = []
    inf_times = []

    with open(DESER_FILE, "a") as f_deser, open(INF_FILE, "a") as f_inf:
        for i in range(NUM_RUNS):
            deser_ms, inf_ms = run_single_iteration(input_img, input_aux)
            deser_times.append(deser_ms)
            inf_times.append(inf_ms)

            f_deser.write(f"{deser_ms:.4f}\n")
            f_inf.write(f"{inf_ms:.4f}\n")
            f_deser.flush()
            f_inf.flush()

            print(f"[{i+1:03d}/{NUM_RUNS}] Deser: {deser_ms:.2f} ms | Inf: {inf_ms:.2f} ms")

    print("\n" + "=" * 45)
    print(f"Deserializzazione (Mean  Std): {np.mean(deser_times):.2f}  {np.std(deser_times):.2f} ms")
    print(f"Inferenza TRT     (Mean  Std): {np.mean(inf_times):.2f}  {np.std(inf_times):.2f} ms")
    print("=" * 45)


if __name__ == "__main__":
    main()