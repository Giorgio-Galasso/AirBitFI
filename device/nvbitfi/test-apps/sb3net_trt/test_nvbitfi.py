import socket
import pickle
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import os
import sys
import struct

# --- CONFIGURATION ---
JETSON_IP = '0.0.0.0'
PORT = 5005
#PLAN_PATH = "sb3net.plan"
PLAN_PATH = "/home/g.galasso/ssd/nvbit_release/tools/nvbitfi/test-apps/sb3net_trt/sb3net.plan"
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def allocate_bindings_zero_copy(engine):
    """Allocate unified memory (Zero-Copy) for single inference"""
    host_inout = {}
    bindings_ptrs = []
    np_dtype = np.float32

    # Input 1: Image (3 * 144 * 256)
    host_mem_img = cuda.pagelocked_empty(110592, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_img.base.get_device_pointer()))
    host_inout["input.1"] = {"buffer": host_mem_img}

    # Input 2: Auxiliary vector (1 * 12)
    host_mem_vec = cuda.pagelocked_empty(12, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_vec.base.get_device_pointer()))
    host_inout["27"] = {"buffer": host_mem_vec}

    # Output (1 * 20)
    host_mem_out = cuda.pagelocked_empty(20, dtype=np_dtype, mem_flags=cuda.host_alloc_flags.PORTABLE)
    bindings_ptrs.append(int(host_mem_out.base.get_device_pointer()))
    host_inout["output"] = {"buffer": host_mem_out}

    return bindings_ptrs, host_inout

def main():

    img = np.random.rand(3, 144, 256).astype(np.float32) / 255.0
    vec = np.random.rand(12).astype(np.float32)

    print("[ENGINE] Loading TensorRT model...")
    print("Current working directory:", os.getcwd())
    with open(PLAN_PATH, "rb") as f:
        engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()
    bindings_ptrs, host_inout = allocate_bindings_zero_copy(engine)

    # Direct writing of data into mapped buffers (Zero-Copy)
    host_inout['input.1']['buffer'][:] = img.ravel()
    host_inout['27']['buffer'][:] = vec.ravel()

    print("[INFERENCE] Running inference under Fault Injection...")
    ok = context.execute_v2(bindings_ptrs)
    if not ok:
        raise RuntimeError("Critical error during TensorRT inference!")

    # Extraction of the resulting action
    output_buffer = host_inout['output']['buffer']
    action = int(np.argmax(output_buffer))

    print(f"[RESULT] Inference completed successfully. Predicted action: {action}")

    # Convert pagelocked host buffer to standard numpy array for serialization
    output_array = np.array(output_buffer, dtype=np.float32)

    sys.exit(0) # Communicate to NVBitFI that execution terminated successfully

if __name__ == "__main__":
    main()