#Golden run

import sys
import os
import time
from pathlib import Path

print("Current working directory:", os.getcwd())

# Resolve parent of map_tool_box directly from current notebook directory
repo_root = Path.cwd().parents[1].resolve()  # Points to /media/STORAGE/g.galasso

if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

print(f"[PATH] Repository root added to sys.path: {repo_root}")

from map_tool_box.host.maptoolbox.modules import MyControl
from map_tool_box.host.maptoolbox.modules import Spawner
from map_tool_box.host.maptoolbox.modules import Astar
from map_tool_box.host.maptoolbox.modules import Utils
from map_tool_box.host.maptoolbox.modules import Model
from map_tool_box.host.maptoolbox.modules import Environment

# =====================================================================
# 1. MODEL CONFIGURATION & WEIGHTS LOADING
# =====================================================================
model_name = 'AirSim_Navigation/DRL_beta'
models_directory = Utils.get_global('models_directory')
model_directory = Path(models_directory, model_name.replace(' ', '/'))
config_path = Path(model_directory, 'config.py')

if not config_path.exists():
    raise FileNotFoundError(f"Configuration file not found at: {config_path}")

# Temporarily reset sys.argv to prevent Jupyter kernel argument collisions
saved_argv = sys.argv
sys.argv = [str(config_path)]
try:
    with open(config_path) as f:
        exec(compile(f.read(), "__main__.py", "exec"), globals())
finally:
    sys.argv = saved_argv

# Strict model loading: raise error if weights are missing
model_path = Path(model_directory, 'model.zip')
if not model_path.exists():
    raise FileNotFoundError(
        f"Critical error: Model weights file not found at {model_path}. Execution aborted."
    )

model = Model.read_model(model_path)
print(f"[MODEL] Model '{model_name}' successfully loaded from {model_path}.")

# =====================================================================
# 2. ENVIRONMENT & SPAWNER SETUP
# =====================================================================
paths = Astar.read_curriculum('AirSimNH', 'version_1', 'test', n_paths=100, difficulties=None)
spawner = Spawner.CurricululmEval(paths)
environment = Environment.Episodic(data_map, spawner, actor, observer, terminators, [])

# =====================================================================
# 3. OUTPUT DIRECTORIES & PATH CONFIGURATION (WITH RESUME SUPPORT)
# =====================================================================
base_output_dir = Path.cwd() / "golden_runs"

excel_dir = base_output_dir / "excel"
pickle_dir = base_output_dir / "pickle"

excel_dir.mkdir(parents=True, exist_ok=True)
pickle_dir.mkdir(parents=True, exist_ok=True)

sanitized_model_name = model_name.replace('/', '_').replace('\\', '_')

# Fresh run initialization with current timestamp
timestamp = time.strftime("%Y%m%d_%H%M%S")
write_pickle_path = pickle_dir / f"golden_episodes_{sanitized_model_name}_{timestamp}.p"
write_excel_path = excel_dir / f"golden_run_{sanitized_model_name}_{timestamp}.xlsx"
print(f"[NEW RUN] Initializing new evaluation run with timestamp: {timestamp}")

print(f"[OUTPUT] Excel reports path:     {write_excel_path}")
print(f"[OUTPUT] Pickle datasets path:   {write_pickle_path}")

# =====================================================================
# 4. GOLDEN RUN EXECUTION
# =====================================================================
print("\n" + "=" * 60)
print("[GOLDEN RUN] Starting local step-by-step baseline evaluation...")
print("=" * 60)

#==========DEBUGGING INFORMATION==========
# Mostra tutti i campi interni dell'istanza spawner
print("--- ATTRIBUTI DELL'OGGETTO SPAWNER ---")
for k, v in vars(environment.spawner).items():
    tipo = type(v).__name__
    lunghezza = len(v) if hasattr(v, '__len__') else 'N/A'
    print(f"Campo: {k:25s} | Tipo: {tipo:15s} | Len: {lunghezza}")
#==========DEBUGGING INFORMATION==========

accuracy, episodes = MyControl.eval_golden(
    environment,
    model,
    write_path=str(write_pickle_path),
    save_observations=False,
    save_qvalues=True,
    output_progress=True,
    excel_path=str(write_excel_path)
)

print("\n" + "=" * 60)
print(f"[GOLDEN RUN COMPLETED] Evaluation finished with accuracy: {accuracy:.2f}%")
print(f"[OUTPUT] Excel report saved to:  {write_excel_path}")
print(f"[OUTPUT] Pickle episodes saved to: {write_pickle_path}")
print("=" * 60 + "\n")