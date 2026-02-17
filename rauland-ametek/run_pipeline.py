import os
import yaml
from src.collect_alarms_parquet import collect_alarms_parquet
from src.collect_events_parquet import collect_events_parquet
from src.run_logit import run_modeling as run_logit_modeling
from src.run_xgb import run_modeling as run_xgb_modeling
from src.config_utils import load_config

def main(config_path="config/config.yaml"):
    cfg = load_config(config_path)

    # ------------------------ Step 1: Collect Alarms ------------------------
    alarms_cfg = cfg["collect_alarms"]
    os.makedirs(os.path.dirname(alarms_cfg["out"]), exist_ok=True)
    print("Collecting alarms...")
    collect_alarms_parquet(config_path)
    
    # ------------------------ Step 2: Build Events ------------------------
    events_path_cfg = cfg["paths"]
    os.makedirs(os.path.dirname(events_path_cfg["events_file"]), exist_ok=True)
    print("Building events long table...")
    collect_events_parquet(config_path)
    
    # ------------------------ Step 3: Run Model Utils ------------------------
    model_cfg = cfg["modeling"]
    engine = model_cfg.get("engine", "logit")  # default back to logistic regression
    print("Running modeling utilities (engine = {engine})...")

    if engine == "logit":
        run_logit_modeling(config_path)
    elif engine == "xgb":
        run_xgb_modeling(config_path)
    else:
        raise ValueError(f"Unknown modeling engine: {engine}")
    print("Modeling finished.")
    
if __name__ == "__main__":
    main()
