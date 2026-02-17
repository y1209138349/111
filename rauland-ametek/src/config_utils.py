from pathlib import Path
from typing import Union
import yaml


def load_config(path: Union[str, Path] = "config.yaml") -> dict:
    """Load a YAML configuration file.
    
    Parameters
    ----------
    path : str | Path
        Path to the YAML config file.
    
    Returns
    -------
    dict
        Parsed configuration dictionary.
    
    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    yaml.YAMLError
        If there is a syntax error in the YAML file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    
    try:
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
            if cfg is None:
                print(f"[warning] Config file {path.resolve()} is empty. Returning empty dict.")
                return {}
            return cfg
    except yaml.YAMLError as ye:
        raise yaml.YAMLError(f"Error parsing YAML file {path.resolve()}: {ye}")
    except Exception as e:
        raise RuntimeError(f"Unexpected error loading config {path.resolve()}: {e}")

