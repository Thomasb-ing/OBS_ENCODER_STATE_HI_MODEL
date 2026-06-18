import torch

def resolve_device(device_cfg: str) -> torch.device:
    """
    Resolve the device to use for training.

    Args:
        device_cfg (str): The device configuration string. Can be "auto", "cuda", "mps", or "cpu".

    Returns:
        torch.device: The resolved device.
    """
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    elif device_cfg == "cuda":
        return torch.device("cuda")
    elif device_cfg == "mps":
        return torch.device("mps")
    elif device_cfg == "cpu":
        return torch.device("cpu")
    else:
        raise ValueError(f"Unknown device configuration: {device_cfg}")