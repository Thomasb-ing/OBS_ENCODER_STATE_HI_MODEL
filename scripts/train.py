#%%
from __future__ import annotations

import argparse
import importlib
import os
import pickle
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter


from hi_extrapolation_model.cli.train import main


if __name__ == "__main__":
    main()
    print('END OF TRAINING')