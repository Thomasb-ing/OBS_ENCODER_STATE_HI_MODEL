## Information préliminaires

### Structure du projet
```
OBS_ENCODER_STATE_HI_MODEL/
├── .git/
├── .gitignore
├── README.md
├── requirements.txt
├── setup.py
├── scripts/
│   ├── train.py        (empty)
│   └── eval.py         (empty)
└── src/
    └── hi_extrapolation_model/
        ├── __init__.py
        ├── losses/
        │   ├── __init__.py
        │   └── base.py
        ├── models/
        │   ├── __init__.py
        │   ├── backbones.py
        │   ├── base.py
        │   ├── encoders.py
        │   └── heads.py
        ├── trainers/
        │   └── __init__.py
        ├── utils/
        │   ├── __init__.py
        │   └── helpers.py
```s


## Installation

### Prerequisites

- Python 3.12
- PyTorch 2.5.1
- CUDA-compatible GPU with CUDA 11.8

#### Installion editing mode

1. **Clone repo**

```bash
git clone ssh://git@gitlab.sofa.snm.snecma:s623977/obs_encoder_state_hi_model.git
cd obs_encoder_state_hi_model
```


2. **Create a new pip environment:**

```bash
python -m venv .venv
source .venv/Script/activate
```
NB: remplacer Script par bin si vous etes sur linux (Script est pour les windows)
3. **Install PyTorch with CUDA support:**

```bash
pip install torch==2.5.1+cu118 -f "https://artifactory.sofa.snm.snecma/artifactory/pytorch/whl/torch_stable.html"
```

4. **Install dev mode**

```bash
pip install -e . "[dev]"
```

Pour le dev mode, si des modifications sont jugés utiles, vous pouvez tester le code via l'outil pytest

```bash
pytest tests -v
```


#### Install project mode


1. **Create a new pip environment:**

```bash
python -m venv .venv
source .venv/Script/activate
```

2. **Install PyTorch with CUDA support:**

```bash
pip install torch==2.5.1+cu118 -f "https://artifactory.sofa.snm.snecma/artifactory/pytorch/whl/torch_stable.html"
```


3. **Install package via pip+gitlab***
Si vous avez besoin de projet mais en tant que package python a utiliser sans faire de modifications
```bash
pip install OBS_ENCODER_STATE_HI_model @ git+ssh://git@gitlab.sofa.snm.snecma:s623977/obs_encoder_state_hi_model.git
```



## Model Training
