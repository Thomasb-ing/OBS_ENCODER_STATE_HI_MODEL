#%%
import torch

from hi_extrapolation_model.dataset.pipeline import preprocess_fleet_frames
from hi_extrapolation_model.dataset.engine_dataset import EngineDataset
from hi_extrapolation_model.dataset.collate import engine_collate_fn
from hi_extrapolation_model.models.factories import build_model
from hi_extrapolation_model.trainers.trainer import Trainer, TrainerConfig
# from hi_extrapolation_model.trainers.metrics import accuracy

from torch.utils.data import DataLoader
import yaml
import pickle
#%%
# 1. Charger les données brutes
# PATH_CONFIG=r"C:\SafApp\WORK\OBS_ENCODER_STATE_HI_model\configs\runs\run_leap1a_sv_lstm.yaml"
# PATH_CONFIG=r"C:\Users\Thomas Binet\Documents\Thèse\CODING\OBS_ENCODER_STATE_HI_MODEL\configs\runs\run_leap1a_sv_lstm.yaml"
PATH_CONFIG=r"C:\Users\Thomas Binet\Documents\Thèse\CODING\OBS_ENCODER_STATE_HI_MODEL\configs\runs\run_model_GRU_split_entier_engine.yaml"
#PATH_CONFIG=r"/Users/thomasbinet/Documents/These/Code/OBS_ENCODER_STATE_HI_MODEL/configs/runs/test_transfert_poids_model.yaml"

with open(PATH_CONFIG, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)# ta config yaml déjà chargée

print(cfg)
#%%
fleet_dict = pickle.load(open(cfg["fleet_no_process"]["fleet"],'rb'))  # ton dict brut {ESN: pd.DataFrame}
n = len(fleet_dict)
fleet_dict = dict(list(fleet_dict.items())[:n])
# #%%

# ['598480',
# '598411',
# '598522',
# '599811',
# '59A414',
# '59B189',
# '598193',
# '59B923']
#%%
# 2. Préparer les données
fleet_train, fleet_valid, fleet_test = preprocess_fleet_frames(fleet_dict, cfg)
# with open("processed_dataset.pkl", "rb") as f:
#     artifact = pickle.load(f)

# fleet_train = artifact["fleet_train"]
# fleet_valid = artifact["fleet_valid"]
# fleet_test = artifact["fleet_test"]
# cfg["training"]["batch_size"]=126
#%%
# with open("/Users/thomasbinet/Documents/These/Code/DATA/configs/runs/processed_dataset_sup_300.pkl", "rb") as f:
#     artifact = pickle.load(f)

# fleet_train = artifact["fleet_train"]
# fleet_valid = artifact["fleet_valid"]
# fleet_test = artifact["fleet_test"]
# cfg["training"]["batch_size"]=126
#%%
# 3. Construire les datasets
train_dataset = EngineDataset(fleet_train)
valid_dataset = EngineDataset(fleet_valid)
test_dataset = EngineDataset(fleet_test)
#%%
# 4. Construire les dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=cfg["training"]["batch_size"],
    shuffle=True,
    collate_fn=engine_collate_fn,
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=cfg["training"]["batch_size"],
    shuffle=False,
    collate_fn=engine_collate_fn,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=cfg["training"]["batch_size"],
    shuffle=False,
    collate_fn=engine_collate_fn,
)


#%%

batch = next(iter(train_loader))

print(batch.keys())
print("engine_ids :", batch["engine_ids"])
print("x_full shape :", batch["x_full"].shape)
print("x_context shape :", batch["x_context"].shape)
print("y shape :", batch["y"].shape)
print("lengths shape :", batch["lengths"].shape)
print("mask shape :", batch["mask"].shape)

print("lengths :", batch["lengths"])
print("mask dtype :", batch["mask"].dtype)
print("x_full dtype :", batch["x_full"].dtype)
print("x_context dtype :", batch["x_context"].dtype)
print("y dtype :", batch["y"].dtype)
#%%
# 5. Construire le modèle

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

model = build_model(cfg).to(device)


batch = next(iter(train_loader))
batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

model = build_model(cfg).to(device)
out = model(batch,debug=True)

loss = model.masked_mse_loss(
    preds=out["preds"],
    targets=batch["y"],
    mask=batch["mask"],
)
#%%

# 6. Optimizer / loss / device
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)

# optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["lr"])
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4,
)

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    loss_fn=model.masked_mse_loss,
    scheduler=None,
    writer=None,
    config=TrainerConfig(
        epochs=200,
        device=device, # mps pour mac
        validate_every=10,
        monitor="loss",

        monitor_mode="min",
    ),
)

# 8. Lancer l'entraînement
trainer.fit(
    train_loader,
    valid_loader,
)
