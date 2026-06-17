src/hi_extrapolation_model/
├── trainers/
│   ├── trainer.py        # classe Trainer
│   ├── loops.py          # train_one_epoch / evaluate_one_epoch
│   ├── losses.py         # masked_mse_loss, etc.
│   ├── metrics.py        # rmse, mae, accuracy si besoin
│   ├── utils.py          # move_to_device, AverageMeter, save_checkpoint
│   └── state_space.py    # StateSpaceMonitor (sert pour l'analyse de l'évolution de l'esapce latent construit durant le training)