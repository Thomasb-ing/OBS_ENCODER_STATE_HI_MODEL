#!/bin/bash

# Dossier où se trouve CE fichier .sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Root du projet : ici on remonte de deux niveaux
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# dossier ous e trouve les datas

DATA_ROOT="$(cd $PROJECT_ROOT/../DATA && pwd)" # le nom du fichier est dico_data2016-2025_07_29_fullcol.pkl


echo "Creating necessary directories..."
mkdir -p tensorboard
mkdir -p checkpoints
mkdir -p logs
echo "------------------------------------"
echo "Script dir: $SCRIPT_DIR"
echo "Project root: $PROJECT_ROOT"

export SCRIPT_DIR
export DATA_ROOT
export PROJECT_ROOT

cd "$PROJECT_ROOT" || exit 1
source .venv/bin/activate

python "$PROJECT_ROOT/src/hi_extrapolation_model/cli/train.py" \
  --data_dir "$DATA_ROOT" \
  --parent_exp_file "$SCRIPT_DIR"