

import pandas as pd
import numpy as np


def sort_engine_dataframe(df, sort_by=None):
    '''Sort the DataFrame by specified columns or by index if no columns are provided.'''
    if sort_by is not None:
        df = df.sort_values(by=sort_by)
    else:
        print('No sorting values provided, sorting by index')
        try:
            df = df.sort_index()
        except Exception as e:
            print(f"Error occurred while sorting by index: {e}")
    return df



def clean_df_columns(df, all_features):
    # Ensure all required columns are present in the DataFrame
    if not set(all_features).issubset(df.columns):
        missing_cols = set(all_features) - set(df.columns)
        raise ValueError(f"Missing columns in DataFrame: {missing_cols}")
    # on récupère que les colonnes d'intérêt
    df=df[all_features]
    # on drop les lignes avec des valeurs manquantes
    df=df.dropna()
    return df


def preprocess_single_engine_dataframe(df, cfg):
    # toute les étapes de processing pour une dataframe d'un moteur
    # d'abord on trie les données
    df = sort_engine_dataframe(df, sort_by=cfg['preprocessing'].get('sort_by'))
    #ensuite on garde que les colonnes d'intérêt
    df = clean_df_columns(df, cfg['features']['all_features'] + cfg['preprocessing']['features']) # on garde aussi les features de preprocessing pour la suite (comme la date de dépose du moteur ou la date de début du vol pour faire des découpages par exemple)
    # on transforme les colonnes en float64
    #limit = np.finfo(np.float32).max
    limit=10e20

    for col in cfg['features']['all_features']:
        s = pd.to_numeric(df[col], errors="coerce")
        s = s.clip(-limit, limit)
        df[col] = s.astype(cfg['preprocessing']['type_col_all_feature'])
    return df.dropna()


def select_and_convert_engine_df_to_arrays(df, cfg):
    features_cfg = cfg["features"]

    full_features = features_cfg["all_features"]
    context_features = features_cfg["context_features"]
    predict_features = features_cfg["predict_features"]

    x_full = df[full_features].to_numpy(dtype=np.float32)
    x_context = df[context_features].to_numpy(dtype=np.float32)
    y = df[predict_features].to_numpy(dtype=np.float32)

    return {
        "x_full": x_full,
        "x_context": x_context,
        "y": y,
        "length": len(df),
    }



