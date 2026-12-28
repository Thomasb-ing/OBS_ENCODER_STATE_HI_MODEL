

import pandas as pd
import numpy as np
from contextlib import nullcontext
from pandas.api.types import is_numeric_dtype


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

    # on pense a faire le slice pour bien avoir Z_i=backbone(Z_{i-1},X_i) puis head(Z_i,U_{i+1})=Y_{i+1} donc on décale de 1 les features contextuelles et les features à prédire
    x_full = df[full_features].to_numpy(dtype=np.float32)[:-1]
    x_context = df[context_features].to_numpy(dtype=np.float32)[1:]
    y = df[predict_features].to_numpy(dtype=np.float32)[1:]

    # The latent state at index t is produced from df[t]. Keep the auxiliary
    # RUL target on that same index; prediction/context remain aligned to t+1.
    arrays = {
        "x_full": x_full,
        "x_context": x_context,
        "y": y,
        "length": len(y),
    }
    if "rul" in df.columns:
        rul_cap = float(cfg.get("preprocessing", {}).get("rul_cap", 130.0))
        rul = df["rul"].to_numpy(dtype=np.float32)[:-1]
        arrays["rul_eff"] = np.minimum(rul, rul_cap).astype(np.float32)

    return arrays


def _numeric_columns_are_compatible(df, columns, target_dtype):
    for col in columns:
        if not is_numeric_dtype(df[col]):
            return False
        if str(df[col].dtype) != str(target_dtype):
            return False
    return True


def _convert_numeric_columns(df, numeric_columns, target_dtype, limit):
    if _numeric_columns_are_compatible(df, numeric_columns, target_dtype):
        return df

    for col in numeric_columns:
        if is_numeric_dtype(df[col]):
            s = df[col]
        else:
            s = pd.to_numeric(df[col], errors="coerce")
        s = s.clip(-limit, limit)
        if str(s.dtype) != str(target_dtype):
            s = s.astype(target_dtype)
        df[col] = s
    return df


def preprocess_single_engine_dataframe(df, cfg):
    profiler = cfg.get("_dataset_build_profiler")
    engine_id = str(cfg.get("_current_engine_id", ""))

    def measure(step, n_rows=None):
        if profiler is None:
            return nullcontext()
        return profiler.measure(step, n_items=1, n_rows=n_rows, detail=engine_id)

    with measure("preprocess_sort_values", n_rows=len(df)):
        df = sort_engine_dataframe(df, sort_by=cfg['preprocessing'].get('sort_by'))

    columns_to_keep = list(dict.fromkeys(
        cfg['features']['all_features']
        + cfg['features'].get('predict_features', [])
        + cfg['preprocessing']['features']
    ))
    with measure("preprocess_select_columns", n_rows=len(df)):
        if not set(columns_to_keep).issubset(df.columns):
            missing_cols = set(columns_to_keep) - set(df.columns)
            raise ValueError(f"Missing columns in DataFrame: {missing_cols}")
        df = df[columns_to_keep]
    with measure("preprocess_dropna_initial", n_rows=len(df)):
        df = df.dropna()

    limit = 10e20
    numeric_columns = list(dict.fromkeys(
        cfg['features']['all_features']
        + cfg['features'].get('predict_features', [])
    ))
    with measure("preprocess_numeric_to_float", n_rows=len(df)):
        df = _convert_numeric_columns(
            df,
            numeric_columns=numeric_columns,
            target_dtype=cfg['preprocessing']['type_col_all_feature'],
            limit=limit,
        )

    with measure("preprocess_dropna_final", n_rows=len(df)):
        df = df.dropna()

    return df



