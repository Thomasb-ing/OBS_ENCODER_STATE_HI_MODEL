




def preprocess_fleet_frames(fleet_dict, cfg):
    from .preprocessing import preprocess_single_engine_dataframe,convert_engine_df_to_arrays
    processed = {}
    min_length = cfg["preprocessing"].get("min_length", 0)
    max_length = cfg["preprocessing"].get("max_length", float("inf"))
    for engine_id, df in fleet_dict.items():
        df_processed = preprocess_single_engine_dataframe(df, cfg) # sort+ dropna + selection des colonnes (a la fois celle du training + celles du preprocessing)
        if len(df_processed) < min_length:
            print(f"Engine {engine_id} skipped due to insufficient data length ({len(df_processed)} < {min_length})")
            continue
        if len(df_processed) > max_length:
            print(f"Engine {engine_id} skipped due to excessive data length ({len(df_processed)} > {max_length})")
            continue
        processed[engine_id] = df_processed
        
    # découpage par variable catégorielle (comme pour la tail pour séparer par date de dépose moteur)
    
    for engine_id, df in fleet_dict.items():
        
    
    
    # decoupage en train/valid/test à faire ici
    from .splits import manage_split
    fleet_train, fleet_valid, fleet_test = manage_split(processed, cfg)

    # ensuite on peut faire la normalisation si demandé dans la config
    if cfg['normalization']['apply']:
        from .normalization import FleetStandardizer
        normalizer = FleetStandardizer()
        normalizer.fit(fleet_train_df, columns=cfg['features']['all_features'])
        fleet_train_df = normalizer.transform_fleet(fleet_train_df)
        fleet_valid_df = normalizer.transform_fleet(fleet_valid_df)
    
    
    
    # enfin on récuoer les colonnes utile que pour la suite et on convertit en arrays pour le modèle
    fleet_train,fleet_valid,fleet_test={},{},{}
    for engine_id, df in fleet_train_df.items():
        fleet_train[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)

    del fleet_train_df

    for engine_id, df in fleet_valid_df.items():
        fleet_valid[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)
    
    del fleet_valid_df

    for engine_id, df in fleet_test_df.items():
        fleet_test[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)
    del fleet_test_df

    return fleet_train, fleet_valid, fleet_test