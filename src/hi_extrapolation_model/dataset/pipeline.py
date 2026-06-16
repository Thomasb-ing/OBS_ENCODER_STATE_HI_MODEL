




def preprocess_fleet_frames(fleet_dict, cfg):
    from .preprocessing import preprocess_single_engine_dataframe,select_and_convert_engine_df_to_arrays
    from .segmentation import split_engine_dataframe_by_contiguous_tail
    processed = {}
    segmentation_metadata = []
    min_length = cfg["preprocessing"].get("min_length", 1)
    max_length = cfg["preprocessing"].get("max_length", float("inf"))
    do_split_tail = cfg["preprocessing"].get("split_by_contiguous_tail", False)

    for engine_id, df in fleet_dict.items():
        df_processed = preprocess_single_engine_dataframe(df, cfg) # sort+ dropna +drop_aberant_values? + selection des colonnes (a la fois celle du training + celles du preprocessing)
        
        if do_split_tail:
            segments_dict, metadata_rows = split_engine_dataframe_by_contiguous_tail(
                engine_id=engine_id,
                df=df_processed,
                cfg=cfg,
            )
        else:
            segments_dict = {engine_id: df_processed}
            metadata_rows = []
        
        

        # filtrage longueur sur chaque segment
        for segment_id, df_segment in segments_dict.items():
            seq_len = len(df_segment)

            if seq_len < min_length:
                print(f"Engine {segment_id} skipped ({seq_len} < {min_length})")
                continue
            if seq_len > max_length:
                print(f"Engine {segment_id} skipped ({seq_len} > {max_length})")
                continue
            else:
                processed[segment_id] = df_segment
                

        segmentation_metadata.extend(metadata_rows)

    
    
    # decoupage en train/valid/test à faire ici
    if cfg['data_split']:   
        from .splits import manage_split
        fleet_train, fleet_valid, fleet_test = manage_split(processed, cfg)
        

    # ensuite on peut faire la normalisation si demandé dans la config
    if cfg['normalization']['apply']:
        from .normalization import FleetStandardizer
        normalizer = FleetStandardizer()
        normalizer.fit(fleet_train, columns=cfg['features']['all_features'])
        fleet_train_norm = normalizer.transform_fleet(fleet_train)
        fleet_valid_norm = normalizer.transform_fleet(fleet_valid)
        fleet_test_norm = normalizer.transform_fleet(fleet_test)
        normalizer.save(cfg['normalization']['PATH_norm'])
        print('Normalization Done for columns :\n',cfg['features']['all_features'],'\n')
        print('Save Path : ',cfg['normalization']['PATH_norm'],'\n')
    
    
    # enfin on récuoer les colonnes utile que pour la suite et on convertit en arrays pour le modèle
    fleet_train,fleet_valid,fleet_test={},{},{}
    for engine_id, df in fleet_train_norm.items():
        fleet_train[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)

    del fleet_train_norm

    for engine_id, df in fleet_valid_norm.items():
        fleet_valid[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)
    
    del fleet_valid_norm

    for engine_id, df in fleet_test_norm.items():
        fleet_test[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)
    del fleet_test_norm

    return fleet_train, fleet_valid, fleet_test