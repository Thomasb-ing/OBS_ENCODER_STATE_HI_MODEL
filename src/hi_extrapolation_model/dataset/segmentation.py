# on y met le code pour découper les moteurs selon la config yaml, se sera tout le temps selon les phases d'installation.



def split_engine_dataframe_by_contiguous_tail(engine_id, df, cfg):
    
    tail_col = cfg["preprocessing"].get("tail_column", "src_tl_num")

    if tail_col not in df.columns:
        raise ValueError(f"Colonne tail absente pour {engine_id}: {tail_col}")

    if df.empty:
        return {}, []

    df = df.copy()

    # nouveau segment à chaque changement de tail
    segment_group = (df[tail_col] != df[tail_col].shift(1)).cumsum()
    df["_segment_group"] = segment_group

    segments_dict = {}
    metadata_rows = []

    for i, (_, df_segment) in enumerate(df.groupby("_segment_group", sort=False)):
        df_segment = df_segment.drop(columns="_segment_group").copy()

        if df_segment.empty:
            continue

        segment_id = f"{engine_id}_{i}"
        tail_value = df_segment[tail_col].iloc[0]

        segments_dict[segment_id] = df_segment

        metadata_rows.append({
            "segment_id": segment_id,
            "original_esn": engine_id,
            "segment_index": i,
            "tail_value": tail_value,
            "nb_rows": len(df_segment),
        })

    return segments_dict, metadata_rows