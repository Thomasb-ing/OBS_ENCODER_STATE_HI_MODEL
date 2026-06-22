import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class _DatasetBuildProfiler:
    def __init__(self, cfg):
        profile_cfg = cfg.get("dataset_build_profile", {})
        self.enabled = profile_cfg.get("enabled", False)
        self.path = profile_cfg.get("path")
        self.rows = []

    def measure(self, step, n_items=None, n_rows=None, detail=""):
        return _ProfileTimer(self, step, n_items=n_items, n_rows=n_rows, detail=detail)

    def add(self, step, duration_sec, n_items=None, n_rows=None, detail=""):
        if not self.enabled:
            return
        self.rows.append(
            {
                "step": step,
                "duration_sec": duration_sec,
                "n_items": n_items,
                "n_rows": n_rows,
                "detail": detail,
            }
        )

    def write(self):
        if not self.enabled or not self.path:
            return

        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = path.exists()
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["step", "duration_sec", "n_items", "n_rows", "detail"],
            )
            if not file_exists:
                writer.writeheader()
            writer.writerows(self.rows)


class _ProfileTimer:
    def __init__(self, profiler, step, n_items=None, n_rows=None, detail=""):
        self.profiler = profiler
        self.step = step
        self.n_items = n_items
        self.n_rows = n_rows
        self.detail = detail
        self.started_at = None

    def __enter__(self):
        if self.profiler.enabled:
            self.started_at = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.profiler.enabled and self.started_at is not None:
            self.profiler.add(
                self.step,
                time.perf_counter() - self.started_at,
                n_items=self.n_items,
                n_rows=self.n_rows,
                detail=self.detail,
            )


def _preprocess_and_segment_engine(args):
    (
        engine_id,
        df,
        cfg,
        do_split_tail,
        min_length,
        max_length,
        profiler,
    ) = args

    from .preprocessing import preprocess_single_engine_dataframe
    from .segmentation import split_engine_dataframe_by_contiguous_tail

    engine_cfg = cfg.copy()
    engine_cfg["_dataset_build_profiler"] = profiler
    engine_cfg["_current_engine_id"] = engine_id

    with profiler.measure(
        "preprocess_engine",
        n_items=1,
        n_rows=len(df),
        detail=str(engine_id),
    ):
        df_processed = preprocess_single_engine_dataframe(df, engine_cfg)

    if do_split_tail:
        with profiler.measure(
            "segment_engine",
            n_items=1,
            n_rows=len(df_processed),
            detail=str(engine_id),
        ):
            segments_dict, metadata_rows = split_engine_dataframe_by_contiguous_tail(
                engine_id=engine_id,
                df=df_processed,
                cfg=cfg,
            )
    else:
        segments_dict = {engine_id: df_processed}
        metadata_rows = []

    kept_segments = {}
    kept_count = 0
    skipped_count = 0
    for segment_id, df_segment in segments_dict.items():
        seq_len = len(df_segment)

        if seq_len < min_length:
            print(f"Engine {segment_id} skipped ({seq_len} < {min_length})")
            skipped_count += 1
            continue
        if seq_len > max_length:
            print(f"Engine {segment_id} skipped ({seq_len} > {max_length})")
            skipped_count += 1
            continue

        kept_segments[segment_id] = df_segment
        kept_count += 1

    profiler.add(
        "filter_segments",
        0.0,
        n_items=kept_count,
        n_rows=skipped_count,
        detail=str(engine_id),
    )

    return kept_segments, metadata_rows


def preprocess_fleet_frames(fleet_dict, cfg):
    from .preprocessing import (
        select_and_convert_engine_df_to_arrays,
    )

    profiler = _DatasetBuildProfiler(cfg)
    processed = {}
    segmentation_metadata = []
    min_length = cfg["preprocessing"].get("min_length", 1)
    max_length = cfg["preprocessing"].get("max_length", float("inf"))
    do_split_tail = cfg["preprocessing"].get("split_by_contiguous_tail", False)
    parallel_cfg = cfg["preprocessing"].get("parallel", {})
    max_workers = int(parallel_cfg.get("max_workers", 0) or 0)
    backend = parallel_cfg.get("backend", "thread")

    with profiler.measure("preprocess_and_segment_fleet", n_items=len(fleet_dict)):
        task_args = [
            (engine_id, df, cfg, do_split_tail, min_length, max_length, profiler)
            for engine_id, df in fleet_dict.items()
        ]

        if max_workers > 1 and backend == "thread":
            with profiler.measure(
                "preprocess_parallel_dispatch",
                n_items=len(task_args),
                detail=f"backend=thread;max_workers={max_workers}",
            ):
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    results = list(executor.map(_preprocess_and_segment_engine, task_args))
        else:
            results = [_preprocess_and_segment_engine(args) for args in task_args]

        for kept_segments, metadata_rows in results:
            processed.update(kept_segments)
            segmentation_metadata.extend(metadata_rows)

    if cfg["data_split"]:
        from .splits import manage_split

        with profiler.measure(
            "split_fleet",
            n_items=len(processed),
            n_rows=sum(len(df) for df in processed.values()),
        ):
            fleet_train, fleet_valid, fleet_test = manage_split(processed, cfg)

    if cfg["normalization"]["apply"]:
        from .normalization import FleetStandardizer

        normalizer = FleetStandardizer()
        normalization_columns = list(
            dict.fromkeys(
                cfg["features"]["all_features"]
                + cfg["features"].get("predict_features", [])
            )
        )
        with profiler.measure(
            "normalizer_fit",
            n_items=len(fleet_train),
            n_rows=sum(len(df) for df in fleet_train.values()),
            detail=",".join(normalization_columns),
        ):
            normalizer.fit(fleet_train, columns=normalization_columns)

        with profiler.measure(
            "normalizer_transform_train",
            n_items=len(fleet_train),
            n_rows=sum(len(df) for df in fleet_train.values()),
        ):
            fleet_train_norm = normalizer.transform_fleet(fleet_train)

        with profiler.measure(
            "normalizer_transform_valid",
            n_items=len(fleet_valid),
            n_rows=sum(len(df) for df in fleet_valid.values()),
        ):
            fleet_valid_norm = normalizer.transform_fleet(fleet_valid)

        with profiler.measure(
            "normalizer_transform_test",
            n_items=len(fleet_test),
            n_rows=sum(len(df) for df in fleet_test.values()),
        ):
            fleet_test_norm = normalizer.transform_fleet(fleet_test)

        with profiler.measure("normalizer_save", detail=cfg["normalization"]["PATH_norm"]):
            normalizer.save(cfg["normalization"]["PATH_norm"])

        print("Normalization Done for columns :\n", normalization_columns, "\n")
        print("Save Path : ", cfg["normalization"]["PATH_norm"], "\n")

    fleet_train, fleet_valid, fleet_test = {}, {}, {}
    with profiler.measure(
        "convert_train_to_arrays",
        n_items=len(fleet_train_norm),
        n_rows=sum(len(df) for df in fleet_train_norm.values()),
    ):
        for engine_id, df in fleet_train_norm.items():
            fleet_train[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)

    del fleet_train_norm

    with profiler.measure(
        "convert_valid_to_arrays",
        n_items=len(fleet_valid_norm),
        n_rows=sum(len(df) for df in fleet_valid_norm.values()),
    ):
        for engine_id, df in fleet_valid_norm.items():
            fleet_valid[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)

    del fleet_valid_norm

    with profiler.measure(
        "convert_test_to_arrays",
        n_items=len(fleet_test_norm),
        n_rows=sum(len(df) for df in fleet_test_norm.values()),
    ):
        for engine_id, df in fleet_test_norm.items():
            fleet_test[engine_id] = select_and_convert_engine_df_to_arrays(df, cfg)

    del fleet_test_norm

    profiler.write()

    return fleet_train, fleet_valid, fleet_test
