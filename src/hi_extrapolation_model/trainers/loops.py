# trainers/loops.py
import torch
import time
from .utils import EpochTracker, move_batch_to_device


def _sync_if_needed(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _update_padding_stats(stats, batch):
    lengths = batch.get("lengths")
    if lengths is None:
        mask = batch.get("mask")
        if mask is None:
            return
        lengths = mask.sum(dim=1)

    batch_size = int(lengths.numel())
    max_length = int(lengths.max().item())
    valid_steps = int(lengths.sum().item())
    padded_shape_steps = batch_size * max_length

    stats["n_batches"] += 1
    stats["valid_steps"] += valid_steps
    stats["padded_shape_steps"] += padded_shape_steps
    stats["padded_steps"] += padded_shape_steps - valid_steps


def _finalize_timing_logs(logs, timings, padding_stats, epoch_time_sec=None):
    logs.update(
        {
            "time_data_sec": timings["data"],
            "time_device_sec": timings["device"],
            "time_forward_sec": timings["forward"],
            "time_backward_sec": timings["backward"],
            "time_optimizer_sec": timings["optimizer"],
            "time_epoch_sec": epoch_time_sec if epoch_time_sec is not None else sum(timings.values()),
            "n_batches": padding_stats["n_batches"],
            "valid_steps": padding_stats["valid_steps"],
            "padded_steps": padding_stats["padded_steps"],
            "padded_shape_steps": padding_stats["padded_shape_steps"],
            "padding_ratio": (
                padding_stats["padded_steps"] / padding_stats["padded_shape_steps"]
                if padding_stats["padded_shape_steps"] > 0
                else 0.0
            ),
        }
    )
    return logs


def _update_running_logs(running, loss_logs, metric_fns, outputs, batch, n):
    for name, value in loss_logs.items():
        running.update(name, value, n=n)

    preds = outputs["preds"]
    for metric_name, metric_fn in metric_fns.items():
        metric_value = metric_fn(preds, batch["y"], batch["mask"])
        running.update(metric_name, metric_value, n=n)


def train_one_epoch(model, loader, optimizer, objective, loss_fn, metric_fns, device, grad_clip_norm=None, epoch=None):
    model.train()

    running = EpochTracker(metric_names=list(metric_fns.keys()), device=device)
    
    
    for batch_idx,batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(batch    # dans le batch y a "x_full","x_context","lengths","mask"
        )

        loss, loss_logs = objective(outputs, batch, epoch=epoch)
        # loss = loss_fn(outputs, batch["y"], batch["mask"])
        loss.backward()

        
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()
        
        
        with torch.no_grad():
            _update_running_logs(
                running=running,
                loss_logs=loss_logs,
                metric_fns=metric_fns,
                outputs=outputs,
                batch=batch,
                n=batch["x_full"].size(0),
            )

            # for metric_name, metric_fn in metric_fns.items():
            #     metric_value = metric_fn(outputs, batch["y"], batch["mask"])
            #     running.update(metric_name, metric_value, n=batch["x_full"].size(0)) # detaché dans le running.update() donc pas besoin de detach ici

    return running.compute()


@torch.no_grad()
def evaluate_one_epoch(model, loader, loss_fn, objective, metric_fns, device, debug=False, epoch=None):
    model.eval()

    running = EpochTracker(metric_names=list(metric_fns.keys()),device=device)
    
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        if debug:
            lengths = batch["mask"].sum(dim=1)
            print("\n=== DEBUG evaluate_one_epoch ===")
            print("x_full.shape:", batch["x_full"].shape)
            print("x_full.device:", batch["x_full"].device)
            print("mask.shape:", batch["mask"].shape)
            print("mask.device:", batch["mask"].device)
            print("mask dtype:", batch["mask"].dtype)
            print("mask unique:", torch.unique(batch["mask"]))
            print("lengths:", lengths)
            print("lengths dtype:", lengths.dtype)
            print("lengths device:", lengths.device)
            print("lengths min:", lengths.min().item())
            print("lengths max:", lengths.max().item())
            print("bad idx:", torch.where(lengths <= 0)[0])
            print("number bad:", (lengths <= 0).sum().item())
            
        outputs = model(
            batch,
            debug=debug,
        )

        # loss = loss_fn(outputs, batch["y"], batch["mask"])
        loss, loss_logs = objective(outputs, batch, epoch=epoch)
        _update_running_logs(
            running=running,
            loss_logs=loss_logs,
            metric_fns=metric_fns,
            outputs=outputs,
            batch=batch,
            n=batch["x_full"].size(0),
        )

        # for metric_name, metric_fn in metric_fns.items():
        #     metric_value = metric_fn(outputs["preds"], batch["y"], batch["mask"])
        #     running.update(metric_name, metric_value, n=batch["x_full"].size(0))

    return running.compute()



import time
import torch


def train_one_epoch_debug_time(
    model,
    loader,
    optimizer,
    objective,
    loss_fn,
    metric_fns,
    device,
    grad_clip_norm=None,
    verbose_batches=True,
    epoch=None,
):
    model.train()

    running = EpochTracker(metric_names=list(metric_fns.keys()), device=device)

    t_data = 0.0
    t_device = 0.0
    t_forward = 0.0
    t_loss_backward = 0.0
    t_step = 0.0
    n_batches = 0

    end_prev = time.perf_counter()

    for batch_idx, batch in enumerate(loader):
        t0 = time.perf_counter()
        t_data += t0 - end_prev

        batch = move_batch_to_device(batch, device)
        t1 = time.perf_counter()
        t_device += t1 - t0

        optimizer.zero_grad(set_to_none=True)

        outputs = model(batch)
        t2 = time.perf_counter()
        t_forward += t2 - t1

        loss, loss_logs = objective(outputs, batch, epoch=epoch)
        loss.backward()
        t3 = time.perf_counter()
        t_loss_backward += t3 - t2

        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()
        t4 = time.perf_counter()
        t_step += t4 - t3

        with torch.no_grad():
            _update_running_logs(
                running=running,
                loss_logs=loss_logs,
                metric_fns=metric_fns,
                outputs=outputs,
                batch=batch,
                n=batch["x_full"].size(0),
            )

            # for metric_name, metric_fn in metric_fns.items():
            #     metric_value = metric_fn(outputs, batch["y"], batch["mask"])
            #     # if torch.is_tensor(metric_value):
            #     #     metric_value = metric_value.detach().item()
            #     running.update(metric_name, metric_value, n=batch["x_full"].size(0))

        n_batches += 1

        if verbose_batches:
            print(
                f"[batch {batch_idx}] "
                f"data={t0 - end_prev:.4f}s | "
                f"device={t1 - t0:.4f}s | "
                f"forward={t2 - t1:.4f}s | "
                f"loss+backward={t3 - t2:.4f}s | "
                f"step={t4 - t3:.4f}s"
            )

        end_prev = time.perf_counter()

    print(
        f"[epoch] "
        f"data={t_data:.4f}s | "
        f"device={t_device:.4f}s | "
        f"forward={t_forward:.4f}s | "
        f"loss+backward={t_loss_backward:.4f}s | "
        f"step={t_step:.4f}s | "
        f"batches={n_batches}"
    )

    if n_batches > 0:
        print(
            f"[epoch avg/batch] "
            f"data={t_data / n_batches:.4f}s | "
            f"device={t_device / n_batches:.4f}s | "
            f"forward={t_forward / n_batches:.4f}s | "
            f"loss+backward={t_loss_backward / n_batches:.4f}s | "
            f"step={t_step / n_batches:.4f}s"
        )

    return running.compute()






######### TBPTT ###############


def train_one_epoch_tbptt(*args, **kwargs):
    raise NotImplementedError("TBPTT is not currently wired with TrainingObjective.")


# def train_one_epoch_tbptt(model, loader, optimizer, objective, loss_fn, metric_fns, device, chunk_len, grad_clip_norm=None):
#     model.train()

#     running = EpochTracker(metric_names=list(metric_fns.keys()),device=device)

#     for batch in loader:
#         batch = move_batch_to_device(batch, device)

#         optimizer.zero_grad(set_to_none=True)

#         outputs = model(batch,state=state, return_state=True     # dans le batch y a "x_full","x_context","lengths","mask"
#         )

#         loss = objective(outputs, batch, epoch=None)
#         loss.backward()

        
#         if grad_clip_norm is not None:
#             torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

#         optimizer.step()
        
        
#         with torch.no_grad():
#             # From here we can detach() all (nothing will update the loss for optimizer)
#             running.update("loss", loss, n=batch["x_full"].size(0))

#             for metric_name, metric_fn in metric_fns.items():
#                 metric_value = metric_fn(outputs["preds"], batch["y"], batch["mask"])
#                 running.update(metric_name, metric_value, n=batch["x_full"].size(0))

#     return running.compute()




# def train_one_epoch_tbptt(
#     model,
#     loader,
#     optimizer,
#     objective,
#     metric_fns,
#     device,
#     chunk_len,
#     grad_clip_norm=None,
# ):
#     model.train()
#     running = EpochTracker(metric_names=list(metric_fns.keys()),device=device)

#     for batch in loader:
#         batch = move_batch_to_device(batch, device)

#         # état récurrent transporté entre chunks d'un même batch
#         state = None

#         T = batch["x_full"].size(1)

#         for start in range(0, T, chunk_len):
#             chunk_batch, raw_chunk_lengths, chunk_mask = _build_chunk_batch(
#                 batch=batch,
#                 start=start,
#                 chunk_len=chunk_len,
#             )

#             # s'il n'y a plus aucune donnée valide dans ce chunk, on arrête
#             if not chunk_mask.any():
#                 break

#             optimizer.zero_grad(set_to_none=True)

#             out = model(
#                 chunk_batch,
#                 state=state,
#                 return_state=True,
#             )

#             preds = out["preds"]
#             new_state = out["final_state"]

#             # pour les séries "inactives" (chunk_length=0), on ne veut pas
#             # que le GRU mette à jour l'état sur le padding artificiel
#             active_mask = raw_chunk_lengths > 0
#             new_state = _restore_inactive_state(new_state, state, active_mask)

#             loss = loss_fn(preds, chunk_batch["y"], chunk_batch["mask"])
#             loss.backward()

#             if grad_clip_norm is not None:
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

#             optimizer.step()

#             # TBPTT = coupure du graphe entre chunks
#             state = _detach_state(new_state)

#             with torch.no_grad():
#                 # pondération plus cohérente en TBPTT:
#                 # nombre de pas valides plutôt que nombre de séries
#                 n_valid = int(chunk_batch["mask"].sum().item())

#                 running.update("loss", loss, n=n_valid)

#                 preds_detached = preds.detach()
#                 for metric_name, metric_fn in metric_fns.items():
#                     metric_value = metric_fn(
#                         preds_detached,
#                         chunk_batch["y"],
#                         chunk_batch["mask"],
#                     )
#                     running.update(metric_name, metric_value, n=n_valid)

#     return running.compute()


def train_one_epoch_timed(model, loader, optimizer, objective, loss_fn, metric_fns, device, grad_clip_norm=None, epoch=None):
    model.train()

    running = EpochTracker(metric_names=list(metric_fns.keys()), device=device)
    timings = {
        "data": 0.0,
        "device": 0.0,
        "forward": 0.0,
        "backward": 0.0,
        "optimizer": 0.0,
    }
    padding_stats = {
        "n_batches": 0,
        "valid_steps": 0,
        "padded_steps": 0,
        "padded_shape_steps": 0,
    }

    epoch_start = time.perf_counter()
    end_prev = epoch_start

    for batch_idx, batch in enumerate(loader):
        t0 = time.perf_counter()
        timings["data"] += t0 - end_prev

        batch = move_batch_to_device(batch, device)
        _sync_if_needed(device)
        t1 = time.perf_counter()
        timings["device"] += t1 - t0

        optimizer.zero_grad(set_to_none=True)

        outputs = model(batch)
        _sync_if_needed(device)
        t2 = time.perf_counter()
        timings["forward"] += t2 - t1

        loss, loss_logs = objective(outputs, batch, epoch=epoch)
        loss.backward()

        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        _sync_if_needed(device)
        t3 = time.perf_counter()
        timings["backward"] += t3 - t2

        optimizer.step()
        _sync_if_needed(device)
        t4 = time.perf_counter()
        timings["optimizer"] += t4 - t3

        with torch.no_grad():
            _update_running_logs(
                running=running,
                loss_logs=loss_logs,
                metric_fns=metric_fns,
                outputs=outputs,
                batch=batch,
                n=batch["x_full"].size(0),
            )
            _update_padding_stats(padding_stats, batch)

        end_prev = time.perf_counter()

    epoch_time_sec = time.perf_counter() - epoch_start
    return _finalize_timing_logs(running.compute(), timings, padding_stats, epoch_time_sec)
