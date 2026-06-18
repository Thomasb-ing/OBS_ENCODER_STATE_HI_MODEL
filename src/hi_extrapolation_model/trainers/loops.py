# trainers/loops.py
import torch
import time
from .utils import EpochTracker, move_batch_to_device



def train_one_epoch(model, loader, optimizer, loss_fn, metric_fns, device, grad_clip_norm=None):
    model.train()

    running = EpochTracker(metric_names=list(metric_fns.keys()))
    
    
    for batch_idx,batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad()

        outputs = model(batch    # dans le batch y a "x_full","x_context","lengths","mask"
        )["preds"]

        loss = loss_fn(outputs, batch["y"], batch["mask"])
        loss.backward()

        
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()
        
        
        with torch.no_grad():
            # From here we can detach() all (nothing will update the loss for optimizer)
            running.update("loss", loss.item(), n=batch["x_full"].size(0))

            for metric_name, metric_fn in metric_fns.items():
                metric_value = metric_fn(outputs, batch["y"], batch["mask"])
                running.update(metric_name, float(metric_value), n=batch["x_full"].size(0))

    return running.compute()


@torch.no_grad()
def evaluate_one_epoch(model, loader, loss_fn, metric_fns, device,debug=False):
    model.eval()

    running = EpochTracker(metric_names=list(metric_fns.keys()))
    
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
        )["preds"]

        loss = loss_fn(outputs, batch["y"], batch["mask"])
        running.update("loss", loss.item(), n=batch["x_full"].size(0))

        for metric_name, metric_fn in metric_fns.items():
            metric_value = metric_fn(outputs, batch["y"], batch["mask"])
            running.update(metric_name, float(metric_value), n=batch["x_full"].size(0))

    return running.compute()



import time
import torch


def train_one_epoch_debug_time(
    model,
    loader,
    optimizer,
    loss_fn,
    metric_fns,
    device,
    grad_clip_norm=None,
    verbose_batches=True,
):
    model.train()

    running = EpochTracker(metric_names=list(metric_fns.keys()))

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

        optimizer.zero_grad()

        outputs = model(batch)["preds"]
        t2 = time.perf_counter()
        t_forward += t2 - t1

        loss = loss_fn(outputs, batch["y"], batch["mask"])
        loss.backward()
        t3 = time.perf_counter()
        t_loss_backward += t3 - t2

        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()
        t4 = time.perf_counter()
        t_step += t4 - t3

        with torch.no_grad():
            running.update("loss", loss.item(), n=batch["x_full"].size(0))

            for metric_name, metric_fn in metric_fns.items():
                metric_value = metric_fn(outputs, batch["y"], batch["mask"])
                if torch.is_tensor(metric_value):
                    metric_value = metric_value.detach().item()
                running.update(metric_name, metric_value, n=batch["x_full"].size(0))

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


def train_one_epoch_tbptt(model, loader, optimizer, loss_fn, metric_fns, device, cluster, grad_clip_norm=None):
    model.train()

    running = EpochTracker(metric_names=list(metric_fns.keys()))

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad()

        outputs = model(batch,state=state, return_state=True     # dans le batch y a "x_full","x_context","lengths","mask"
        )["preds"]

        loss = loss_fn(outputs, batch["y"], batch["mask"])
        loss.backward()

        
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()
        
        
        with torch.no_grad():
            # From here we can detach() all (nothing will update the loss for optimizer)
            running.update("loss", loss.item(), n=batch["x_full"].size(0))

            for metric_name, metric_fn in metric_fns.items():
                metric_value = metric_fn(outputs, batch["y"], batch["mask"])
                running.update(metric_name, float(metric_value), n=batch["x_full"].size(0))

    return running.compute()




def train_one_epoch_tbptt(
    model,
    loader,
    optimizer,
    loss_fn,
    metric_fns,
    device,
    chunk_len,
    grad_clip_norm=None,
):
    model.train()
    running = EpochTracker(metric_names=list(metric_fns.keys()))

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        # état récurrent transporté entre chunks d'un même batch
        state = None

        T = batch["x_full"].size(1)

        for start in range(0, T, chunk_len):
            chunk_batch, raw_chunk_lengths, chunk_mask = _build_chunk_batch(
                batch=batch,
                start=start,
                chunk_len=chunk_len,
            )

            # s'il n'y a plus aucune donnée valide dans ce chunk, on arrête
            if not chunk_mask.any():
                break

            optimizer.zero_grad(set_to_none=True)

            out = model(
                chunk_batch,
                state=state,
                return_state=True,
            )

            preds = out["preds"]
            new_state = out["final_state"]

            # pour les séries "inactives" (chunk_length=0), on ne veut pas
            # que le GRU mette à jour l'état sur le padding artificiel
            active_mask = raw_chunk_lengths > 0
            new_state = _restore_inactive_state(new_state, state, active_mask)

            loss = loss_fn(preds, chunk_batch["y"], chunk_batch["mask"])
            loss.backward()

            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

            optimizer.step()

            # TBPTT = coupure du graphe entre chunks
            state = _detach_state(new_state)

            with torch.no_grad():
                # pondération plus cohérente en TBPTT:
                # nombre de pas valides plutôt que nombre de séries
                n_valid = int(chunk_batch["mask"].sum().item())

                running.update("loss", float(loss.item()), n=n_valid)

                preds_detached = preds.detach()
                for metric_name, metric_fn in metric_fns.items():
                    metric_value = metric_fn(
                        preds_detached,
                        chunk_batch["y"],
                        chunk_batch["mask"],
                    )
                    running.update(metric_name, float(metric_value), n=n_valid)

    return running.compute()