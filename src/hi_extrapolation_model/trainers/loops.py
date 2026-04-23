# trainers/loops.py
import torch
import time
from .utils import EpochTracker, move_batch_to_device



def train_one_epoch(model, loader, optimizer, loss_fn, metric_fns, device, grad_clip_norm=None):
    model.train()

    running = EpochTracker(metric_names=list(metric_fns.keys()))
    
    
    for batch in enumerate(loader):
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
def evaluate_one_epoch(model, loader, loss_fn, metric_fns, device):
    model.eval()

    running = EpochTracker(metric_names=list(metric_fns.keys()))

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        outputs = model(
            batch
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


def TBPP_train_one_epoch(model, loader, optimizer, loss_fn, metric_fns, device, cluster, grad_clip_norm=None):
    model.train()

    running = EpochTracker(metric_names=list(metric_fns.keys()))

    for batch in loader:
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