import os

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
from lightly.loss import NTXentLoss

import torch
from torch.cuda.amp import autocast, GradScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

def training_simclr(
    dataloader, simclr_model, device, model_name_save,
    num_epochs=100,
    train_path='/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/simclr/',
    initial_lr=1e-4,
    temperature=0.5
):
    simclr_model.to(device)
    optimizer = Adam(simclr_model.parameters(), lr=initial_lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    loss_fn = NTXentLoss(temperature=temperature)

    scaler = GradScaler()   # <<--- AMP scaler

    for epoch in range(num_epochs):
        simclr_model.train()
        total_loss = 0.0

        for batch_aug_1, batch_aug_2, names in dataloader[0]:

            batch_aug_1 = batch_aug_1.to(device, non_blocking=True)
            batch_aug_2 = batch_aug_2.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # ---- MIXED PRECISION ----
            with autocast(dtype=torch.float16):
                z_i, z_j, _, _ = simclr_model(batch_aug_1, batch_aug_2)
                loss = loss_fn(z_i, z_j)

            # escalonamento do gradiente
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # ---------------------------

            total_loss += loss.item()

        scheduler.step()

        avg_loss = total_loss / len(dataloader[0])
        print(f"Epoch [{epoch + 1}/{num_epochs}] - Loss: {avg_loss:.4f} - LR: {scheduler.get_last_lr()[0]:.6f}")

    if train_path is not None:
        os.makedirs(train_path, exist_ok=True)
        torch.save(simclr_model.state_dict(), os.path.join(train_path, model_name_save))
        print(f"Model saved at {train_path}")

    return simclr_model
