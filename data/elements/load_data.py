import os
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
import torch
from torchvision import transforms

from features.elements.simclr.simclr_class.class_simclr import SimCLRDataset


def get_data_dataloader(images_path: str, batch_size = 128):

    #the order matters
    preprocess_normal = transforms.Compose([
        transforms.CenterCrop(1620),
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    preprocess_dinov2 = transforms.Compose([
        transforms.CenterCrop(1620),
        transforms.Resize((518, 518)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_normal_tensors = []
    image_names = []


    for fname in sorted(os.listdir(images_path)):
        if fname.lower().endswith(".avif"):
            path = os.path.join(images_path, fname)

            img = Image.open(path).convert("RGB")
            img_tensor = preprocess_normal(img)

            image_normal_tensors.append(img_tensor)
            image_names.append(fname)

    dataset = TensorDataset(torch.stack(image_normal_tensors))
    print(f"Dataset: {len(dataset)}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    return dataloader, image_names

def get_data_dataloader_aug(images_path: str, batch_size = 128, num_workers = 8):
    dataset = SimCLRDataset(images_path)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"Lodaded {len(dataset)} images")
    return dataloader

