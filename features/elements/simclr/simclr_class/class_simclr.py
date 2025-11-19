import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def get_color_distortion(s=1.0):
    color_jitter = transforms.ColorJitter(
        0.8 * s,  # brightness
        0.8 * s,  # contrast
        0.8 * s,  # saturation
        0.2 * s  # hue
    )

    return transforms.Compose([
        transforms.RandomApply([color_jitter], p=0.8),
        transforms.RandomGrayscale(p=0.2),
    ])


preprocess = transforms.Compose([
    transforms.CenterCrop(1620),
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(0.8, 0.8, 0.8, 0.2),
    transforms.RandomGrayscale(p=0.2),
    transforms.GaussianBlur(kernel_size=5),
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485, 0.456, 0.406],
    #                      std=[0.229, 0.224, 0.225])
])

class SimCLRDataset(Dataset):
    def __init__(self, images_path: str):
        self.images_path = images_path
        self.image_files = sorted([f for f in os.listdir(images_path) if f.lower().endswith(".avif")])

        # Transformações SimCLR (augmentations aleatórias)
        self.transform = transforms.Compose([
            transforms.CenterCrop(1620),
            # transforms.RandomResizedCrop(
            #     size=224,
            #     scale=(0.08, 1.0),
            #     ratio=(0.75, 1.333)
            # ),
            transforms.RandomHorizontalFlip(p=0.5),
            get_color_distortion(s=1.0),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        fname = self.image_files[idx]
        path = os.path.join(self.images_path, fname)

        img = Image.open(path).convert("RGB")

        # Cria duas views aleatórias da mesma imagem
        xi = self.transform(img)
        xj = self.transform(img)

        return xi, xj, fname
