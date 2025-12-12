import os
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

images_path_val_zgrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/zgrowth'

def apply_crop():
    preprocess = transforms.Compose([
        transforms.CenterCrop(1620),
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.8, 0.8, 0.8, 0.2),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=5),
    ])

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

    # preprocess = transforms.Compose([
    #     transforms.CenterCrop(1620),
    #     transforms.Resize((512, 512)),
    #     # transforms.RandomHorizontalFlip(),
    #     # transforms.RandomVerticalFlip(),
    #     get_color_distortion(s=1.0),
    #     transforms.RandomApply(
    #         [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))],
    #         p=0.5
    #     ),
    # ])


    for i, fname in enumerate(sorted(os.listdir(images_path_val_zgrowth))):
        if fname.lower().endswith(".avif"):
            if i < 5:
                path = os.path.join(images_path_val_zgrowth, fname)

                img = Image.open(path).convert("RGB")
                img_tensor = preprocess(img)
                plt.imshow(img_tensor)
                path_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save_augmentations/'

                plt.axis("off")
                plt.savefig(path_save + f"plot_{fname}_save_{i}.png", dpi=300, bbox_inches='tight')
                plt.show()

apply_crop()
