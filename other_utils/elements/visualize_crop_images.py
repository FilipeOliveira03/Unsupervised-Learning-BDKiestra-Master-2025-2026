import os
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

images_path_val_zgrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/zgrowth'

def apply_crop():
    preprocess = transforms.Compose([
        transforms.CenterCrop(1710),
    ])

    for i, fname in enumerate(sorted(os.listdir(images_path_val_zgrowth))):
        if fname.lower().endswith(".avif"):
            if i < 2:
                path = os.path.join(images_path_val_zgrowth, fname)

                img = Image.open(path).convert("RGB")
                img_tensor = preprocess(img)
                plt.imshow(img_tensor)
                plt.axis("off")
                plt.show()

apply_crop()
