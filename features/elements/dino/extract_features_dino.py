import torch


def extract_features_dino(datasets, device, dino_model):
    image_names = []
    features_extracted = []

    dino_model.to(device)
    dino_model.eval()

    with torch.no_grad():
        for dataloader, batch_image_names in datasets:
            name_idx = 0

            for imgs_batch in dataloader:
                imgs_all = imgs_batch[0]

                for single_img in imgs_all:

                    single_img = single_img.to(device)

                    if single_img.dim() == 3:
                        single_img = single_img.unsqueeze(0)

                    if name_idx < len(batch_image_names):
                        img_name = batch_image_names[name_idx]
                        image_names.append(img_name)
                        name_idx += 1

                    outputs = dino_model(single_img)

                    features_extracted.append(outputs.cpu().flatten())

    features_tensor = torch.stack(features_extracted)

    print(f"Total images: {len(image_names)}")
    print(f"Feature matrix shape: {features_tensor.shape}")

    return image_names, features_tensor