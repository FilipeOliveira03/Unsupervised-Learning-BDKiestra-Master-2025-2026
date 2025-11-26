import torch


def extract_features_dino(datasets, device, dino_model):
    image_names = []
    features_extracted = []

    # 1. Prepare the model
    dino_model.to(device)
    dino_model.eval()

    with torch.no_grad():
        for dataloader, batch_image_names in datasets:
            name_idx = 0

            for imgs_batch in dataloader:
                # Assuming your dataloader returns [images, labels] or similar
                # and imgs_batch[0] contains the image tensors
                imgs_all = imgs_batch[0]

                # Iterate through single images in the batch
                # (kept your logic to ensure name alignment)
                for single_img in imgs_all:

                    # Prepare image for model
                    single_img = single_img.to(device)

                    # Add batch dimension: (C, H, W) -> (1, C, H, W)
                    if single_img.dim() == 3:
                        single_img = single_img.unsqueeze(0)

                    # Track the name
                    if name_idx < len(batch_image_names):
                        img_name = batch_image_names[name_idx]
                        image_names.append(img_name)
                        name_idx += 1

                    # 2. Pass through DINO
                    # The model output is the feature vector directly
                    outputs = dino_model(single_img)

                    # 3. Store result
                    # .cpu() brings it to RAM
                    # .flatten() ensures it's a 1D vector (size 384)
                    features_extracted.append(outputs.cpu().flatten())

    features_tensor = torch.stack(features_extracted)

    print(f"Total images: {len(image_names)}")
    print(f"Feature matrix shape: {features_tensor.shape}")

    return image_names, features_tensor