import torch
from transformers import CLIPProcessor, CLIPModel


device = "cuda" if torch.cuda.is_available() else "cpu"


clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(device)


clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)


def extract_features(text, image):

    inputs = clip_processor(
        text=[text],
        images=image,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77
    ).to(device)

    with torch.no_grad():

        outputs = clip_model(**inputs)

    image_features = outputs.image_embeds
    text_features = outputs.text_embeds

    features = torch.cat(
        (image_features, text_features),
        dim=1
    )

    return features