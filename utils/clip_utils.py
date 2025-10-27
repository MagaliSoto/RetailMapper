import torch
import numpy as np
import logging
from PIL import Image
from io import BytesIO
from functools import lru_cache
import open_clip
import os

# Device and logging configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)

# Load CLIP model and preprocessing
clip_model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-H-14", pretrained="laion2b_s32b_b79k"
)
clip_model = clip_model.to(device)
clip_model.eval()


# --- Utility functions ---

def safe_normalize(x: torch.Tensor) -> torch.Tensor:
    # Normalize a tensor safely to avoid division by zero
    norm = x.norm(dim=-1, keepdim=True)
    return x / (norm + 1e-8)


def compute_clip_embedding(img_path: str) -> torch.Tensor | None:
    # Compute CLIP embedding from an image path
    try:
        image = Image.open(img_path).convert("RGB")
        image_tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = clip_model.encode_image(image_tensor)
        return safe_normalize(embedding)
    except Exception as e:
        logging.error(f"Failed to compute embedding for {img_path}: {e}")
        return None


def image_to_embedding(image_bytes: bytes) -> torch.Tensor | None:
    # Convert image bytes to a CLIP embedding
    if not image_bytes:
        return None
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img_tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = clip_model.encode_image(img_tensor)
        return safe_normalize(embedding)
    except Exception as e:
        logging.error(f"Failed to compute embedding from bytes: {e}")
        return None


@lru_cache(maxsize=64)
def cached_ref_embedding(image_hash: int) -> torch.Tensor | None:
    # Cache reference embeddings for efficiency
    return image_to_embedding(image_hash)


def compute_text_embedding(text: str) -> torch.Tensor | None:
    # Compute CLIP embedding for a text string
    try:
        text_tokens = open_clip.tokenize([text]).to(device)
        with torch.no_grad():
            text_embedding = clip_model.encode_text(text_tokens)
        return safe_normalize(text_embedding)
    except Exception as e:
        logging.error(f"Failed to encode text '{text}': {e}")
        return None


# --- Core similarity logic ---

def compute_similarities(ref_embedding: torch.Tensor, detected_embeddings: dict) -> dict:
    # Compute cosine similarities between a reference embedding and detected embeddings
    try:
        valid_ids, embed_list = [], []
        for id_num, emb in detected_embeddings.items():
            if emb is None:
                continue
            emb = emb.to(device)
            if emb.ndim == 1:
                emb = emb.unsqueeze(0)
            embed_list.append(safe_normalize(emb))
            valid_ids.append(id_num)

        if not embed_list:
            return {}

        embeds = torch.cat(embed_list, dim=0)

        if ref_embedding.ndim == 1:
            ref_embedding = ref_embedding.unsqueeze(0)

        sims = (ref_embedding @ embeds.T).squeeze(0).cpu().numpy()
        return {id_num: float(sim) for id_num, sim in zip(valid_ids, sims)}

    except Exception as e:
        logging.error(f"Failed to compute similarities: {e}")
        return {}


def determine_matches(
    similarities: dict, 
    label_ref: str = "", 
    method: str = "dynamic", 
    top_margin: float = 0.2, 
    tolerance: float = 0.02
) -> dict:
    # Determine which detected embeddings match the reference using a dynamic threshold
    if not similarities:
        return {}

    sims = np.array(list(similarities.values()))
    top_id, top_sim = max(similarities.items(), key=lambda x: x[1])
    std_val = sims.std()

    threshold = top_sim - top_margin if method == "fixed" else max(
        top_sim - std_val * 0.5,
        top_sim - top_margin
    )

    dynamic_tolerance = max(tolerance, top_sim * 0.025 + std_val * 0.25)
    threshold -= dynamic_tolerance

    logging.info(
        f"Threshold for '{label_ref}': {threshold:.3f} "
        f"(tol {dynamic_tolerance:.3f}, std {std_val:.3f})"
    )

    matches = {id_num: sim >= threshold for id_num, sim in similarities.items()}
    return matches


def compare_images_clip(
    detected_embeddings: dict,
    ref_image_bytes: bytes,
    label_ref: str = "",
    use_text: bool = False,
    return_scores: bool = False,
    logs: bool = True,
    method: str = "dynamic",
    top_margin: float = 0.2,
    tolerance: float = 0.03
) -> dict:
    # Compare a reference image against detected embeddings using CLIP
    ref_embedding = image_to_embedding(ref_image_bytes)
    if ref_embedding is None:
        logging.error("Reference embedding is None")
        return {}

    # Compute visual similarities
    sim_visual = compute_similarities(ref_embedding, detected_embeddings)

    # Optionally combine with text embedding
    if use_text and label_ref:
        text_emb = compute_text_embedding(label_ref)
        if text_emb is not None:
            sim_text = (ref_embedding @ text_emb.T).item()
            sim_visual = {k: 0.8 * v + 0.2 * sim_text for k, v in sim_visual.items()}

    if not sim_visual:
        print("No valid embeddings to compare.")
        return {}

    # Determine matches with adaptive threshold
    matches = determine_matches(
        sim_visual,
        label_ref=label_ref,
        method=method,
        top_margin=top_margin,
        tolerance=tolerance
    )

    # Compute final threshold used for display
    sims = np.array(list(sim_visual.values()))
    top_id, top_sim = max(sim_visual.items(), key=lambda x: x[1])
    std_val = sims.std()

    threshold_base = max(top_sim - std_val * 0.5, top_sim - top_margin)
    dynamic_tolerance = max(tolerance, top_sim * 0.025 + std_val * 0.25)
    threshold = threshold_base - dynamic_tolerance

    print(f"\n[Comparing label '{label_ref}']")
    print(f"Threshold used: {threshold:.3f}")
    print(f"(TopSim={top_sim:.3f}, Std={std_val:.3f}, Tol={dynamic_tolerance:.3f})\n")

    # Display ordered results
    if logs:
        print(f"{'ID':<6} | {'Label':<45} | {'Similarity':<10} | {'Match'}")
        print("-" * 80)
        for id_num, sim in sorted(sim_visual.items(), key=lambda x: x[1], reverse=True):
            match_mark = "✔️" if matches[id_num] else "❌"
            print(f"{id_num:<6} | {label_ref:<45} | {sim:<10.3f} | {match_mark}")

    # Return results
    if return_scores:
        return sim_visual, threshold
    else:
        return matches, threshold
