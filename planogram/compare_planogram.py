import os, json, requests
from collections import defaultdict
from serpapi import GoogleSearch
from utils.clip_utils import compare_images_clip, compute_clip_embedding


def compare_planogram_json(planogram, detections, output_path, output_product_path):
    """
    Compare the expected planogram against the detected products using CLIP similarity.
    Generates a structured JSON report including matches, unexpected products, 
    misplaced items, and missing items.
    """

    json_data = []

    # Collect all detected product IDs
    all_ids = {
        int(f.split("_")[1].split(".")[0])
        for f in os.listdir(output_product_path)
        if f.startswith("product_") and f.endswith(".jpg")
    }

    # Precompute CLIP embeddings for detected products
    product_embeddings = {}
    for filename in os.listdir(output_product_path):
        if filename.startswith("product_") and filename.endswith(".jpg"):
            try:
                id_num = int(filename.split("_")[1].split(".")[0])
                path = os.path.join(output_product_path, filename)
                embedding = compute_clip_embedding(path)
                if embedding is not None:
                    product_embeddings[id_num] = embedding
            except ValueError:
                print(f"Invalid filename: {filename}")

    # Compare each EAN in the planogram
    id_to_ean_scores = defaultdict(list)  # {id_num: [(ean, similarity), ...]}
    dict_threshold = []  # Store thresholds per EAN

    for item in planogram:
        ean = item.get("ean")
        label = item.get("label", "")

        ref_img = fetch_image_serpapi(ean)
        if not ref_img:
            json_data.append({
                "ean": ean,
                "label": label,
                "status": "no_reference_image"
            })
            continue

        # Compare detected products with the reference image
        sim_scores, threshold = compare_images_clip(
            product_embeddings, ref_img, label, return_scores=True, logs=False
        )

        for id_num, sim_score in sim_scores.items():
            id_to_ean_scores[id_num].append((ean, sim_score))

        threshold_info = {
            "ean": ean,
            "similarity_threshold": threshold
        }
        dict_threshold.append(threshold_info)

    # Assign each detected product to the EAN with the highest similarity
    matches_by_ean = defaultdict(list)
    for id_num, scores in id_to_ean_scores.items():
        best_ean, best_score = max(scores, key=lambda x: x[1])

        threshold_entry = next(
            (t for t in dict_threshold if t.get("ean") == best_ean and "similarity_threshold" in t),
            None
        )
        threshold = threshold_entry.get("similarity_threshold") if threshold_entry else 0.0

        # Keep only matches above the similarity threshold
        if best_score >= threshold:
            matches_by_ean[best_ean].append(id_num)

    # Identify unexpected detections
    matched_ids = {i for ids in matches_by_ean.values() for i in ids}
    unmatched_ids = sorted(all_ids - matched_ids)
    if unmatched_ids:
        json_data.append({
            "ean": None,
            "label": None,
            "ids": unmatched_ids,
            "status": "unexpected"
        })

    # Evaluate matches and spatial placement
    for ean, ids in matches_by_ean.items():
        item = next((p for p in planogram if p.get("ean") == ean), None)
        if not item:
            continue

        row_ean = item.get("row")
        shelf_ean = item.get("shelf")

        matched_ids_list = []
        misplaced_ids = []

        for id_num in ids:
            det = next((d for d in detections if str(d.get("id")) == str(id_num)), None)
            if not det:
                continue

            row_product = det.get("row")
            shelf_product = det.get("shelf")

            if row_product == row_ean and shelf_product == shelf_ean:
                matched_ids_list.append(id_num)
            else:
                misplaced_ids.append(id_num)

        if matched_ids_list:
            json_data.append({
                "ean": ean,
                "label": item.get("label", ""),
                "ids": sorted(matched_ids_list),
                "status": "match"
            })

        if misplaced_ids:
            json_data.append({
                "ean": ean,
                "label": f"{item.get('label', '')} 2",
                "ids": sorted(misplaced_ids),
                "status": "different_placement"
            })

    # Add products not found in detections
    for item in planogram:
        ean = item.get("ean")
        if ean not in matches_by_ean:
            json_data.append({
                "ean": ean,
                "label": item.get("label", ""),
                "ids": [],
                "status": "not_found"
            })

    # Save final report
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=4, ensure_ascii=False)

    print(f"CLIP comparison report saved: {output_path}")


def fetch_image_serpapi(ean):
    """
    Fetch a reference image for a given EAN using SerpAPI.
    Downloads and caches the image locally to reduce repeated API requests.
    """
    CACHE_DIR = "images_cache"
    os.makedirs(CACHE_DIR, exist_ok=True)
    image_path = os.path.join(CACHE_DIR, f"{ean}.jpg")

    # Use cached image if available
    if os.path.exists(image_path):
        try:
            with open(image_path, "rb") as f:
                return f.read()
        except Exception as e:
            print(f"Error reading cached image {ean}: {e}")

    # Fetch image from SerpAPI
    try:
        params = {
            "engine": "google_images",
            "q": f"{ean} product photo",
            "api_key": os.getenv("API_KEY_GOOGLE_SEARCH")
        }

        search = GoogleSearch(params)
        results = search.get_dict()
        images = results.get("images_results", [])

        if not images:
            print(f"No images found for {ean}")
            return None

        image_url = images[0].get("original") or images[0].get("thumbnail")
        if not image_url:
            print(f"Invalid image URL for {ean}")
            return None

        resp = requests.get(image_url, timeout=10)
        if resp.status_code == 200:
            with open(image_path, "wb") as f:
                f.write(resp.content)
            return resp.content

        print(f"Download failed ({resp.status_code}) for {ean}")

    except Exception as e:
        print(f"SerpAPI error for {ean}: {e}")

    return None
