import os
import json

def save_products_to_json(products, filename, output_folder):
    """
    Save product detections (with row, col, subrow) to a JSON file.
    Each product gets a unique ID.
    """
    os.makedirs(output_folder, exist_ok=True)

    data = []
    for idx, p in enumerate(products, start=1):
        data.append({
            "id": idx,
            "label": p.get("label", "product"),
            "row": p.get("row", None),
            "col": p.get("col", None),
            "subrow": p.get("subrow", None)
        })

    json_filename = os.path.splitext(filename)[0] + ".json"
    json_path = os.path.join(output_folder, json_filename)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"JSON saved: {json_path}")
