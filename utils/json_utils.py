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
            "shelf": p.get("shelf", None),
            "row": p.get("row", None),
            "col": p.get("col", None),
            "subrow": p.get("subrow", None)
        })

    json_filename = os.path.splitext(filename)[0] + ".json"
    json_path = os.path.join(output_folder, json_filename)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"JSON saved: {json_path}")

def parse_json_to_list(json_data):
    """
    Convierte un JSON (lista de diccionarios) en una lista plana de diccionarios
    asegurando que cada elemento tenga todas las claves disponibles.

    Args:
        json_data (list[dict] o str): lista de diccionarios o ruta a un archivo JSON.

    Returns:
        list[dict]: lista de diccionarios lista para buscar por claves.
    """
    # Si json_data es un string, asumimos que es una ruta a archivo JSON
    if isinstance(json_data, str):
        with open(json_data, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json_data  # asumimos que ya es lista de diccionarios

    result_list = []
    for item in data:
        # Copiamos todas las claves existentes en cada diccionario
        result_list.append({k: v for k, v in item.items()})

    return result_list
