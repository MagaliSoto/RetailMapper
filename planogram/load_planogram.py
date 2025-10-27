import os
import json
import pandas as pd

def load_planogram(path):
    """
    Load a planogram from an Excel file and convert it to a list of dicts.
    Expected columns: ['EAN', 'Producto', 'Shelf', 'Row']
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Planogram file not found: {path}")

    df = pd.read_excel(path)

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()

    required_cols = {"ean", "producto", "shelf", "row"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Excel must contain columns: {required_cols}")

    # Rename to consistent naming
    df = df.rename(columns={
        "ean": "ean",
        "producto": "label",
        "shelf": "row",
        "row": "col"
    })

    # Convert to list of dicts
    planogram = df.to_dict(orient="records")

    # Save to JSON next to Excel
    json_path = os.path.splitext(path)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(planogram, f, indent=4, ensure_ascii=False)

    print(f"✅ Planogram loaded and saved as JSON: {json_path}")
    return planogram
