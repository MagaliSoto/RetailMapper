import os, json, shutil
from detectors.shelf_detector import ShelfDetector
from detectors.product_detector import ProductDetector
from localization.assign_row import assign_rows
from localization.assign_column import assign_columns
from localization.assign_subrow import assign_subrows
from utils.io_utils import load_images, save_image
from utils.draw import draw_shelves, draw_products
from utils.json_utils import save_products_to_json
from utils.hf_utils import download_model
from planogram.load_planogram import load_planogram
from planogram.compare_planogram import compare_planogram_json
from config import *

def main():
    # --- Load or create planogram ---
    planogram_xlsx = "planograma Puerto Madero.xlsx"
    planogram_json = os.path.splitext(planogram_xlsx)[0] + ".json"

    if os.path.exists(planogram_json):
        print(f"📘 Loading existing planogram: {planogram_json}")
        with open(planogram_json, "r", encoding="utf-8") as f:
            planogram = json.load(f)
    elif os.path.exists(planogram_xlsx):
        print(f"📗 Converting Excel planogram to JSON: {planogram_xlsx}")
        planogram = load_planogram(planogram_xlsx)
    else:
        planogram = []
        print("⚠️ No planogram found. Skipping planogram-based comparison.")

    # --- Download or use local models ---
    shelf_model_path = download_model(
        repo_id="MagaliSoto/RetailMapper",
        filename="shelf-model.pt",
        local_path="models/shelf-model.pt"
    )
    product_model_path = download_model(
        repo_id="MagaliSoto/RetailMapper",
        filename="product-model.pt",
        local_path="models/product-model.pt"
    )

    # --- Load images ---
    images = load_images(INPUT_FOLDER)

    # --- Initialize detectors ---
    shelf_detector = ShelfDetector(shelf_model_path)
    product_detector = ProductDetector(1, product_model_path)

    for img_name, frame in images:
        try:
            shelves = shelf_detector.detect(frame)
            products = product_detector.detect(frame)

            # --- Product localization ---
            products = assign_rows(products, shelves, debug=DEBUG)
            products = assign_columns(products, debug=DEBUG)
            products = assign_subrows(products, debug=DEBUG)

            # --- Assign IDs ---
            for idx, p in enumerate(products, start=1):
                p["id"] = idx

            # --- Save detections ---
            save_products_to_json(products, img_name, OUTPUT_FOLDER)

            # --- Draw results ---
            frame = draw_shelves(frame, shelves)
            frame = draw_products(frame, products)
            save_image(frame, img_name, OUTPUT_FOLDER)

            # After saving products JSON
            comparison_output = os.path.join(OUTPUT_FOLDER, f"{os.path.splitext(img_name)[0]}_comparison.json")
            compare_planogram_json(planogram, products, comparison_output, OUTPUT_FOLDER_PRODUCT)

            # Clear output_products directory
            carpeta = OUTPUT_FOLDER_PRODUCT

            if os.path.exists(carpeta):
                shutil.rmtree(carpeta)
                print(f"La carpeta '{carpeta}' fue eliminada correctamente.")
            else:
                print(f"La carpeta '{carpeta}' no existe.")

        except Exception as e:
            print(f"⚠️ Error processing {img_name}: {e}")
            continue

    
if __name__ == "__main__":
    main()
