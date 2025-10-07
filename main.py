import os
from detectors.shelf_detector import ShelfDetector
from detectors.product_detector import ProductDetector
from localization.assign_row import assign_rows
from localization.assign_column import assign_columns
from localization.assign_subrow import assign_subrows
from utils.io_utils import load_images, save_image
from utils.draw import draw_shelves, draw_products
from utils.json_utils import save_products_to_json
from utils.hf_utils import download_model
from config import *

def main():
    # Download or use local models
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

    # Load images
    images = load_images(INPUT_FOLDER)

    # Initialize detectors
    shelf_detector = ShelfDetector(shelf_model_path)
    product_detector = ProductDetector(product_model_path)

    for img_name, frame in images:
        try:
            shelves = shelf_detector.detect(frame)
            products = product_detector.detect(frame)

            # Product localization
            products = assign_rows(products, shelves, debug=DEBUG)
            products = assign_columns(products, debug=DEBUG)
            products = assign_subrows(products, debug=DEBUG)

            # Assign IDs
            for idx, p in enumerate(products, start=1):
                p["id"] = idx

            # Save results
            save_products_to_json(products, img_name, OUTPUT_FOLDER)

            frame = draw_shelves(frame, shelves)
            frame = draw_products(frame, products)
            save_image(frame, img_name, OUTPUT_FOLDER)

        except Exception as e:
            print(f"⚠️ Error processing {img_name}: {e}")
            continue


if __name__ == "__main__":
    main()
