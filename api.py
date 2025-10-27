import os, json, shutil, uuid
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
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

app = FastAPI(title="RetailMapper API", version="1.0.0")


def run_pipeline(planogram_path_xlsx: str, input_folder: str):
    """
    Run the full detection + planogram comparison pipeline.
    """

    # Load or convert planogram
    planogram_json = os.path.splitext(planogram_path_xlsx)[0] + ".json"
    if os.path.exists(planogram_json):
        with open(planogram_json, "r", encoding="utf-8") as f:
            planogram = json.load(f)
    elif os.path.exists(planogram_path_xlsx):
        planogram = load_planogram(planogram_path_xlsx)
    else:
        planogram = []
        print("No planogram found. Skipping planogram-based comparison.")

    # Download or load models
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
    images = load_images(input_folder)

    # Initialize detectors
    shelf_detector = ShelfDetector(shelf_model_path)
    product_detector = ProductDetector(1, product_model_path)

    results = []

    for img_name, frame in images:
        try:
            # Detect shelves and products
            shelves = shelf_detector.detect(frame)
            products = product_detector.detect(frame)

            # Assign row/column/subrow
            products = assign_rows(products, shelves, debug=DEBUG)
            products = assign_columns(products, debug=DEBUG)
            products = assign_subrows(products, debug=DEBUG)

            # Assign IDs
            for idx, p in enumerate(products, start=1):
                p["id"] = idx

            # Save detections
            save_products_to_json(products, img_name, OUTPUT_FOLDER)

            # Draw and save visualization
            frame = draw_shelves(frame, shelves)
            frame = draw_products(frame, products)
            save_image(frame, img_name, OUTPUT_FOLDER)

            # Compare against planogram
            comparison_output = os.path.join(
                OUTPUT_FOLDER,
                f"{os.path.splitext(img_name)[0]}_comparison.json"
            )
            compare_planogram_json(planogram, products, comparison_output, OUTPUT_FOLDER_PRODUCT)

            # Remove temporary folder
            if os.path.exists(OUTPUT_FOLDER_PRODUCT):
                shutil.rmtree(OUTPUT_FOLDER_PRODUCT)

            # Add processed image info
            results.append({
                "image": img_name,
                "products_detected": len(products),
                "comparison_json": comparison_output
            })

        except Exception as e:
            print(f"Error processing {img_name}: {e}")
            results.append({
                "image": img_name,
                "error": str(e)
            })

    return results


@app.post("/process")
async def process_images(
    planogram: str = Form("planogram Puerto Madero.xlsx"),
    files: list[UploadFile] = None
):
    """
    Run the full shelf and product detection pipeline.
    Requires uploaded images. If no images are provided, returns an alert.
    Uses a unique temporary folder per request to avoid conflicts.
    """
    if not files or len(files) == 0:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "No images were uploaded. Please upload at least one image to process."}
        )

    # Create a unique temporary folder for this request
    temp_input_folder = os.path.join(INPUT_FOLDER, str(uuid.uuid4()))
    os.makedirs(temp_input_folder, exist_ok=True)

    for file in files:
        contents = await file.read()
        img_path = os.path.join(temp_input_folder, file.filename)
        with open(img_path, "wb") as f:
            f.write(contents)

    try:
        results = run_pipeline(planogram, temp_input_folder)
        return JSONResponse(content={"status": "success", "results": results})
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)}
        )
    finally:
        # Clean up the temporary folder
        if os.path.exists(temp_input_folder):
            shutil.rmtree(temp_input_folder)

@app.get("/")
def root():
    return {"message": "RetailMapper API is running"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8001, reload=True)
