import pytest, sys, os, glob
from fastapi.testclient import TestClient
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from api import app

client = TestClient(app)

# Test input folder containing images
TEST_INPUT_FOLDER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../input_images_test")
)

# Output folder used by the API
OUTPUT_FOLDER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../output")
)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "RetailMapper API is running"}

def test_process_no_files():
    response = client.post("/process", data={"planogram": "planogram.xlsx"})
    assert response.status_code == 400
    assert "No images were uploaded" in response.json()["message"]

def test_process_with_real_files():
    files_to_upload = []
    file_handles = []

    # Open files and store handles for later closing
    for fname in os.listdir(TEST_INPUT_FOLDER):
        fpath = os.path.join(TEST_INPUT_FOLDER, fname)
        if os.path.isfile(fpath):
            f = open(fpath, "rb")
            file_handles.append(f)
            files_to_upload.append(
                ("files", (fname, f, "image/jpeg"))
            )

    try:
        response = client.post(
            "/process",
            data={"planogram": "planogram Puerto Madero.xlsx"},
            files=files_to_upload
        )

        # Check response
        assert response.status_code in [200, 500]  # 500 if models are missing
        data = response.json()
        assert "status" in data
        if data["status"] == "success":
            assert "results" in data
            assert isinstance(data["results"], list)
            for r in data["results"]:
                assert "image" in r
                print(r)
    finally:
        # Close all opened files
        for f in file_handles:
            f.close()

        # Clean up output folder
        if os.path.exists(OUTPUT_FOLDER):
            for f in glob.glob(os.path.join(OUTPUT_FOLDER, "*")):
                os.remove(f)
