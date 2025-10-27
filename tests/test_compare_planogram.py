import os, sys, json, pytest, tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from planogram.compare_planogram import compare_planogram_json

# Mock planogram
PLANOGRAM = [
    {"ean": 111, "label": "Product A", "shelf": 1, "row": 1},
    {"ean": 222, "label": "Product B", "shelf": 1, "row": 2},
]

# Mock detections
DETECTIONS = [
    {"id": 1, "shelf": 1, "row": 1},
    {"id": 2, "shelf": 1, "row": 2},
    {"id": 3, "shelf": 2, "row": 1},  # will simulate misplaced
]

@pytest.fixture
def temp_output_folder():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir

@pytest.fixture
def fake_product_images(temp_output_folder):
    # Create fake product images
    for i in range(1, 4):
        path = Path(temp_output_folder) / f"product_{i}.jpg"
        with open(path, "wb") as f:
            f.write(b"fake image content")
    return temp_output_folder

@patch("planogram.compare_planogram.compute_clip_embedding")
@patch("planogram.compare_planogram.fetch_image_serpapi")
@patch("planogram.compare_planogram.compare_images_clip")
def test_compare_planogram_json(mock_compare_clip, mock_fetch_image, mock_compute, fake_product_images, temp_output_folder):
    # Mock fetch_image_serpapi to always return bytes
    mock_fetch_image.return_value = b"fake image bytes"

    # Mock compute_clip_embedding to return fake embeddings
    mock_compute.side_effect = lambda path: [1.0, 2.0, 3.0]

    # Mock compare_images_clip to return simulated similarity scores and threshold
    def fake_compare(product_embeddings, ref_img, label, return_scores=True, logs=False):
        sim_scores = {1: 0.9, 2: 0.8, 3: 0.3}  # id 3 below threshold
        threshold = 0.5
        return sim_scores, threshold

    mock_compare_clip.side_effect = fake_compare

    # Output JSON path
    output_json = Path(temp_output_folder) / "report.json"

    # Run function
    compare_planogram_json(PLANOGRAM, DETECTIONS, str(output_json), fake_product_images)

    # Check output JSON exists
    assert output_json.exists()

    # Load and check structure
    with open(output_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Check each entry has required keys
    for entry in data:
        assert "ean" in entry
        assert "status" in entry
        # ids should be present for match/unexpected/different_placement
        if entry["status"] in ["match", "different_placement", "unexpected"]:
            assert "ids" in entry
