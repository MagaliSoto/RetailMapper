import os
import cv2

def load_images(input_folder):
    """
    Load all .jpg/.jpeg/.png images from the given folder.
    Returns a list of tuples: (filename, image)
    """
    images = []
    for filename in os.listdir(input_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(input_folder, filename)
            img = cv2.imread(path)
            if img is not None:
                images.append((filename, img))
    return images

def save_image(image, filename, output_folder):
    """
    Save an image to the output folder, creating it if necessary.
    """
    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, filename)
    cv2.imwrite(out_path, image)

def save_image_product(image, bbox, id_product, output_folder):
    """
    Save an image of a product to the output folder, creating it if necessary.
    """
    x, y, w, h = bbox
    cropped = image[y:y+h, x:x+w]
    filename = f"product_{id_product}.jpg"
    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, filename)
    cv2.imwrite(out_path, cropped)