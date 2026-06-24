"""
feature_extraction.py
----------------------
Computer vision feature extraction utilities for geometric shape classification.

Three extraction strategies:
    1. HOG  — Histogram of Oriented Gradients (edge/gradient structure)
    2. ORB  — Oriented FAST + Rotated BRIEF keypoint descriptors
    3. Contour-based — area, perimeter, solidity, aspect ratio, circularity

Usage:
    from feature_extraction import extract_hog_features, extract_orb_features
    from feature_extraction import extract_contour_features, extract_combined_features
"""

import cv2
import numpy as np
from skimage.feature import hog


# ── HOG Features ──────────────────────────────────────────────────────────────

def extract_hog_features(image: np.ndarray,
                          pixels_per_cell: tuple = (8, 8),
                          cells_per_block: tuple = (2, 2)) -> np.ndarray:
    """
    Extract HOG (Histogram of Oriented Gradients) features from an image.

    HOG captures the distribution of local gradient directions, making it
    robust to colour variation and illumination changes — well-suited for
    shape classification.

    Args:
        image: BGR image (H x W x 3) as returned by cv2.imread
        pixels_per_cell: Size of each cell for gradient histogram (default 8x8)
        cells_per_block: Number of cells per normalisation block (default 2x2)

    Returns:
        1D numpy array of HOG feature values
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features = hog(
        gray,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm='L2-Hys'
    )
    return features


# ── ORB Features ──────────────────────────────────────────────────────────────

def extract_orb_features(image: np.ndarray,
                          n_keypoints: int = 500,
                          descriptor_size: int = 32) -> np.ndarray:
    """
    Extract ORB (Oriented FAST + Rotated BRIEF) keypoint descriptors.

    ORB detects keypoints and computes binary descriptors that are invariant
    to rotation and scale. Descriptors are aggregated into a fixed-length
    feature vector by mean-pooling (or zero-padded if fewer keypoints found).

    Args:
        image: BGR image as returned by cv2.imread
        n_keypoints: Maximum number of keypoints to detect
        descriptor_size: Size of each descriptor in bytes (default 32 for ORB)

    Returns:
        1D numpy array of length n_keypoints * descriptor_size
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=n_keypoints)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    feature_size = n_keypoints * descriptor_size

    if descriptors is None or len(descriptors) == 0:
        return np.zeros(feature_size, dtype=np.float32)

    # Flatten and pad/truncate to fixed size
    flat = descriptors.flatten().astype(np.float32)
    if len(flat) >= feature_size:
        return flat[:feature_size]
    else:
        padded = np.zeros(feature_size, dtype=np.float32)
        padded[:len(flat)] = flat
        return padded


# ── Combined HOG + ORB Features ───────────────────────────────────────────────

def extract_combined_features(image: np.ndarray) -> np.ndarray:
    """
    Concatenate HOG and ORB features into a single feature vector.

    This combined representation captures both structural gradient information
    (HOG) and local keypoint patterns (ORB), generally outperforming either
    alone on varied image datasets.

    Args:
        image: BGR image as returned by cv2.imread

    Returns:
        Concatenated HOG + ORB feature vector (1D numpy array)
    """
    hog_feat = extract_hog_features(image)
    orb_feat = extract_orb_features(image)
    return np.concatenate([hog_feat, orb_feat])


# ── Contour-based Features ────────────────────────────────────────────────────

def rgb2binary(image: np.ndarray) -> np.ndarray:
    """
    Convert RGB image to binary mask using Otsu's thresholding.

    Args:
        image: RGB image (H x W x 3)

    Returns:
        Binary image (H x W), uint8
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
    return binary


def find_best_contour(image: np.ndarray):
    """
    Find the largest contour in an image (assumed to be the shape of interest).

    Args:
        image: RGB image (H x W x 3)

    Returns:
        Best contour as numpy array, or None if no contour found
    """
    binary = rgb2binary(image)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def extract_contour_features(image: np.ndarray) -> np.ndarray:
    """
    Extract geometric features from the largest contour in the image.

    Features extracted:
        - area:        Contour area (pixels²)
        - perimeter:   Contour arc length
        - solidity:    area / convex hull area (1.0 for convex shapes)
        - aspect_ratio: bounding box width / height
        - circularity: 4π·area / perimeter² (1.0 for perfect circle)

    These 5 features are surprisingly discriminative:
    - Circle:   circularity ≈ 1.0, solidity ≈ 1.0
    - Triangle: circularity < 0.7, solidity ≈ 1.0
    - Star:     circularity << 1, solidity << 1

    Args:
        image: RGB image (H x W x 3)

    Returns:
        Numpy array of 5 geometric features, or zeros if no contour found
    """
    contour = find_best_contour(image)
    if contour is None:
        return np.zeros(5, dtype=np.float32)

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=True)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    x, y, w, h = cv2.boundingRect(contour)

    solidity = area / hull_area if hull_area > 0 else 0.0
    aspect_ratio = w / h if h > 0 else 0.0
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

    return np.array([area, perimeter, solidity, aspect_ratio, circularity],
                    dtype=np.float32)


# ── Batch feature extraction ──────────────────────────────────────────────────

def extract_features_from_paths(image_paths: list,
                                 img_size: int = 60,
                                 method: str = 'combined') -> np.ndarray:
    """
    Extract features from a list of image file paths.

    Args:
        image_paths: List of paths to image files
        img_size:    Resize all images to (img_size x img_size) before extraction
        method:      One of 'hog', 'orb', 'combined', 'contour'

    Returns:
        Feature matrix of shape (n_images, n_features)
    """
    extractors = {
        'hog':      extract_hog_features,
        'orb':      extract_orb_features,
        'combined': extract_combined_features,
        'contour':  extract_contour_features,
    }
    if method not in extractors:
        raise ValueError(f"method must be one of {list(extractors.keys())}")

    extractor = extractors[method]
    features = []

    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            print(f"Warning: could not read {path}, skipping.")
            continue
        img = cv2.resize(img, (img_size, img_size))
        features.append(extractor(img))

    return np.array(features)
