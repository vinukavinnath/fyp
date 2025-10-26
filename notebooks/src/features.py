
import numpy as np
from pathlib import Path
from skimage import io, color, feature, measure, filters, util
from skimage.feature import graycomatrix, graycoprops, canny

def _ensure_gray_uint8(img):
    if img.ndim == 3:
        gray = color.rgb2gray(img)
    else:
        gray = img.astype(float)
        vmin, vmax = gray.min(), gray.max()
        if vmax > 1.0:
            gray = gray / 255.0
        return (gray*255).astype(np.uint8)
    return (gray*255).astype(np.uint8)

def _crop_to_mask(img, mask):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return img, mask
    y0,y1 = ys.min(), ys.max()
    x0,x1 = xs.min(), xs.max()
    return img[y0:y1+1, x0:x1+1], mask[y0:y1+1, x0:x1+1]

def shape_features(mask):
    props = measure.regionprops(mask.astype(np.uint8))
    if not props:
        return dict(area=np.nan, perimeter=np.nan, major_axis=np.nan, minor_axis=np.nan,
                    aspect_ratio=np.nan, shape_index=np.nan, roundness=np.nan,
                    eccentricity=np.nan, circularity=np.nan)
    p = props[0]
    area = float(p.area)
    perimeter = float(measure.perimeter(mask))
    major = float(p.major_axis_length) if p.major_axis_length is not None else np.nan
    minor = float(p.minor_axis_length) if p.minor_axis_length is not None else np.nan
    aspect = (major / minor) if (minor and minor>0) else np.nan
    # Egg literature: shape index = (shorter axis / longer axis)*100
    shape_index = (minor / major * 100.0) if (major and major>0) else np.nan
    # Roundness (ellipse-based): 4*area / (pi*major^2) ; equals (minor/major)^2
    roundness = (4.0*area)/(np.pi*major*major) if (major and major>0) else np.nan
    ecc = float(p.eccentricity)
    circularity = (4.0*np.pi*area)/(perimeter*perimeter) if (perimeter and perimeter>0) else np.nan
    return dict(area=area, perimeter=perimeter, major_axis=major, minor_axis=minor,
                aspect_ratio=aspect, shape_index=shape_index, roundness=roundness,
                eccentricity=ecc, circularity=circularity)

def hu_moments(mask):
    m = measure.moments_hu(mask.astype(float))
    # log transform for stability
    m = np.sign(m) * np.log10(np.abs(m) + 1e-12)
    return {f'hu_{i+1}': float(m[i]) for i in range(4)}  # first 4

def glcm_stats(gray, mask):
    gray = _ensure_gray_uint8(gray)
    crop, crop_mask = _crop_to_mask(gray, mask)
    # zero out background for texture computation
    g = crop.copy()
    g[~crop_mask] = 0
    # quantize to reduce levels
    levels = 32
    gq = (g / (256/levels)).astype(np.uint8)
    distances = [1, 2, 4]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    gcm = graycomatrix(gq, distances=distances, angles=angles, levels=levels, symmetric=True, normed=True)
    out = {}
    for prop in ['contrast','homogeneity','energy','correlation']:
        vals = graycoprops(gcm, prop)
        out[f'glcm_{prop}'] = float(np.mean(vals))
    return out

def edge_density(gray, mask):
    gray = _ensure_gray_uint8(gray)
    edges = canny(gray, sigma=1.0)
    if mask is not None:
        area = float(mask.sum())
        if area == 0:
            return dict(edge_density=np.nan)
        return dict(edge_density=float((edges & mask).sum())/area)
    else:
        return dict(edge_density=float(edges.sum())/float(gray.size))

def extract_features(img, mask):
    gray = _ensure_gray_uint8(img)
    feats = {}
    feats.update(shape_features(mask))
    feats.update(hu_moments(mask))
    feats.update(glcm_stats(gray, mask))
    feats.update(edge_density(gray, mask))
    return feats

def extract_from_paths(preprocessed_path, mask_path, use_mask=True):
    img = io.imread(str(preprocessed_path))
    if img.ndim == 2:
        img = color.gray2rgb(img)
    mask = io.imread(str(mask_path)) > 0 if (mask_path is not None and Path(mask_path).exists()) else None
    if not use_mask or mask is None:
        mask = np.ones(img.shape[:2], dtype=bool)
    return extract_features(img, mask)
