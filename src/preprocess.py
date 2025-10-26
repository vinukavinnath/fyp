
import numpy as np
from pathlib import Path
from skimage import io, color, filters, morphology, measure, exposure, util
from skimage.segmentation import clear_border
from skimage.transform import resize

def _to_rgb(img):
    if img.ndim == 2:
        img = color.gray2rgb(img)
    elif img.ndim == 3 and img.shape[2] > 3:
        img = img[:,:,:3]
    return img

def segment_egg(img):
    """Return a boolean mask of the egg via simple brightness thresholding + cleanup.
    Works best when egg is brighter than background (common in lab setups).
    """
    img = _to_rgb(img)
    gray = color.rgb2gray(img)
    blur = filters.gaussian(gray, sigma=1.0)
    t = filters.threshold_otsu(blur)
    mask = blur > t  # egg tends to be brighter
    # if inverted, flip
    if mask.mean() < 0.5:
        mask = ~mask
    # cleanup & keep largest component
    mask = morphology.remove_small_objects(mask, min_size=500)
    mask = morphology.remove_small_holes(mask, area_threshold=500)
    mask = clear_border(mask)
    lab = measure.label(mask)
    if lab.max() > 0:
        # keep largest CC
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        keep = counts.argmax()
        mask = lab == keep
    return mask

def suppress_marks(img, mask):
    """Reduce impact of highly saturated pen marks on the shell by median replacement.
    We detect top ~3% saturation inside the mask and median-fill those pixels.
    """
    hsv = color.rgb2hsv(img)
    sat = hsv[...,1]
    if mask.sum() == 0:
        return img
    thresh = np.percentile(sat[mask], 97)
    pen = (sat > thresh) & mask
    if not pen.any():
        return img
    out = img.copy()
    for c in range(3):
        med = np.median(out[...,c][mask])
        ch = out[...,c]
        ch[pen] = med
        out[...,c] = ch
    return out

def preprocess_image(path, out_size=(224,224), mask_background=True, 
                     save_mask_path=None, save_preprocessed_path=None):
    """Load RGB image, segment egg, optionally mask background+marks, and resize.
    Returns (img_resized_uint8, mask_resized_bool).
    """
    path = Path(path)
    img = io.imread(str(path))
    img = _to_rgb(img)
    egg_mask = segment_egg(img) if mask_background else np.ones(img.shape[:2], dtype=bool)
    img_proc = img.copy()
    if mask_background:
        # zero-out background
        for c in range(3):
            ch = img_proc[...,c]
            ch[~egg_mask] = 0
            img_proc[...,c] = ch
        img_proc = suppress_marks(img_proc, egg_mask)
    # resize
    img_rs = resize(img_proc, out_size, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    mask_rs = resize(egg_mask.astype(float), out_size, preserve_range=True, anti_aliasing=False) > 0.5

    if save_mask_path is not None:
        Path(save_mask_path).parent.mkdir(parents=True, exist_ok=True)
        io.imsave(str(save_mask_path), util.img_as_ubyte(mask_rs))
    if save_preprocessed_path is not None:
        Path(save_preprocessed_path).parent.mkdir(parents=True, exist_ok=True)
        io.imsave(str(save_preprocessed_path), img_rs)

    return img_rs, mask_rs
