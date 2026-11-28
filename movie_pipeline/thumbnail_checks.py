"""Local photo/composition checks. These are heuristics, not identity or CTR guarantees."""
from __future__ import annotations
import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps


def normalize_photo(image):
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"))
        if float(np.mean(alpha < 250)) > .01:
            return None  # transparent artwork is not a verified photographic still
        base = Image.new("RGBA", rgba.size, (16,17,22,255))
        image = Image.alpha_composite(base,rgba)
    return image.convert("RGB")


def blank_patch_fraction(image):
    """Large, flat bright rectangles are poor thumbnail focal areas, even if valid source art."""
    rgb = np.asarray(image.convert("RGB").resize((320,180)),dtype=np.uint8)
    near_white = ((rgb.min(axis=2) > 242) & (rgb.max(axis=2)-rgb.min(axis=2) < 8)).astype("uint8")
    count, labels, stats, centers = cv2.connectedComponentsWithStats(near_white,8)
    largest = 0.0
    for x,y,w,h,area in stats[1:]:
        fraction = float(area)/near_white.size
        fill = area/max(1,w*h)
        touches_edge = x <= 1 or y <= 1 or x+w >= near_white.shape[1]-1 or y+h >= near_white.shape[0]-1
        if touches_edge and fraction >= .04 and fill > .93 and w > 20 and h > 12:
            largest = max(largest,fraction)
    return largest


def group_safe_crop(candidate, width, height, fallback):
    """Protect substantial faces; use a soft photographic surround when a wide crop cannot fit."""
    from .thumbnail_studio import detect_faces
    image = candidate.image.convert("RGB")
    cache_key=(id(candidate.image),candidate.face)
    cached=getattr(candidate,"_safe_crop_faces",None)
    if cached is not None and cached[0]==cache_key:
        boxes=cached[1]
    else:
        try:
            boxes = detect_faces(np.asarray(image))
        except (ValueError, RuntimeError, cv2.error):
            boxes = []
        candidate._safe_crop_faces=(cache_key,boxes)
    if candidate.face is not None:
        boxes = [candidate.face,*boxes]
    distinct=[]
    for box in boxes:
        x,y,w,h=box
        duplicate=False
        for ax,ay,aw,ah in distinct:
            intersection=max(0,min(x+w,ax+aw)-max(x,ax))*max(0,min(y+h,ay+ah)-max(y,ay))
            if intersection/max(1,w*h+aw*ah-intersection)>.5:
                duplicate=True
                break
        if not duplicate:
            distinct.append(box)
    boxes=distinct
    largest = max((w*h for x,y,w,h in boxes),default=0)
    boxes = [(x,y,w,h) for x,y,w,h in boxes if w*h >= largest*.18 and h >= image.height*.08]
    if len(boxes) < 2:
        return fallback()
    x0 = max(0,min(x for x,y,w,h in boxes)-image.width*.025)
    y0 = max(0,min(y for x,y,w,h in boxes)-image.height*.04)
    x1 = min(image.width,max(x+w for x,y,w,h in boxes)+image.width*.025)
    y1 = min(image.height,max(y+h for x,y,w,h in boxes)+image.height*.04)
    crop_w = max(x1-x0,(y1-y0)*width/height)
    crop_h = crop_w*height/width
    if crop_w <= image.width and crop_h <= image.height:
        left = min(max(0,(x0+x1-crop_w)/2),image.width-crop_w)
        top = min(max(0,(y0+y1-crop_h)/2),image.height-crop_h)
        return image.crop((round(left),round(top),round(left+crop_w),round(top+crop_h))).resize((width,height),Image.Resampling.LANCZOS)
    # No crop can fit all faces: retain the photograph rather than cutting half a head.
    canvas = ImageOps.fit(image,(width,height)).filter(ImageFilter.GaussianBlur(22))
    contained = ImageOps.contain(image,(width,height),Image.Resampling.LANCZOS)
    canvas.paste(contained,((width-contained.width)//2,(height-contained.height)//2))
    return canvas
