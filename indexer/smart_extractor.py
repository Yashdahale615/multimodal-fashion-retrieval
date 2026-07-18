"""
indexer/smart_extractor.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Accurate 3-Stage fashion metadata extractor

STAGE 1 — Person Detection + Clothing Colour
  • SSDLite-MobileNetV3 (13 MB, cached on D:) for person bbox
  • Skin-tone masking  → removes face/hand/leg skin pixels
  • Upper body (chest) and lower body (hip/leg) separated
  • KMeans on SKIN-MASKED body pixels → true cloth colour

STAGE 2 — Scene Classification
  • Background pixels (outside person bbox) analysed
  • HSV colour histograms → scene label

STAGE 3 — Vibe / Style
  • Rule-based from (colours + scene + brightness/saturation)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations
import warnings, logging, os, sys
warnings.filterwarnings("ignore")
logging.getLogger("torchvision").setLevel(logging.ERROR)

os.environ.setdefault("TORCH_HOME", "D:/torch_cache")
os.environ.setdefault("HF_HOME",    "D:/hf_cache")

import numpy as np
import cv2
from PIL import Image, ImageOps

# ─────────────────────────────────────────────────────────────────────────────
# Colour lookup table  (name, R, G, B)
# ─────────────────────────────────────────────────────────────────────────────
_COLOURS = [
    ("black",       10, 10, 10), ("white",      245,245,245),
    ("light grey", 200,200,200), ("grey",       128,128,128),
    ("dark grey",   64, 64, 64), ("charcoal",    54, 69, 79),
    ("red",        200, 30, 30), ("dark red",   139,  0,  0),
    ("pink",       255,105,180), ("light pink", 255,182,193),
    ("rose",       255,102,204), ("coral",      255,127, 80),
    ("orange",     255,140,  0), ("yellow",     255,220, 50),
    ("light yellow",255,255,153),("gold",       255,215,  0),
    ("green",       50,150, 50), ("dark green",   0,100,  0),
    ("olive",      128,128,  0), ("lime",       191,255,  0),
    ("mint",       152,255,152), ("teal",         0,128,128),
    ("cyan",         0,200,200), ("turquoise",   64,224,208),
    ("blue",        30, 80,200), ("navy",         0,  0,128),
    ("denim",       21, 96,189), ("light blue",  135,206,235),
    ("sky blue",    87,160,211), ("cobalt",      40, 62,200),
    ("purple",     128,  0,128), ("violet",     138, 43,226),
    ("lavender",   230,190,255), ("indigo",      75,  0,130),
    ("brown",      139, 69, 19), ("tan",        210,180,140),
    ("beige",      245,245,220), ("cream",      255,253,208),
    ("camel",      193,154,107), ("khaki",      195,176,145),
    ("rust",       183, 65, 14), ("maroon",     128,  0, 32),
    ("burgundy",   128,  0, 32), ("silver",     192,192,192),
    ("peach",      255,218,185), ("magenta",    255,  0,255),
    ("white",      245,245,245),
]
_C_ARR  = np.array([[r,g,b] for _,r,g,b in _COLOURS], dtype=np.float32)
_C_NAME = [n for n,*_ in _COLOURS]

def _rgb_to_name(r: float, g: float, b: float) -> str:
    d = np.sum((_C_ARR - np.array([r,g,b], dtype=np.float32))**2, axis=1)
    return _C_NAME[int(np.argmin(d))]


# ─────────────────────────────────────────────────────────────────────────────
# Skin-tone mask  (removes face/hand/neck pixels in YCbCr + HSV)
# ─────────────────────────────────────────────────────────────────────────────
def _skin_mask(arr_rgb: np.ndarray) -> np.ndarray:
    """Returns boolean mask: True where pixel IS skin → exclude from cloth."""
    ycbcr = cv2.cvtColor(arr_rgb.astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    y  = ycbcr[:,:,0].astype(float)
    cr = ycbcr[:,:,1].astype(float)
    cb = ycbcr[:,:,2].astype(float)
    skin = (
        (y  > 80) & (y  < 240) &
        (cr > 133) & (cr < 173) &
        (cb > 77)  & (cb < 127)
    )
    # Dilate slightly to remove skin-adjacent border
    kernel = np.ones((5,5), np.uint8)
    skin_d = cv2.dilate(skin.astype(np.uint8), kernel, iterations=1).astype(bool)
    return skin_d


# ─────────────────────────────────────────────────────────────────────────────
# Dominant colour (skin-masked KMeans)
# ─────────────────────────────────────────────────────────────────────────────
def _dominant_colours(region: np.ndarray, k: int = 3,
                      remove_skin: bool = True) -> list[str]:
    """
    region : (H, W, 3) uint8 RGB
    Returns list of colour names (most dominant first).
    """
    from sklearn.cluster import MiniBatchKMeans

    if remove_skin:
        skin = _skin_mask(region)
        pixels = region[~skin].astype(np.float32)
    else:
        pixels = region.reshape(-1, 3).astype(np.float32)

    # Remove near-white background
    bright = (pixels[:,0]>235)&(pixels[:,1]>235)&(pixels[:,2]>235)
    pixels = pixels[~bright]

    if len(pixels) < k:
        return [_rgb_to_name(*region.reshape(-1,3).astype(float).mean(0))]

    kk = min(k, len(pixels))
    km = MiniBatchKMeans(n_clusters=kk, n_init=5, random_state=42, max_iter=150)
    km.fit(pixels)
    counts = np.bincount(km.labels_, minlength=kk)
    order  = np.argsort(-counts)

    seen, out = set(), []
    for i in order:
        name = _rgb_to_name(*km.cluster_centers_[i])
        if name not in seen:
            seen.add(name); out.append(name)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Person detector (SSDLite-MobileNetV3, 13 MB, COCO class 1 = person)
# ─────────────────────────────────────────────────────────────────────────────
_detector = None

def _get_detector():
    global _detector
    if _detector is not None:
        return _detector
    import torch
    torch.hub.set_dir("D:/torch_cache")
    from torchvision.models.detection import (
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights,
    )
    w = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    m = ssdlite320_mobilenet_v3_large(weights=w)
    m.eval()
    _detector = m
    return _detector


def _detect_persons(arr: np.ndarray) -> list[tuple]:
    """(H,W,3) uint8 RGB → list of (x1,y1,x2,y2,score) for persons, score>0.55."""
    import torch, torchvision.transforms.functional as F
    model = _get_detector()
    t = F.to_tensor(arr)
    with torch.no_grad():
        pred = model([t])[0]
    boxes  = pred["boxes"].numpy()
    labels = pred["labels"].numpy()
    scores = pred["scores"].numpy()
    H, W   = arr.shape[:2]
    out = []
    for box, lbl, sc in zip(boxes, labels, scores):
        if lbl == 1 and sc > 0.55:
            x1,y1,x2,y2 = (max(0,int(box[0])), max(0,int(box[1])),
                            min(W,int(box[2])), min(H,int(box[3])))
            # Must be a reasonably sized person (at least 10% of image area)
            if (x2-x1)*(y2-y1) > 0.05 * W * H:
                out.append((x1,y1,x2,y2,float(sc)))
    out.sort(key=lambda x: -x[4])
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Scene classifier  (from background pixels, HSV analysis)
# ─────────────────────────────────────────────────────────────────────────────
def _classify_scene(bg: np.ndarray) -> tuple[str, str]:
    if len(bg) < 100:
        return "studio", "clean studio background"

    px8  = np.clip(bg, 0, 255).astype(np.uint8).reshape(-1,1,3)
    hsv  = cv2.cvtColor(px8, cv2.COLOR_RGB2HSV).reshape(-1,3).astype(float)
    h, s, v = hsv[:,0], hsv[:,1], hsv[:,2]

    mean_h = float(np.mean(h))
    mean_s = float(np.mean(s))
    mean_v = float(np.mean(v))

    r, g, b = bg[:,0].astype(float), bg[:,1].astype(float), bg[:,2].astype(float)
    sky_px    = ((b > r*1.2) & (b > g*1.0) & (b > 120) & (s > 40)).mean()
    green_px  = ((g > r*1.1) & (g > b*1.1) & (g > 60)).mean()
    white_px  = ((r>200)&(g>200)&(b>200)).mean()
    dark_px   = (v < 60).mean()
    warm_px   = ((r > 140) & (r > g*1.2) & (mean_h < 30)).mean()

    # Studio: very white / very neutral
    if white_px > 0.55 or mean_s < 25:
        return "studio", "studio or white background"

    # Outdoor sky
    if sky_px > 0.20:
        if green_px > 0.15:
            return "park", "outdoor park or garden"
        return "street", "outdoor urban street"

    # Green nature
    if green_px > 0.25:
        return "park", "outdoor park or natural setting"

    # Beach: bright + sandy tones
    if mean_v > 160 and mean_s > 50 and sky_px > 0.10:
        return "beach", "beach or coastal outdoor"

    # Dark / dim interior
    if dark_px > 0.40:
        return "indoor", "indoor low-light environment"

    # Warm / wood tones
    if warm_px > 0.15 and mean_s < 100:
        return "office", "indoor office or home setting"

    # High saturation colourful
    if mean_s > 150 and mean_v > 100:
        return "event", "vibrant indoor event or party"

    # Gym: usually grey/industrial background
    if 0.30 < white_px < 0.55 and mean_s < 60:
        return "gym", "indoor gym or sports facility"

    return "indoor", "indoor environment"


# ─────────────────────────────────────────────────────────────────────────────
# Vibe classifier
# ─────────────────────────────────────────────────────────────────────────────
_FORMAL_C  = {"black","navy","dark grey","charcoal","white","grey","silver","burgundy","maroon","dark blue"}
_CASUAL_C  = {"blue","denim","light blue","sky blue","white","beige","khaki","olive","tan","camel","cream"}
_SPORTY_C  = {"black","white","grey","red","blue","orange","yellow","lime","cyan","magenta","cobalt"}
_EARTH_C   = {"brown","tan","beige","khaki","olive","camel","rust","cream","green","dark green","moss"}
_VIBRANT_C = {"red","orange","yellow","pink","magenta","violet","lime","coral","turquoise","gold","rose"}
_PASTEL_C  = {"light pink","lavender","light blue","mint","peach","cream","light yellow","rose","lilac"}
_DARK_C    = {"black","dark grey","charcoal","navy","dark green","dark red","burgundy","maroon","indigo"}

def _classify_vibe(uc:str, lc:str, scene:str, bri:float, sat:float) -> tuple[str,str]:
    both = {uc.lower(), lc.lower()}

    if scene == "beach":
        return "beach casual", "relaxed beach or resort vibes"
    if scene == "gym":
        return "sporty", "athletic activewear look"
    if scene in ("street","outdoor") and both & _DARK_C:
        return "streetwear", "urban streetwear dark tones"
    if scene == "event":
        if both & _VIBRANT_C: return "party", "bold vibrant party look"
        return "evening", "stylish evening look"
    if scene in ("office","indoor") and both <= _FORMAL_C | _CASUAL_C:
        if both & _FORMAL_C: return "business formal", "polished professional office attire"
        return "smart casual", "business casual look"
    if scene == "park":
        if both & _EARTH_C: return "outdoorsy", "nature-inspired outdoor casual"
        return "casual", "outdoor casual"

    # Colour-based
    if both <= _FORMAL_C:
        return "formal", "clean formal or classic look"
    if both & _SPORTY_C and sat > 80:
        return "sporty", "athletic or activewear look"
    if both & _PASTEL_C:
        return "soft casual", "soft pastel casual style"
    if both & _VIBRANT_C and sat > 100:
        return "bold", "vibrant expressive bold style"
    if both & _EARTH_C:
        return "earthy casual", "warm earthy tones casual"
    if both & _DARK_C and bri < 90:
        return "dark aesthetic", "moody dark-toned aesthetic"
    if both & _CASUAL_C:
        return "casual", "everyday relaxed casual"
    return "casual", "everyday casual style"


# ─────────────────────────────────────────────────────────────────────────────
# SmartExtractor (main class)
# ─────────────────────────────────────────────────────────────────────────────
class SmartExtractor:
    def extract(self, img_path: str) -> dict:
        try:
            pil = Image.open(img_path).convert("RGB")
            pil = ImageOps.exif_transpose(pil)
            W, H = pil.size
            # Resize longest side to 512 for speed
            if max(W,H) > 512:
                scale = 512 / max(W,H)
                pil   = pil.resize((int(W*scale), int(H*scale)), Image.LANCZOS)
                W, H  = pil.size
            arr = np.array(pil, dtype=np.uint8)

            # ── Stage 1 ────────────────────────────────────────────────────
            persons = _detect_persons(arr)

            if persons:
                x1,y1,x2,y2,score = persons[0]
                # Clamp to image
                x1,y1 = max(0,x1), max(0,y1)
                x2,y2 = min(W,x2), min(H,y2)
                ph = y2 - y1
                pw = x2 - x1

                # Skip top 18% (head), use rest as body
                head_end   = y1 + int(ph * 0.18)
                # Upper garment zone: 18% – 55% of person height
                upper_y1   = head_end
                upper_y2   = y1 + int(ph * 0.55)
                # Lower garment zone: 55% – 100%
                lower_y1   = upper_y2
                lower_y2   = y2

                upper_crop = arr[upper_y1:upper_y2, x1:x2]
                lower_crop = arr[lower_y1:lower_y2, x1:x2]

                upper_colors = _dominant_colours(upper_crop, k=4, remove_skin=True)
                lower_colors = _dominant_colours(lower_crop, k=4, remove_skin=True)
                upper_color  = upper_colors[0] if upper_colors else "unknown"
                lower_color  = lower_colors[0] if lower_colors else "unknown"

                # Full body (skip head) for dominant colours
                body_crop   = arr[head_end:y2, x1:x2]
                dom_colors  = _dominant_colours(body_crop, k=5, remove_skin=True)

                # Person stats for vibe
                px8  = body_crop.reshape(-1,1,3).astype(np.uint8)
                hsv_ = cv2.cvtColor(px8, cv2.COLOR_RGB2HSV).reshape(-1,3).astype(float)
                bri  = float(np.mean(hsv_[:,2]))
                sat  = float(np.mean(hsv_[:,1]))

                # ── Stage 2 background ─────────────────────────────────────
                bg_mask = np.ones((H,W), dtype=bool)
                bx1,by1 = max(0,x1-8), max(0,y1-8)
                bx2,by2 = min(W,x2+8), min(H,y2+8)
                bg_mask[by1:by2, bx1:bx2] = False
                bg_pix = arr[bg_mask].astype(np.float32)
                scene, scene_detail = _classify_scene(bg_pix)
                detected = True

            else:
                # No person: use full image halves
                upper_crop  = arr[:H//2, :, :]
                lower_crop  = arr[H//2:, :, :]
                upper_colors= _dominant_colours(upper_crop, k=3, remove_skin=False)
                lower_colors= _dominant_colours(lower_crop, k=3, remove_skin=False)
                upper_color  = upper_colors[0] if upper_colors else "unknown"
                lower_color  = lower_colors[0] if lower_colors else "unknown"
                dom_colors   = _dominant_colours(arr, k=5, remove_skin=False)
                scene, scene_detail = _classify_scene(arr.reshape(-1,3).astype(np.float32))
                px8 = arr.reshape(-1,1,3).astype(np.uint8)
                hsv_= cv2.cvtColor(px8,cv2.COLOR_RGB2HSV).reshape(-1,3).astype(float)
                bri = float(np.mean(hsv_[:,2]))
                sat = float(np.mean(hsv_[:,1]))
                detected = False

            # ── Stage 3 Vibe ───────────────────────────────────────────────
            vibe, vibe_desc = _classify_vibe(upper_color, lower_color, scene, bri, sat)

            desc = self._build_desc(upper_color, lower_color, scene, vibe_desc,
                                    dom_colors, detected)
            occ  = self._scene_to_occasion(scene, vibe)

            return {
                "upper_color":       upper_color,
                "upper_garment":     "top",
                "upper_colors":      upper_colors[:3],
                "lower_color":       lower_color,
                "lower_garment":     "bottom",
                "lower_colors":      lower_colors[:3],
                "dominant_colors":   dom_colors[:5],
                "scene":             scene,
                "scene_detail":      scene_detail,
                "vibe":              vibe,
                "vibe_description":  vibe_desc,
                "description":       desc,
                "person_detected":   detected,
                "person_brightness": round(bri, 1),
                "person_saturation": round(sat, 1),
                "occasion":          occ,
                "style":             vibe,
            }

        except Exception as e:
            return self._empty(str(e))

    @staticmethod
    def _build_desc(uc,lc,scene,vibe_desc,dom,detected):
        who   = "A person" if detected else "Subject"
        where = {"studio":"in a studio","beach":"at the beach","park":"in a park",
                 "street":"on the street","office":"in an office","indoor":"indoors",
                 "event":"at an event","outdoor":"outdoors","gym":"in a gym"
                 }.get(scene, f"in a {scene} setting")
        colors = ", ".join(dom[:3])
        return (f"{who} wearing {uc} top and {lc} bottom {where}. "
                f"{vibe_desc}. Colours: {colors}.")

    @staticmethod
    def _scene_to_occasion(scene, vibe):
        m = {"studio":"editorial","beach":"casual","park":"casual","street":"casual",
             "office":"business","indoor":"casual","event":"party","outdoor":"casual",
             "gym":"sportswear"}
        occ = m.get(scene, "casual")
        if "formal" in vibe or "business" in vibe: occ = "formal"
        if "party"  in vibe or "evening"  in vibe: occ = "party"
        if "sport"  in vibe or "athlet"   in vibe: occ = "sportswear"
        return occ

    @staticmethod
    def _empty(err=""):
        return {"upper_color":"unknown","upper_garment":"top","upper_colors":[],
                "lower_color":"unknown","lower_garment":"bottom","lower_colors":[],
                "dominant_colors":[],"scene":"unknown","scene_detail":"",
                "vibe":"casual","vibe_description":"everyday casual",
                "description":"Fashion image.","person_detected":False,
                "person_brightness":0.0,"person_saturation":0.0,
                "occasion":"casual","style":"casual","_error":err}
