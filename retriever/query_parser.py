"""
retriever/query_parser.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Accurate natural-language → structured query dict.

Key fixes over original:
  • Pattern matching: "[colour] [garment]" pairs extracted precisely
  • Multi-colour handling: first mention → upper, second → lower
  • Compound colour names ("light blue", "dark red", "navy blue") handled
  • Garment-colour binding: "white shirt black pants" correctly assigns
    white→shirt, black→pants
  • Scene extracted from keywords AND context ("park bench", "beach")
  • Vibe/occasion from keywords
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations
import re
from typing import Any

from utils import get_logger
logger = get_logger("retriever.query_parser")

# ─────────────────────────────────────────────────────────────────────────────
# Vocabulary
# ─────────────────────────────────────────────────────────────────────────────

# Order: longer compound names FIRST (prevents "light" matching before "light blue")
_COLOURS = [
    "light pink","light blue","light grey","light green","light yellow",
    "dark blue","dark green","dark grey","dark red","dark brown",
    "sky blue","navy blue","royal blue","cobalt blue","electric blue",
    "bright yellow","bright red","bright green","bright orange","bright pink",
    "hot pink","baby pink","baby blue","mint green","forest green",
    "olive green","burnt orange","rose gold",
    "off white","off-white","cream white",
    # Single-word colours
    "black","white","grey","gray","red","pink","orange","yellow","green",
    "teal","cyan","blue","navy","purple","violet","lavender","brown","tan",
    "beige","cream","maroon","gold","silver","khaki","coral","turquoise",
    "indigo","lime","magenta","mint","peach","rust","burgundy","charcoal",
    "denim","camel","rose","nude","ivory","off-white","mustard","cobalt",
]

_UPPER_GARMENTS = [
    "raincoat","overcoat","trench coat","puffer jacket","parka","windbreaker",
    "blazer","suit jacket","tuxedo","dinner jacket",
    "jacket","coat","cardigan","sweater","hoodie","sweatshirt",
    "shirt","t-shirt","tshirt","blouse","top","polo","vest","tank top",
    "crop top","turtleneck","henley","button-down","tunic","camisole",
]
_LOWER_GARMENTS = [
    "sweatpants","trackpants","yoga pants","palazzo pants",
    "pants","trousers","jeans","shorts","skirt","leggings",
    "joggers","chinos","slacks","culottes","mini skirt","maxi skirt",
    "cargo pants","cargo","capris",
]
_FULL_BODY = [
    "dress","gown","jumpsuit","romper","overalls","suit","uniform","outfit",
]
_FOOTWEAR = [
    "stilettos","high heels","kitten heels",
    "boots","sneakers","sandals","heels","loafers","flats","oxfords",
    "pumps","wedges","moccasins","shoes",
]
_ACCESSORIES = [
    "sunglasses","handbag","backpack",
    "glasses","bag","hat","cap","belt","watch","necklace","bracelet",
    "scarf","gloves","wallet","tie","bowtie","suspenders",
]
_SCENES = {
    "office":"office","work":"office","workplace":"office","meeting":"office",
    "park":"park","garden":"park","nature":"park","grass":"park",
    "bench":"park","outdoor":"outdoor","outside":"outdoor",
    "beach":"beach","ocean":"beach","sea":"beach","sand":"beach","shore":"beach",
    "street":"street","city":"street","urban":"street","sidewalk":"street",
    "gym":"gym","workout":"gym","fitness":"gym","exercise":"gym","sport":"gym",
    "studio":"studio","photoshoot":"studio","runway":"studio",
    "restaurant":"indoor","cafe":"indoor","coffee":"indoor",
    "indoor":"indoor","inside":"indoor","home":"indoor","house":"indoor",
    "party":"event","club":"event","bar":"event","event":"event","gala":"event",
    "wedding":"event","ceremony":"event",
    "mountain":"outdoor","hiking":"outdoor","trail":"outdoor","forest":"park",
}
_OCCASIONS = {
    "formal":"formal","business":"business","professional":"business",
    "casual":"casual","everyday":"casual","relaxed":"casual",
    "party":"party","night out":"party","evening":"evening",
    "wedding":"formal","interview":"business",
    "sport":"sportswear","athletic":"sportswear","gym":"sportswear",
    "beach":"casual","summer":"casual","vacation":"casual",
}
_STYLES = {
    "streetwear":"streetwear","street style":"streetwear","urban":"streetwear",
    "minimalist":"minimalist","classic":"classic","preppy":"preppy",
    "bohemian":"bohemian","boho":"bohemian","vintage":"vintage",
    "athleisure":"athleisure","sporty":"athleisure",
    "elegant":"elegant","chic":"elegant","sophisticated":"elegant",
    "casual":"casual","laid-back":"casual",
    "formal":"formal","professional":"formal",
}


def _find_colour(text: str, start: int = 0) -> tuple[str | None, int, int]:
    """
    Find first colour name in text after position `start`.
    Returns (colour, start_pos, end_pos) or (None, -1, -1).
    Handles compound colours like "light blue", "dark grey".
    """
    tl = text.lower()
    for col in _COLOURS:          # already sorted longest-first
        pattern = r'\b' + re.escape(col) + r'\b'
        m = re.search(pattern, tl[start:])
        if m:
            abs_s = start + m.start()
            abs_e = start + m.end()
            return col, abs_s, abs_e
    return None, -1, -1


def _find_garment(text: str, start: int = 0, category: str = "all"
                  ) -> tuple[str | None, str | None, int, int]:
    """
    Find first garment mention in text after position `start`.
    Returns (garment_name, category, start_pos, end_pos).
    category: 'upper' | 'lower' | 'full' | 'all'
    """
    tl = text.lower()
    cats = {
        "upper": _UPPER_GARMENTS,
        "lower": _LOWER_GARMENTS,
        "full":  _FULL_BODY,
        "all":   _UPPER_GARMENTS + _LOWER_GARMENTS + _FULL_BODY,
    }
    for glist, cat_name in [
        (_UPPER_GARMENTS, "upper"),
        (_LOWER_GARMENTS, "lower"),
        (_FULL_BODY,       "full"),
    ]:
        if category not in ("all", cat_name):
            continue
        for g in sorted(glist, key=len, reverse=True):
            m = re.search(r'\b' + re.escape(g) + r'\b', tl[start:])
            if m:
                abs_s = start + m.start()
                abs_e = start + m.end()
                return g, cat_name, abs_s, abs_e
    return None, None, -1, -1


def _extract_colour_garment_pairs(text: str) -> list[dict]:
    """
    Extract all [colour] [garment] pairs from the query.
    e.g. "white shirt black pants" → [{uc:white, g:shirt, cat:upper},
                                       {uc:black, g:pants, cat:lower}]
    Also handles reversed "[garment] in [colour]".
    """
    tl  = text.lower()
    pairs = []
    pos   = 0

    while pos < len(tl):
        col, cs, ce = _find_colour(tl, pos)
        if col is None:
            break

        # Look for garment AFTER colour (within 25 chars)
        window = tl[ce:ce+25]
        gname, gcat, gs, ge = _find_garment(window, 0, "all")
        if gname:
            pairs.append({"color": col, "garment": gname, "cat": gcat,
                          "pos": cs})
            pos = ce + ge
        else:
            # No garment after colour — just record the colour
            pairs.append({"color": col, "garment": None, "cat": None, "pos": cs})
            pos = ce

    # Second pass: look for "garment in/of [colour]" pattern
    for glist, cat_name in [(_UPPER_GARMENTS,"upper"),(_LOWER_GARMENTS,"lower")]:
        for g in sorted(glist, key=len, reverse=True):
            m = re.search(r'\b' + re.escape(g) + r'\b', tl)
            if not m:
                continue
            # Look for colour BEFORE garment (within 15 chars) if not already found
            window_before = tl[max(0, m.start()-15): m.start()]
            col2, _, _ = _find_colour(window_before)
            if col2:
                # Check if this colour-garment pair is already captured
                already = any(p["garment"] == g for p in pairs)
                if not already:
                    pairs.append({"color": col2, "garment": g, "cat": cat_name,
                                  "pos": m.start()})

    # Sort by position in text
    pairs.sort(key=lambda x: x["pos"])
    return pairs


class QueryParser:
    """
    Parse natural-language fashion queries into structured dicts.
    VLM mode optional; regex mode is fast and accurate for fashion.
    """

    def __init__(self, vlm_parser=None, query_prompt: str = "", use_vlm: bool = False):
        self.vlm_parser  = vlm_parser
        self.query_prompt = query_prompt
        self.use_vlm = use_vlm and vlm_parser is not None

    def parse(self, query: str) -> dict[str, Any]:
        if self.use_vlm and self.vlm_parser:
            try:
                result = self.vlm_parser.parse_text_query(query, self.query_prompt)
                return self._augment(query, result)
            except Exception as e:
                logger.warning(f"VLM parse failed, falling back: {e}")
        logger.info(f"Parsing query with regex: '{query}'")
        return self._regex_parse(query)

    # ── Core regex parser ─────────────────────────────────────────────────────
    def _regex_parse(self, query: str) -> dict[str, Any]:
        tl = query.lower()

        # ── Extract colour-garment pairs ──────────────────────────────────
        pairs = _extract_colour_garment_pairs(tl)

        upper_color   = None
        upper_garment = None
        lower_color   = None
        lower_garment = None
        outerwear     = None
        footwear_str  = None
        accessories   = []
        all_colours   = []

        # Assign pairs to upper / lower
        upper_assigned = False
        lower_assigned = False

        for p in pairs:
            col   = p["color"]
            gname = p["garment"]
            cat   = p["cat"]

            if col and col not in all_colours:
                all_colours.append(col)

            if cat == "upper" and not upper_assigned:
                upper_color   = col
                upper_garment = gname
                # Check for outerwear
                if gname in ("raincoat","coat","jacket","blazer","windbreaker",
                             "parka","overcoat","cardigan","hoodie","sweatshirt"):
                    outerwear = f"{col} {gname}" if col else gname
                upper_assigned = True

            elif cat == "lower" and not lower_assigned:
                lower_color   = col
                lower_garment = gname
                lower_assigned = True

            elif cat == "full" and not upper_assigned:
                # Dress / jumpsuit → treat as upper
                upper_color   = col
                upper_garment = gname
                upper_assigned = True

            elif cat is None and col:
                # Colour without garment
                if not upper_assigned and not lower_assigned:
                    upper_color = col
                    upper_assigned = True
                elif upper_assigned and not lower_assigned:
                    lower_color = col
                    lower_assigned = True

        # If we got 2 colours but no garment assignments, assign first→upper, second→lower
        if all_colours and not upper_color:
            upper_color = all_colours[0]
        if len(all_colours) > 1 and not lower_color:
            lower_color = all_colours[1]

        # ── Scene ─────────────────────────────────────────────────────────
        scene = None
        for kw, sc in sorted(_SCENES.items(), key=lambda x: -len(x[0])):
            if kw in tl:
                scene = sc
                break

        # ── Occasion ──────────────────────────────────────────────────────
        occasion = None
        for kw, oc in sorted(_OCCASIONS.items(), key=lambda x: -len(x[0])):
            if kw in tl:
                occasion = oc
                break

        # ── Style / vibe ──────────────────────────────────────────────────
        style = None
        for kw, st in sorted(_STYLES.items(), key=lambda x: -len(x[0])):
            if kw in tl:
                style = st
                break

        # ── Footwear ──────────────────────────────────────────────────────
        for fw in sorted(_FOOTWEAR, key=len, reverse=True):
            if re.search(r'\b' + re.escape(fw) + r'\b', tl):
                footwear_str = fw
                break

        # ── Accessories ───────────────────────────────────────────────────
        for ac in sorted(_ACCESSORIES, key=len, reverse=True):
            if re.search(r'\b' + re.escape(ac) + r'\b', tl):
                # Get colour of accessory if mentioned
                m = re.search(r'\b' + re.escape(ac) + r'\b', tl)
                if m:
                    window = tl[max(0, m.start()-12): m.start()]
                    col2, _, _ = _find_colour(window)
                    acc_str = f"{col2} {ac}" if col2 else ac
                    accessories.append(acc_str)

        # ── Description (clean query) ──────────────────────────────────────
        dom_colors = list(dict.fromkeys(all_colours))[:3]  # deduplicated

        return {
            "upper_garment":       upper_garment,
            "upper_color":         upper_color,
            "upper_pattern":       None,
            "lower_garment":       lower_garment,
            "lower_color":         lower_color,
            "lower_pattern":       None,
            "footwear":            footwear_str,
            "accessories":         accessories,
            "outerwear":           outerwear,
            "scene":               scene,
            "occasion":            occasion,
            "style":               style,
            "gender_presentation": None,
            "season":              None,
            "dominant_colors":     dom_colors,
            "description":         query,
        }

    def _augment(self, query: str, vlm_result: dict) -> dict:
        """Fill null VLM fields using regex."""
        regex = self._regex_parse(query)
        for k, v in regex.items():
            if not vlm_result.get(k) and v:
                vlm_result[k] = v
        return vlm_result
