from __future__ import annotations

import os
import random
import sys
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import IO, Callable, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    # For real Unicode-text PDF output
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
except Exception:  # pragma: no cover
    rl_canvas = None
    pdfmetrics = None
    TTFont = None

# =========================
# CONFIGURATION CLASS
# =========================

@dataclass
class MosaicConfig:
    """
    Configuration for typography mosaic generation.

    Notes on cross-platform font handling:
    - Set `font_path_normal` / `font_path_italic` to a **font file path** (or just a filename)
      if you want full control.
    - If not provided, the library will try to auto-detect a reasonable system font on
      macOS / Windows / Linux.
    """

    pdf_points_per_pixel: float = 0.5
    orientation_mode: str = "as_viewed"  # "raw_pixels" or "as_viewed"
    canvas_max_side: int = 1200
    # When True, invert the grayscale used for tone quantization (black/white polarity).
    # Useful when the output looks like a "negative" of the input.
    invert_luminance: bool = False

    # Levels Mode Settings
    mid_tone_levels: int = 4
    tone_split_method: str = "quantile"  # "quantile" or "uniform"
    skip_lightest_levels: int = 1
    force_palette_endpoints: bool = True

    # Typography
    max_font_size: int = 15
    min_font_size: int = 5
    font_step: int = 3
    attempts_per_size_levels: int = 8000

    # Placement
    allow_overlap: bool = True
    min_foreground_ratio: float = 0.7
    # Max fraction of glyph pixels allowed to fall outside the target tone mask.
    # Keep this strict for higher recognizability (matches legacy behavior).
    max_text_outside_ratio: float = 0.05

    # Density / Tone Mapping
    tone_density_mode: str = "both"  # "color", "density", "both"
    target_coverage_min: float = 0.01
    target_coverage_max: float = 0.3
    target_coverage_gamma: float = 0.5
    stop_when_target_reached: bool = True
    
    # Specific tone multipliers (0=darkest)
    tone_specific_mults: dict = field(default_factory=lambda: {0: 0.9, 1: 0.9, 2: 0.9})

    # Opacity & Length
    text_opacity_mode: str = "tone_and_length"
    text_alpha_min: int = 40
    text_alpha_max: int = 200
    text_alpha_gamma: float = 1.0
    length_bias_mode: str = "tone"
    length_bias_direction: str = "dark_long"
    length_bias_strength: float = 2.0
    length_alpha_coupling: float = 0.25

    # Fonts
    # Optional: provide a font file path (or just a filename like "DejaVuSans.ttf").
    # If None/empty, we auto-detect a system font.
    font_path_normal: Optional[str] = None
    font_path_italic: Optional[str] = None
    
    seed: int = 42

@dataclass(frozen=True)
class TextItem:
    text: str
    is_italic: bool = False
    
    def __str__(self) -> str:
        return self.text
    
    def __len__(self) -> int:
        return len(self.text)

@dataclass(frozen=True)
class ToneLevelsResult:
    gray: np.ndarray
    level_index: np.ndarray
    palette: np.ndarray
    edges: np.ndarray

@dataclass(frozen=True)
class Placement:
    x: int
    y: int
    kind: str
    text: str
    font_size: int
    ascent: int
    w: int
    h: int
    gray: int
    alpha: int
    is_italic: bool = False

# =========================
# HELPERS
# =========================

def _strip_variation_selectors(s: str) -> str:
    return s.replace("\uFE0E", "").replace("\uFE0F", "").replace("\u200D", "")

def _is_font_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in {".ttf", ".otf", ".ttc", ".otc"}


def _iter_system_font_dirs() -> List[Path]:
    """
    Return a list of common system font directories across OSes.
    This is intentionally conservative (few dirs) and is used with caching.
    """
    dirs: List[Path] = []

    # Optional override: a PATH-like list, separated by os.pathsep
    extra = os.environ.get("TYPO_MOSAIC_FONT_DIRS", "").strip()
    if extra:
        for part in extra.split(os.pathsep):
            p = Path(part).expanduser()
            if p.exists():
                dirs.append(p)

    if sys.platform == "darwin":
        dirs += [
            Path("/System/Library/Fonts"),
            Path("/System/Library/Fonts/Supplemental"),
            Path("/Library/Fonts"),
            Path.home() / "Library/Fonts",
        ]
    elif os.name == "nt":
        win = os.environ.get("WINDIR", r"C:\Windows")
        dirs += [Path(win) / "Fonts"]
    else:
        dirs += [
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".fonts",
            Path.home() / ".local/share/fonts",
        ]

    # Deduplicate while preserving order
    seen = set()
    out: List[Path] = []
    for d in dirs:
        dd = d.resolve() if d.exists() else d
        if str(dd) not in seen:
            seen.add(str(dd))
            out.append(d)
    return out


@lru_cache(maxsize=1)
def _font_file_index() -> dict[str, str]:
    """
    Build a lowercase filename -> absolute path index for fonts.
    Cached for performance (Streamlit reruns).
    """
    idx: dict[str, str] = {}
    for d in _iter_system_font_dirs():
        if not d.exists():
            continue
        try:
            for p in d.rglob("*"):
                if _is_font_file(p):
                    idx.setdefault(p.name.lower(), str(p))
        except Exception:
            # Permission errors / odd FS entries: ignore and continue.
            continue
    return idx


def _resolve_font_path(user_value: Optional[str], candidates: Sequence[str]) -> Optional[str]:
    """
    Resolve a font path from:
    1) explicit user path (or filename),
    2) known candidate filenames in system font dirs.
    """
    if user_value:
        u = user_value.strip()
        if u:
            p = Path(u).expanduser()
            if p.exists() and _is_font_file(p):
                return str(p)
            # If a bare filename was provided, try lookup by filename.
            hit = _font_file_index().get(p.name.lower())
            if hit:
                return hit

    idx = _font_file_index()
    for name in candidates:
        hit = idx.get(name.lower())
        if hit:
            return hit
    return None


def _auto_font_candidates() -> tuple[List[str], List[str]]:
    """
    Return (normal_candidates, italic_candidates) filename lists.
    We prioritize wide-Unicode/CJK fonts first when possible.
    """
    if os.name == "nt":
        normal = [
            "msyh.ttc",          # Microsoft YaHei
            "msyhbd.ttc",
            "simhei.ttf",
            "simsun.ttc",
            "arial.ttf",
            "times.ttf",
        ]
        italic = [
            "ariali.ttf",
            "timesi.ttf",
            "DejaVuSans-Oblique.ttf",
        ]
    elif sys.platform == "darwin":
        normal = [
            "PingFang.ttc",
            "PingFang SC.ttc",
            "Songti.ttc",
            "STHeiti Medium.ttc",
            "Arial Unicode.ttf",
            "Arial.ttf",
            "Times New Roman.ttf",
            "Times New Roman Bold.ttf",
        ]
        italic = [
            "Times New Roman Italic.ttf",
            "Times New Roman Bold Italic.ttf",
            "Arial Italic.ttf",
            "DejaVuSans-Oblique.ttf",
        ]
    else:
        normal = [
            "NotoSansCJK-Regular.ttc",
            "NotoSansCJKsc-Regular.otf",
            "SourceHanSansSC-Regular.otf",
            "WenQuanYi Zen Hei.ttf",
            "DejaVuSans.ttf",
            "LiberationSans-Regular.ttf",
        ]
        italic = [
            "DejaVuSans-Oblique.ttf",
            "LiberationSans-Italic.ttf",
            "DejaVuSerif-Italic.ttf",
        ]

    # Cross-platform fallbacks (append, not override)
    normal += [
        "DejaVuSans.ttf",
        "DejaVuSerif.ttf",
    ]
    italic += [
        "DejaVuSans-Oblique.ttf",
        "DejaVuSerif-Italic.ttf",
    ]
    return normal, italic

def _weighted_choice(rng: random.Random, items: list, weights: list[float]):
    total = float(sum(max(0.0, w) for w in weights))
    if total <= 0:
        return rng.choice(items)
    r = rng.random() * total
    acc = 0.0
    for it, w in zip(items, weights):
        ww = max(0.0, float(w))
        acc += ww
        if acc >= r:
            return it
    return items[-1]

def _pick_text_for_tone(rng: random.Random, pick_base, palette_gray: int, config: MosaicConfig, text_list: List[TextItem]):
    if config.length_bias_mode != "tone":
        return pick_base()

    darkness = 1.0 - (float(int(palette_gray)) / 255.0)
    darkness = max(0.0, min(1.0, darkness))
    if config.length_bias_direction == "light_long":
        pref = 1.0 - darkness
    else:
        pref = darkness

    items = text_list
    if not items:
        return pick_base()
    
    lens = [max(1, len(s)) for s in items]
    Lmax = max(lens)
    w_short = [((float(Lmax - L) + 1.0) / float(Lmax)) ** config.length_bias_strength for L in lens]
    w_long = [((float(L) / float(Lmax)) ** config.length_bias_strength) for L in lens]
    weights = [(1.0 - pref) * ws + pref * wl for ws, wl in zip(w_short, w_long)]
    return _weighted_choice(rng, items, weights)

def _tone_target_coverage(fill_gray: int, tone: int, config: MosaicConfig) -> float:
    darkness = 1.0 - (float(int(fill_gray)) / 255.0)
    darkness = max(0.0, min(1.0, darkness))
    x = darkness ** config.target_coverage_gamma
    tgt = config.target_coverage_min + x * (config.target_coverage_max - config.target_coverage_min)
    
    mult = config.tone_specific_mults.get(int(tone), 1.0)
    tgt *= float(mult)
    return max(0.0, min(1.0, tgt))

def _alpha_for_tone_and_text(palette_gray: int, text: str, tone: int, config: MosaicConfig) -> int:
    if config.text_opacity_mode == "fixed":
        return max(0, min(255, config.text_alpha_max))

    darkness = 1.0 - (float(int(palette_gray)) / 255.0)
    darkness = max(0.0, min(1.0, darkness))
    x = darkness ** config.text_alpha_gamma
    a = config.text_alpha_min + x * (config.text_alpha_max - config.text_alpha_min)

    if config.text_opacity_mode == "tone_and_length":
        L = max(1, len(text))
        Lcap = 12.0
        l01 = min(1.0, float(L) / Lcap)
        a *= float(1.0 - config.length_alpha_coupling * l01)

    return max(0, min(255, int(round(a))))

def _resize_to_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)

def _safe_quantile_edges(gray_u8: np.ndarray, levels: int) -> np.ndarray:
    levels = max(2, int(levels))
    qs = np.linspace(0.0, 1.0, levels + 1)
    edges = np.quantile(gray_u8.astype(np.float32), qs).astype(np.float32)
    edges[0] = 0.0
    edges[-1] = 255.0

    if np.unique(edges).size < (levels + 1) // 2:
        return np.linspace(0.0, 255.0, levels + 1, dtype=np.float32)

    for i in range(1, len(edges)):
        if edges[i] < edges[i - 1]:
            edges[i] = edges[i - 1]
    return edges

def quantize_tones(img: Image.Image, config: MosaicConfig) -> ToneLevelsResult:
    gray_img = img.convert("L")
    gray = np.asarray(gray_img, dtype=np.uint8)
    if getattr(config, "invert_luminance", False):
        gray = (255 - gray).astype(np.uint8)

    if config.mid_tone_levels > 0:
        levels = int(config.mid_tone_levels) + 2
    else:
        levels = 6
        
    if config.tone_split_method == "uniform":
        edges = np.linspace(0.0, 255.0, levels + 1, dtype=np.float32)
    elif config.tone_split_method == "quantile":
        edges = _safe_quantile_edges(gray, levels)
    else:
        raise ValueError(f"Unknown tone_split_method: {config.tone_split_method}")

    interior = edges[1:-1]
    idx = np.digitize(gray.astype(np.float32), interior, right=False).astype(np.uint8)

    palette = np.linspace(0, 255, levels, dtype=np.float32)
    for i in range(levels):
        m = idx == i
        if m.any():
            palette[i] = float(gray[m].mean())
    palette_u8 = np.clip(np.round(palette), 0, 255).astype(np.uint8)
    if config.force_palette_endpoints and palette_u8.size >= 2:
        palette_u8[0] = np.uint8(0)
        palette_u8[-1] = np.uint8(255)

    return ToneLevelsResult(gray=gray, level_index=idx, palette=palette_u8, edges=edges)

def _iter_font_sizes(max_size: int, min_size: int, step: int) -> Iterable[int]:
    if step <= 0: step = 1
    max_size = int(max_size)
    min_size = int(min_size)
    if max_size < min_size:
        max_size, min_size = min_size, max_size
    size = max_size
    yielded_min = False
    while size >= min_size:
        yield int(size)
        if size == min_size:
            yielded_min = True
            break
        size = int(size - step)
        if size < min_size:
            break
    if not yielded_min:
        yield int(min_size)

def _font_ascent(font: ImageFont.ImageFont, font_size: int) -> int:
    try:
        ascent, _descent = font.getmetrics()
        return int(ascent)
    except Exception:
        return max(1, int(round(0.8 * float(font_size))))

def _text_mask(word: str, font: ImageFont.ImageFont) -> Tuple[np.ndarray, Tuple[int, int]]:
    tmp = Image.new("L", (1, 1), 0)
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), word, font=font, anchor="lt")
    w = max(1, bbox[2] - bbox[0])
    h = max(1, bbox[3] - bbox[1])

    img = Image.new("L", (w, h), 0)
    d2 = ImageDraw.Draw(img)
    d2.text((0, 0), word, fill=255, font=font, anchor="lt")
    arr = np.asarray(img, dtype=np.uint8)
    return arr, (w, h)

def _glyph_mask(word: str, font: ImageFont.ImageFont, size_px: int, kind: str) -> Tuple[np.ndarray, Tuple[int, int], int]:
    # Only "text" glyphs are supported in the published version.
    u8, (w, h) = _text_mask(word, font)
    return u8, (w, h), _font_ascent(font, size_px)

def place_typography_levels(
    level_index: np.ndarray, 
    palette: np.ndarray, 
    config: MosaicConfig,
    text_list: List[TextItem],
    progress_callback: Optional[Callable[[float, str], None]] = None
) -> List[Placement]:
    
    h, w = level_index.shape
    levels = int(palette.shape[0])
    occ = np.zeros((h, w), dtype=bool)
    placements: List[Placement] = []

    cand_norm, cand_ital = _auto_font_candidates()
    font_path_normal = _resolve_font_path(config.font_path_normal, cand_norm)
    font_path_italic = _resolve_font_path(config.font_path_italic, cand_ital) or font_path_normal

    rng = random.Random(config.seed)
    np_rng = np.random.default_rng(config.seed)
    if not text_list:
        raise ValueError("text_list must be non-empty (required by app pipeline).")
    pick_text = lambda: rng.choice(text_list)

    sizes = list(_iter_font_sizes(config.max_font_size, config.min_font_size, config.font_step))

    # Precompute candidate points
    tone_points: List[np.ndarray] = []
    for i in range(levels):
        pts = np.argwhere(level_index == i)
        tone_points.append(pts)

    darkest_to_fill = max(0, levels - int(config.skip_lightest_levels))
    tone_range = list(range(0, darkest_to_fill))
    
    total_steps = len(tone_range) * len(sizes)
    current_step = 0

    for tone in tone_range:
        pts = tone_points[tone]
        if pts.size == 0:
            current_step += len(sizes)
            continue
            
        target_mask = level_index == tone
        palette_gray = int(palette[tone])
        fill_gray = 0 if config.tone_density_mode == "density" else palette_gray

        tone_area = int(target_mask.sum())
        tone_ink = 0.0
        tone_target = _tone_target_coverage(palette_gray, tone, config)

        tone_boost = 1.0 + 0.35 * float(darkest_to_fill - 1 - tone) / max(1.0, float(darkest_to_fill - 1))
        attempts_per_size = int(max(1, round(float(config.attempts_per_size_levels) * tone_boost)))

        for font_size in sizes:
            current_step += 1
            if progress_callback:
                progress_callback(current_step / total_steps, f"Processing Tone {tone}, Size {font_size}")

            if config.stop_when_target_reached and tone_area > 0:
                if (float(tone_ink) / float(tone_area)) >= float(tone_target):
                    continue

            # Load fonts
            try:
                font_normal = ImageFont.truetype(font_path_normal, font_size, index=0) if font_path_normal else ImageFont.load_default()
            except:
                font_normal = ImageFont.load_default()
            
            try:
                font_italic = ImageFont.truetype(font_path_italic, font_size, index=0) if font_path_italic else font_normal
            except:
                font_italic = font_normal

            for _ in range(attempts_per_size):
                if config.stop_when_target_reached and tone_area > 0:
                    if (float(tone_ink) / float(tone_area)) >= float(tone_target):
                        break

                item = _pick_text_for_tone(rng, pick_text, palette_gray, config, text_list)
                if hasattr(item, "text"):
                    word = _strip_variation_selectors(item.text)
                    is_italic = getattr(item, "is_italic", False)
                else:
                    word = _strip_variation_selectors(str(item))
                    is_italic = False

                font = font_italic if is_italic else font_normal
                glyph_u8, (gw, gh), ascent = _glyph_mask(word, font, font_size, "text")
                
                if gw <= 0 or gh <= 0: continue

                # Sampling logic
                yy = xx = None
                for _pick in range(6):
                    cy, cx = pts[np_rng.integers(0, len(pts))]
                    if not occ[int(cy), int(cx)]:
                        yy, xx = int(cy), int(cx)
                        break
                if yy is None:
                    cy, cx = pts[np_rng.integers(0, len(pts))]
                    yy, xx = int(cy), int(cx)

                # Jitter
                jx = int(np_rng.integers(-max(1, font_size) // 2, max(1, font_size) // 2 + 1))
                jy = int(np_rng.integers(-max(1, font_size) // 2, max(1, font_size) // 2 + 1))
                x = int(xx - (gw // 2) + jx)
                y = int(yy - (gh // 2) + jy)
                x1, y1 = x + gw, y + gh
                
                if x < 0 or y < 0 or x1 > w or y1 > h: continue

                bbox_target = target_mask[y:y1, x:x1]
                if bbox_target.size == 0: continue
                
                glyph = glyph_u8 > 0
                if not glyph.any(): continue

                if not config.allow_overlap:
                    if (occ[y:y1, x:x1] & glyph).any(): continue

                outside = (~bbox_target) & glyph
                glyph_area = int(glyph.sum())
                if glyph_area <= 0:
                    continue
                outside_ratio = float(outside.sum()) / float(glyph_area)
                inside_ratio = 1.0 - outside_ratio
                # Match legacy/old-core behavior: enforce BOTH constraints explicitly.
                if inside_ratio < float(config.min_foreground_ratio):
                    continue
                if outside_ratio > float(config.max_text_outside_ratio):
                    continue

                alpha = _alpha_for_tone_and_text(palette_gray, word, tone, config)
                ink_pixels = int((glyph & bbox_target).sum())
                tone_ink += float(ink_pixels) * (float(alpha) / 255.0)

                occ[y:y1, x:x1] |= glyph
                placements.append(Placement(
                    x=int(x), y=int(y), kind="text", text=str(word),
                    font_size=int(font_size), ascent=int(ascent), w=int(gw), h=int(gh),
                    gray=int(fill_gray), alpha=int(alpha), is_italic=is_italic
                ))

    return placements

def save_pdf(placements: List[Placement], w: int, h: int, out_path: Union[str, Path, IO[bytes]], config: MosaicConfig):
    if rl_canvas is None:
        print("ReportLab not installed, skipping PDF.")
        return

    cand_norm, cand_ital = _auto_font_candidates()
    font_path_normal = _resolve_font_path(config.font_path_normal, cand_norm)
    font_path_italic = _resolve_font_path(config.font_path_italic, cand_ital) or font_path_normal

    scale = config.pdf_points_per_pixel
    page_w = w * scale
    page_h = h * scale

    # Use ReportLab's standard coordinate system (origin at bottom-left, y up).
    # We explicitly convert our image-space coordinates (origin at top-left, y down)
    # to PDF-space to avoid accidental flips/rotations across environments/viewers.
    target = str(out_path) if isinstance(out_path, (str, Path)) else out_path
    c = rl_canvas.Canvas(target, pagesize=(page_w, page_h))
    
    # Register fonts
    # Register fonts if we have font files; otherwise fall back to built-in Helvetica.
    font_name_norm = "Helvetica"
    font_name_ital = "Helvetica-Oblique"

    def _rl_font_name(prefix: str, path: str) -> str:
        fid = zlib.adler32(path.encode("utf-8")) & 0xFFFFFFFF
        return f"{prefix}_{fid:08x}"

    def _try_register(name: str, path: str) -> bool:
        try:
            pdfmetrics.getFont(name)
            return True
        except Exception:
            pass
        # Try TTC first if applicable (some systems store CJK fonts as .ttc)
        if path.lower().endswith((".ttc", ".otc")):
            try:
                pdfmetrics.registerFont(TTFont(name, path, subfontIndex=0))  # type: ignore[arg-type]
                return True
            except Exception:
                pass
        try:
            pdfmetrics.registerFont(TTFont(name, path))
            return True
        except Exception:
            return False

    if font_path_normal:
        n = _rl_font_name("TMN", font_path_normal)
        if _try_register(n, font_path_normal):
            font_name_norm = n
    if font_path_italic:
        n = _rl_font_name("TMI", font_path_italic)
        if _try_register(n, font_path_italic):
            font_name_ital = n

    for p in placements:
        g = float(p.gray) / 255.0
        c.setFillGray(g)
        if hasattr(c, "setFillAlpha"):
            c.setFillAlpha(float(p.alpha) / 255.0)
        
        fs = float(p.font_size) * scale
        fn = font_name_ital if p.is_italic else font_name_norm
        try:
            c.setFont(fn, fs)
        except:
            # Fallback if font reg failed
            c.setFont("Helvetica", fs)
            
        x = float(p.x) * scale
        # Convert from top-left origin (PIL/image space) to bottom-left origin (PDF space).
        y = float(page_h - (float(p.y + p.ascent) * scale))
        c.drawString(x, y, p.text)
        
    c.showPage()
    c.save()

def decompose_layers(placements: List[Placement]) -> List[List[Placement]]:
    layers: List[List[Placement]] = []
    
    @dataclass
    class Box:
        p: Placement
        rect: Tuple[int, int, int, int] # x0, y0, x1, y1

    items = [Box(p, (p.x, p.y, p.x + p.w, p.y + p.h)) for p in placements]

    for item in items:
        placed = False
        ix0, iy0, ix1, iy1 = item.rect
        
        for layer_items in layers:
            overlap = False
            for other in layer_items:
                ox0, oy0, ox1, oy1 = other.rect
                if not (ix0 >= ox1 or ix1 <= ox0 or iy0 >= oy1 or iy1 <= oy0):
                    overlap = True
                    break
            if not overlap:
                layer_items.append(item)
                placed = True
                break
        
        if not placed:
            layers.append([item])
    
    return [ [x.p for x in l] for l in layers]

# =========================
# MAIN ENTRY
# =========================

def preprocess_image(image: Image.Image, config: MosaicConfig) -> Image.Image:
    """
    Apply orientation handling + resizing in ONE place.
    This guarantees preview == generation == exported PDF orientation.
    """
    img = image
    if config.orientation_mode == "as_viewed":
        # Apply EXIF orientation BEFORE any convert() to avoid dropping EXIF.
        img = ImageOps.exif_transpose(img)
    elif config.orientation_mode == "raw_pixels":
        pass
    else:
        raise ValueError(f"Unknown orientation_mode: {config.orientation_mode!r}")

    img = img.convert("RGB")
    img = _resize_to_max_side(img, config.canvas_max_side)
    return img


def generate_mosaic(
    image: Image.Image,
    config: MosaicConfig,
    text_list: List[TextItem],
    progress_callback: Optional[Callable[[float, str], None]] = None
) -> dict:
    
    # 1. Preprocess
    img = preprocess_image(image, config)
    
    if progress_callback: progress_callback(0.1, "Quantizing tones...")
    
    # 2. Quantize
    t_res = quantize_tones(img, config)
    
    if progress_callback: progress_callback(0.2, "Placing typography...")

    # 3. Place
    placements = place_typography_levels(t_res.level_index, t_res.palette, config, text_list, progress_callback)
    
    return {
        "input_image": img,
        "placements": placements,
        "quantized": t_res,
        "dimensions": (img.size[0], img.size[1])
    }
