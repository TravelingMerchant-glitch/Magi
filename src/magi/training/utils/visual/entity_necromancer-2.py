#!/usr/bin/env python3
"""
entity_necromancer.py
=====================
Single‑shot static image → entity articulation report.
Pure Python + Pillow. No numpy, no scipy, no OpenCV.

Usage:
  python3 entity_necromancer.py input.png --out report.json
  python3 entity_necromancer.py frame.png --dream diamond_frame.png --schema categories.json

Output: a JSON document describing every significant blob,
        its measurements, articulation schema, and category match.
Designed to be consumed by a text‑only LLM as a tool‑call.
"""

import json
import math
import hashlib
import itertools
import argparse
import sys
import os
from collections import defaultdict, deque, Counter
from pathlib import Path

try:
    from PIL import Image, ImageStat
except ImportError:
    print("Error: Pillow is required. Install with: pip install Pillow")
    sys.exit(1)

# ---------------------------------------------------------------------------
# constants / defaults
# ---------------------------------------------------------------------------
MIN_BLOB_AREA       = 80          # ignore blobs smaller than this (px)
QUANT_COLORS        = 16          # quantisation palette size
EDGE_MAG_THRESHOLD  = 35          # fixed threshold for binary edge map (0‑255)
POS_GRID            = (3, 3)      # 3×3 position bins
CROP_PADDING        = 4           # extra pixels around bbox for dream stats
DEFAULT_SCHEMA_PATH = None        # if no --schema, use built‑in minimal schema

# ---------------------------------------------------------------------------
# pure‑python algorithmic toolbox
# ---------------------------------------------------------------------------

def quantize_image(img: Image.Image, colors: int = 16) -> (Image.Image, list):
    """Quantize image to a fixed palette. Return quantized PIL image and RGB palette list."""
    q = img.quantize(colors=colors)
    pal = q.getpalette()[:3*colors]
    palette_rgb = [(pal[i], pal[i+1], pal[i+2]) for i in range(0, len(pal), 3)]
    return q, palette_rgb


def to_2d_indices(img: Image.Image, width: int, height: int):
    """Convert a palette‑based image to a 2D list of palette indices."""
    return [[img.getpixel((x, y)) for x in range(width)] for y in range(height)]


def connected_components_4(pixel_grid, width, height):
    """
    4‑connectivity flood‑fill on a 2D list of integers (palette indices).
    Returns:
        blobs: dict {label: list of (x,y)}  
        labels: 2D list of label per pixel (0 = background/empty)
    """
    labels = [[0]*width for _ in range(height)]
    current_label = 1
    blobs = defaultdict(list)

    for y in range(height):
        for x in range(width):
            if labels[y][x] != 0:
                continue
            color = pixel_grid[y][x]
            q = deque()
            q.append((x, y))
            labels[y][x] = current_label
            blob_pixels = [(x, y)]
            while q:
                cx, cy = q.popleft()
                for nx, ny in [(cx+1, cy), (cx-1, cy), (cx, cy+1), (cx, cy-1)]:
                    if 0 <= nx < width and 0 <= ny < height:
                        if labels[ny][nx] == 0 and pixel_grid[ny][nx] == color:
                            labels[ny][nx] = current_label
                            blob_pixels.append((nx, ny))
                            q.append((nx, ny))
            blobs[current_label] = blob_pixels
            current_label += 1
    return blobs, labels


def grayscale_from_image(img: Image.Image):
    """Convert an RGB PIL image to a 2D list of 0‑255 floats."""
    w, h = img.size
    return [[sum(img.getpixel((x, y)))/3.0 for x in range(w)] for y in range(h)]


def sobel_magnitude(gray, width, height):
    """
    Compute Sobel edge magnitude for a grayscale 2D list.
    Returns 2D list of floats.
    """
    mag = [[0.0]*width for _ in range(height)]
    for y in range(1, height-1):
        for x in range(1, width-1):
            gx = (-gray[y-1][x-1] - 2*gray[y][x-1] - gray[y+1][x-1] +
                   gray[y-1][x+1] + 2*gray[y][x+1] + gray[y+1][x+1])
            gy = (-gray[y-1][x-1] - 2*gray[y-1][x] - gray[y-1][x+1] +
                   gray[y+1][x-1] + 2*gray[y+1][x] + gray[y+1][x+1])
            mag[y][x] = math.sqrt(gx*gx + gy*gy)
    return mag


def binary_edge_map(magnitude, width, height, threshold=EDGE_MAG_THRESHOLD):
    """Create binary edge map from magnitude values."""
    return [[1 if magnitude[y][x] > threshold else 0 for x in range(width)] for y in range(height)]


def zhang_suen(binary):
    """
    Zhang‑Suen thinning algorithm.
    Expects a 2D list of 0/1, modifies in place, returns skeleton.
    """
    H, W = len(binary), len(binary[0])

    def neighbours(y, x):
        # P2..P9 in order
        return [
            binary[y-1][x],     # P2
            binary[y-1][x+1],   # P3
            binary[y][x+1],     # P4
            binary[y+1][x+1],   # P5
            binary[y+1][x],     # P6
            binary[y+1][x-1],   # P7
            binary[y][x-1],     # P8
            binary[y-1][x-1],   # P9
        ]

    def transitions(p):
        n = 0
        for i in range(7):
            if p[i] == 0 and p[i+1] == 1:
                n += 1
        if p[7] == 0 and p[0] == 1:
            n += 1
        return n

    changed = True
    while changed:
        changed = False
        # sub‑iteration 1
        to_remove = []
        for y in range(1, H-1):
            for x in range(1, W-1):
                if binary[y][x] == 0: continue
                p = neighbours(y, x)
                b = sum(p)
                if b < 2 or b > 6: continue
                if transitions(p) != 1: continue
                if p[0]*p[2]*p[4] != 0: continue   # P2*P4*P6
                if p[2]*p[4]*p[6] != 0: continue   # P4*P6*P8
                to_remove.append((y, x))
        for y, x in to_remove:
            binary[y][x] = 0
            changed = True
        # sub‑iteration 2
        to_remove = []
        for y in range(1, H-1):
            for x in range(1, W-1):
                if binary[y][x] == 0: continue
                p = neighbours(y, x)
                b = sum(p)
                if b < 2 or b > 6: continue
                if transitions(p) != 1: continue
                if p[0]*p[2]*p[6] != 0: continue   # P2*P4*P8
                if p[0]*p[4]*p[6] != 0: continue   # P2*P6*P8
                to_remove.append((y, x))
        for y, x in to_remove:
            binary[y][x] = 0
            changed = True
    return binary


def convex_hull_monotone(points):
    """Compute convex hull of a set of points using monotone chain."""
    points = sorted(set(points))
    if len(points) <= 1:
        return points
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower = []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly):
    """Shoelace formula for polygon area (list of (x,y))."""
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i+1)%n]
        area += x1*y2 - x2*y1
    return abs(area) / 2.0


def get_blob_contacts(pixels, labels, width, height):
    """
    For a set of pixel coordinates (blob), find which other labels
    they touch via 4‑connectivity.
    Returns set of (other_label, count) or just a set of labels.
    """
    contacts = defaultdict(int)
    seen = set()
    for x, y in pixels:
        for nx, ny in [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]:
            if 0 <= nx < width and 0 <= ny < height:
                nl = labels[ny][nx]
                if nl > 0 and nl != label and (nl, x, y) not in seen:
                    contacts[nl] += 1
                    seen.add((nl, x, y))
    return contacts


def position_grid_label(cx, cy, img_w, img_h, grid=3):
    """Map centroid to a grid label like 'TOP_LEFT', 'CENTER', etc."""
    col = int(cx / img_w * grid)
    row = int(cy / img_h * grid)
    col = min(col, grid-1)
    row = min(row, grid-1)
    row_labels = ["TOP", "MIDDLE", "BOTTOM"]
    col_labels = ["LEFT", "CENTER", "RIGHT"]
    return f"{row_labels[row]}_{col_labels[col]}"


def signature_hash(hex_color: str, aspect_ratio: float, pos_label: str):
    """Deterministic 8‑char hex hash from visual properties."""
    aspect_bin = round(aspect_ratio * 2) / 2  # quantize to 0.5
    raw = f"{hex_color}_{aspect_bin:.1f}_{pos_label}"
    return hashlib.sha1(raw.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# pixel stats (pure python, no numpy)
# ---------------------------------------------------------------------------

def compute_pixel_stats_from_crop(crop_img: Image.Image):
    """
    Compute edge, entropy, luminance, std, saturation for a PIL Image crop.
    Returns dict with keys: edge, entropy, luminance, std, sat (all 0‑1).
    """
    w, h = crop_img.size
    # convert to RGB list
    pixels = []
    for y in range(h):
        for x in range(w):
            r, g, b = crop_img.getpixel((x, y))
            pixels.append((r, g, b))

    if not pixels:
        return {"edge":0,"entropy":0,"luminance":0,"std":0,"sat":0}

    # grayscale array for edge and luminance
    gray_vals = [(r+g+b)/3.0 for (r,g,b) in pixels]
    # edge density: simple difference operator on a 1D list arranged in rows
    # we build a 2D array of grayscale
    gray_2d = [gray_vals[i*w:(i+1)*w] for i in range(h)]
    if w < 3 or h < 3:
        edge_density = 0.0
    else:
        # simple Sobel on small area
        mag = [[0.0]*w for _ in range(h)]
        for y in range(1, h-1):
            for x in range(1, w-1):
                gx = (-gray_2d[y-1][x-1] -2*gray_2d[y][x-1] -gray_2d[y+1][x-1] +
                       gray_2d[y-1][x+1] +2*gray_2d[y][x+1] +gray_2d[y+1][x+1])
                gy = (-gray_2d[y-1][x-1] -2*gray_2d[y-1][x] -gray_2d[y-1][x+1] +
                       gray_2d[y+1][x-1] +2*gray_2d[y+1][x] +gray_2d[y+1][x+1])
                mag[y][x] = math.sqrt(gx*gx + gy*gy)
        # edge density: fraction of pixels with mag > threshold
        edge_count = sum(1 for row in mag for v in row if v > EDGE_MAG_THRESHOLD)
        edge_density = edge_count / ((w-2)*(h-2)) if w>2 and h>2 else edge_count/(w*h)
    # entropy: 16‑bin histogram of grayscale
    hist = [0]*16
    for v in gray_vals:
        bin_idx = min(int(v // 16), 15)
        hist[bin_idx] += 1
    total = len(gray_vals)
    entropy = 0.0
    for c in hist:
        if c > 0:
            p = c / total
            entropy -= p * math.log2(p)
    max_entropy = math.log2(16)  # 4.0
    entropy_norm = entropy / max_entropy if max_entropy else 0.0
    # luminance = mean gray
    luminance = sum(gray_vals) / total / 255.0
    # std of gray
    mean_gray = sum(gray_vals) / total
    var = sum((v-mean_gray)**2 for v in gray_vals) / total
    std_norm = math.sqrt(var) / 128.0  # max possible std ~128
    # saturation
    sat_vals = []
    for r,g,b in pixels:
        sat_vals.append((max(r,g,b) - min(r,g,b)) / 255.0)
    mean_sat = sum(sat_vals) / total

    return {
        "edge": round(min(edge_density, 1.0), 4),
        "entropy": round(entropy_norm, 4),
        "luminance": round(luminance, 4),
        "std": round(min(std_norm, 1.0), 4),
        "sat": round(mean_sat, 4),
    }


# ---------------------------------------------------------------------------
# schema matching
# ---------------------------------------------------------------------------

def load_schema(path: str) -> dict:
    """Load categories + articulation definitions from JSON file."""
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    # fallback minimal schema
    return {
        "version": "1.0",
        "position_grid": {"x_divisions": 3, "y_divisions": 3},
        "categories": {
            "TREE_BRANCH": {
                "aspect_ratio": {"min": 3.0, "max": 20.0},
                "junction_count": {"min": 1, "max": 5},
                "requires_blob_contact": True,
                "articulation": "HINGE_CHAIN",
                "fracture_threshold": 0.35
            },
            "ANIMAL_LIMB": {
                "aspect_ratio": {"min": 2.0, "max": 8.0},
                "junction_count": {"min": 1, "max": 3},
                "requires_blob_contact": True,
                "articulation": "BALL_SOCKET",
                "fracture_threshold": 0.65
            },
            "FREE_RIGID": {
                "aspect_ratio": {"min": 0.2, "max": 5.0},
                "junction_count": {"max": 0},
                "requires_blob_contact": False,
                "articulation": "FREE",
                "fracture_threshold": 0.9
            }
        },
        "articulation_types": {
            "HINGE_CHAIN": {"dof": 1, "motion": "ROTATE_Z", "angle_limit_deg": 45},
            "BALL_SOCKET": {"dof": 3, "motion": "ROTATE_XYZ", "angle_limit_deg": 120},
            "FREE": {"dof": 6, "motion": "TRANSLATE+ROTATE", "angle_limit_deg": 360}
        }
    }


def match_category(measurements: dict, contacts_exist: bool, schema: dict):
    """Return best category match with confidence and reasons."""
    categories = schema.get("categories", {})
    best = None
    best_score = -1
    best_info = {}
    for cat_name, rules in categories.items():
        score = 0
        total = 0
        failures = []
        # aspect ratio
        ar = measurements.get("aspect_ratio", 1.0)
        if "aspect_ratio" in rules:
            total += 1
            r = rules["aspect_ratio"]
            if r.get("min", 0) <= ar <= r.get("max", 1e9):
                score += 1
            else:
                failures.append(f"aspect_ratio {ar:.2f} not in [{r['min']}, {r['max']}]")
        # junction count
        jc = measurements.get("junction_count", 0)
        if "junction_count" in rules:
            total += 1
            r = rules["junction_count"]
            if r.get("min", 0) <= jc <= r.get("max", 1e9):
                score += 1
            else:
                failures.append(f"junction_count {jc} not in [{r['min']}, {r['max']}]")
        # requires_blob_contact
        if "requires_blob_contact" in rules:
            total += 1
            if rules["requires_blob_contact"] == contacts_exist:
                score += 1
            else:
                failures.append(f"requires_blob_contact={rules['requires_blob_contact']} but contact is {contacts_exist}")
        # more constraints can be added here (taper, etc.)

        if total > 0:
            confidence = score / total
        else:
            confidence = 0.0
        if confidence > best_score:
            best_score = confidence
            best = cat_name
            best_info = {
                "category": cat_name,
                "confidence": round(confidence, 3),
                "matched": score,
                "total_constraints": total,
                "failures": failures,
                "articulation_type": rules.get("articulation", "FREE"),
                "fracture_threshold": rules.get("fracture_threshold", 0.5)
            }
    # if no category matched, default to FREE_RIGID
    if best is None:
        best = "FREE_RIGID"
        best_info = {
            "category": "FREE_RIGID",
            "confidence": 0.0,
            "matched": 0,
            "total_constraints": 0,
            "failures": ["no applicable constraints"],
            "articulation_type": "FREE",
            "fracture_threshold": 0.9
        }
    return best_info


# ---------------------------------------------------------------------------
# main necromancy
# ---------------------------------------------------------------------------

def raise_entities(image_path: str, dream_path: str = None, schema_path: str = None):
    """
    Process one image and return a list of entity dicts.
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    # 1. quantize and get palette indices
    q_img, palette_rgb = quantize_image(img, QUANT_COLORS)
    pixel_grid = to_2d_indices(q_img, w, h)

    # 2. connected components
    blobs, labels = connected_components_4(pixel_grid, w, h)

    # 3. grayscale and edge map for full image (for blob edge density)
    gray = grayscale_from_image(img)
    mag = sobel_magnitude(gray, w, h)
    edge_map = binary_edge_map(mag, w, h, threshold=EDGE_MAG_THRESHOLD)

    # 4. optional dream image
    dream_img = None
    if dream_path:
        dream_img = Image.open(dream_path).convert("RGB")

    # 5. schema
    schema = load_schema(schema_path)

    entities = []

    for label, pixels in blobs.items():
        area = len(pixels)
        if area < MIN_BLOB_AREA:
            continue

        # basic geometry
        xs = [p[0] for p in pixels]
        ys = [p[1] for p in pixels]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        bbox = (minx, miny, maxx-minx+1, maxy-miny+1)
        centroid_x = sum(xs) / area
        centroid_y = sum(ys) / area
        aspect_ratio = bbox[2] / bbox[3] if bbox[3] != 0 else 1.0

        # color
        palette_idx = pixel_grid[ys[0]][xs[0]]
        r, g, b = palette_rgb[palette_idx]
        hex_color = f"#{r:02x}{g:02x}{b:02x}"

        # convex hull and convexity
        hull_pts = convex_hull_monotone(pixels)
        hull_area = polygon_area(hull_pts)
        convexity = area / hull_area if hull_area > 0 else 1.0

        # edge density within blob
        edge_count = sum(1 for x, y in pixels if edge_map[y][x] == 1)
        edge_density = edge_count / area if area > 0 else 0.0

        # skeleton and junctions
        # extract binary mask for this blob inside its bbox
        bw = bbox[2]
        bh = bbox[3]
        mask = [[0]*bw for _ in range(bh)]
        for x, y in pixels:
            mask[y - miny][x - minx] = 1
        skeleton = zhang_suen([row[:] for row in mask])  # operate on copy
        # count junctions and endpoints in skeleton
        junction_count = 0
        endpoint_count = 0
        for sy in range(1, bh-1):
            for sx in range(1, bw-1):
                if skeleton[sy][sx] == 1:
                    # count neighbours (8‑connectivity)
                    n = (skeleton[sy-1][sx-1] + skeleton[sy-1][sx] + skeleton[sy-1][sx+1] +
                         skeleton[sy][sx-1]   + 0                  + skeleton[sy][sx+1] +
                         skeleton[sy+1][sx-1] + skeleton[sy+1][sx] + skeleton[sy+1][sx+1])
                    if n == 1:
                        endpoint_count += 1
                    elif n >= 3:
                        junction_count += 1

        # contacts
        contacts = get_blob_contacts(pixels, labels, w, h)
        has_contact = len(contacts) > 0
        # identify if contact at thick end (approximate): we check if any contact pixel is near the centroid?
        # for brevity, we'll just report contact blob ids.
        contact_ids = list(contacts.keys())

        # position grid
        pos_label = position_grid_label(centroid_x, centroid_y, w, h, POS_GRID[0])

        # signature hash
        sig = signature_hash(hex_color, aspect_ratio, pos_label)

        # articulation guess (heuristic)
        if junction_count >= 1 and has_contact and aspect_ratio > 3.0:
            articulation_guess = "HINGE_CHAIN"
            dof = 1
            motion = "ROTATE_Z"
            angle_limit = 45
            fracture_threshold = 0.35
        elif junction_count == 0 and aspect_ratio <= 2.0:
            articulation_guess = "FREE_RIGID"
            dof = 6
            motion = "TRANSLATE+ROTATE"
            angle_limit = 360
            fracture_threshold = 0.9
        else:
            articulation_guess = "FREE"
            dof = 6
            motion = "TRANSLATE+ROTATE"
            angle_limit = 360
            fracture_threshold = 0.7

        measurements = {
            "area": area,
            "aspect_ratio": round(aspect_ratio, 3),
            "convexity": round(convexity, 3),
            "edge_density": round(edge_density, 3),
            "junction_count": junction_count,
            "endpoint_count": endpoint_count,
            "contacts": contact_ids,
        }

        # schema matching
        schema_match = match_category(measurements, has_contact, schema)

        entity = {
            "blob_id": f"E{label}",
            "color_hex": hex_color,
            "bbox": list(bbox),
            "centroid": [round(centroid_x, 1), round(centroid_y, 1)],
            "position_grid": pos_label,
            "measurements": measurements,
            "schema_match": {
                "best_category": schema_match["category"],
                "confidence": schema_match["confidence"],
                "failures": schema_match["failures"],
                "articulation_type": schema_match["articulation_type"],
            },
            "articulation": {
                "type": schema_match["articulation_type"],
                "dof": schema.get("articulation_types", {}).get(schema_match["articulation_type"], {}).get("dof", 6),
                "motion": schema.get("articulation_types", {}).get(schema_match["articulation_type"], {}).get("motion", "FREE"),
                "angle_limit_deg": schema.get("articulation_types", {}).get(schema_match["articulation_type"], {}).get("angle_limit_deg", 360),
                "fracture_threshold": schema_match["fracture_threshold"],
            },
            "signature": {
                "hash": sig,
                "components": f"color={hex_color}, ar={aspect_ratio:.1f}, pos={pos_label}"
            },
        }

        # dream frame comparison
        if dream_img:
            # crop region from original and dream with padding
            x0 = max(0, bbox[0]-CROP_PADDING)
            y0 = max(0, bbox[1]-CROP_PADDING)
            x1 = min(img.width, bbox[0]+bbox[2]+CROP_PADDING)
            y1 = min(img.height, bbox[1]+bbox[3]+CROP_PADDING)
            orig_crop = img.crop((x0, y0, x1, y1))
            dream_crop = dream_img.crop((x0, y0, x1, y1))
            entity["input_pixel_stats"] = compute_pixel_stats_from_crop(orig_crop)
            entity["output_pixel_stats"] = compute_pixel_stats_from_crop(dream_crop)

        entities.append(entity)

    return entities


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="entity_necromancer – image → articulation report")
    parser.add_argument("image", help="Input image path")
    parser.add_argument("--dream", help="Optional dream/dual image for pixel stats comparison")
    parser.add_argument("--schema", help="Path to categories.json schema file")
    parser.add_argument("--out", default="entity_report.json", help="Output JSON path")
    args = parser.parse_args()

    print(f"[Necromancer] Raising entities from {args.image} ...")
    entities = raise_entities(args.image, args.dream, args.schema)

    report = {
        "image": args.image,
        "dimensions": None,  # filled below
        "entity_count": len(entities),
        "entities": entities,
    }

    # add image dimensions
    with Image.open(args.image) as im:
        report["dimensions"] = {"width": im.width, "height": im.height}

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"✅ Necromancy complete. {len(entities)} entities written to {args.out}")

    # quick summary to stdout
    for e in entities:
        print(f"  {e['blob_id']}  {e['color_hex']}  {e['measurements']['aspect_ratio']:.2f}:1  "
              f"{e['schema_match']['best_category']} (confidence {e['schema_match']['confidence']})  "
              f"articulation={e['articulation']['type']}  hash={e['signature']['hash']}")


if __name__ == "__main__":
    main()