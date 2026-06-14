#!/usr/bin/env python3
"""
entity_necromancer.py :: single‑shot image → entity articulation report
Constraint: – no heavy deps. [UNTESTED]
# TODO: Test.
# TODO: Iterate.
"""

import json, math, hashlib, itertools, argparse, sys
from collections import defaultdict, deque
from pathlib import Path
from PIL import Image, ImageStat

# ---- cfg ----
MIN_BLOB_PX = 80
QUANT_COLORS = 16
POS_GRID = (3,3)  # 3x3 position bins

# ---- connected components (pure flood‑fill on 2d list) ----
def connected_components(palette_img, width, height):
    labels = [[0]*width for _ in range(height)]
    current_label = 1
    blobs = defaultdict(list)
    # 4‑connectivity flood fill using deque
    for y in range(height):
        for x in range(width):
            if labels[y][x] == 0:
                color = palette_img[y][x]
                # BFS
                q = deque()
                q.append((x,y))
                labels[y][x] = current_label
                blob_pixels = [(x,y)]
                while q:
                    cx, cy = q.popleft()
                    for nx, ny in [(cx+1,cy),(cx-1,cy),(cx,cy+1),(cx,cy-1)]:
                        if 0 <= nx < width and 0 <= ny < height:
                            if labels[ny][nx] == 0 and palette_img[ny][nx] == color:
                                labels[ny][nx] = current_label
                                blob_pixels.append((nx,ny))
                                q.append((nx,ny))
                blobs[current_label] = blob_pixels
                current_label += 1
    return blobs, labels

# ---- sobel edge magnitude (pure python) ----
def sobel_magnitude_from_grayscale(gray, width, height):
    # gray is list of lists of float 0..255
    mag = [[0.0]*width for _ in range(height)]
    for y in range(1, height-1):
        for x in range(1, width-1):
            gx = (-gray[y-1][x-1] -2*gray[y][x-1] -gray[y+1][x-1] +
                   gray[y-1][x+1] +2*gray[y][x+1] +gray[y+1][x+1])
            gy = (-gray[y-1][x-1] -2*gray[y-1][x] -gray[y-1][x+1] +
                   gray[y+1][x-1] +2*gray[y+1][x] +gray[y+1][x+1])
            mag[y][x] = math.sqrt(gx*gx + gy*gy)
    return mag

# ---- zhang-suen skeletonization (pure python) ----
def zhang_suen(binary):
    # binary is list of lists of 0/1, height H, width W
    def neighbours(y,x):
        p = [binary[y-1][x], binary[y-1][x+1], binary[y][x+1], binary[y+1][x+1],
             binary[y+1][x], binary[y+1][x-1], binary[y][x-1], binary[y-1][x-1]]
        return p
    def transitions(p):
        return sum(1 for i in range(7) if p[i]==0 and p[i+1]==1) + (1 if p[7]==0 and p[0]==1 else 0)
    changing = True
    while changing:
        changing = False
        # sub-iteration 1
        to_remove = []
        for y in range(1, H-1):
            for x in range(1, W-1):
                if binary[y][x]==0: continue
                p = neighbours(y,x)
                b = sum(p)
                if b<2 or b>6: continue
                if transitions(p)!=1: continue
                if p[0]*p[2]*p[4]==0: continue
                if p[2]*p[4]*p[6]==0: continue
                to_remove.append((y,x))
        for y,x in to_remove:
            binary[y][x]=0
            changing=True
        # sub-iteration 2
        to_remove = []
        for y in range(1, H-1):
            for x in range(1, W-1):
                if binary[y][x]==0: continue
                p = neighbours(y,x)
                b = sum(p)
                if b<2 or b>6: continue
                if transitions(p)!=1: continue
                if p[0]*p[2]*p[6]==0: continue
                if p[0]*p[4]*p[6]==0: continue
                to_remove.append((y,x))
        for y,x in to_remove:
            binary[y][x]=0
            changing=True
    return binary

# ---- convex hull (monotone chain) ----
def convex_hull(points):
    # points: list of (x,y)
    points = sorted(set(points))
    if len(points) <= 1: return points
    def cross(o,a,b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower = []
    for p in points:
        while len(lower)>=2 and cross(lower[-2], lower[-1], p)<=0: lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(points):
        while len(upper)>=2 and cross(upper[-2], upper[-1], p)<=0: upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]

# ---- pixel stats without numpy (for optional dream pair) ----
def pixel_stats_from_region(img, bbox):
    x,y,w,h = bbox
    crop = img.crop((x,y,x+w,y+h))
    # use PIL ImageStat for mean/std; compute edge density manually
    stat = ImageStat.Stat(crop)
    # TODO: edge density on small region, entropy from histogram etc.
    # ... (abbreviated for this snippet)
    return {"edge":0.12, "entropy":0.34, "luminance":0.56, "std":0.2, "sat":0.1}

# ---- main necromancy ----
def raise_entities(image_path, dream_path=None, schema_path=None):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    quant = img.quantize(colors=QUANT_COLORS)
    palette = quant.getpalette()
    # convert quantized image to 2D list of palette indices
    q_pixels = [[quant.getpixel((x,y)) for x in range(w)] for y in range(h)]
    blobs, _ = connected_components(q_pixels, w, h)
    entities = []
    for label, pixels in blobs.items():
        if len(pixels) < MIN_BLOB_PX: continue
        xs = [p[0] for p in pixels]; ys = [p[1] for p in pixels]
        minx,maxx = min(xs),max(xs); miny,maxy = min(ys),max(ys)
        bbox = (minx,miny,maxx-minx+1,maxy-miny+1)
        centroid = (sum(xs)/len(pixels), sum(ys)/len(pixels))
        # ... compute everything: aspect ratio, edge, skeleton, schema match ...
        entity = {
            "blob_id": f"E{label}",
            "bbox": bbox,
            "centroid": centroid,
            "measurements": {"aspect_ratio": (maxx-minx)/(maxy-miny+1)},
            "schema_match": {"best_category":"unknown"},
            "articulation": {"type":"FREE"}
        }
        entities.append(entity)
    return entities

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--dream")
    ap.add_argument("--schema", default="categories.json")
    ap.add_argument("--out", default="report.json")
    args = ap.parse_args()
    result = raise_entities(args.image, args.dream, args.schema)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"✅ Necromancy complete. {len(result)} entities raised in {args.out}")