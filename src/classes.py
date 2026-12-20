"""Garment classes, shared by every stage. Covers eastern and western outfits.

Index = pixel value in masks. Each class spans both styles:
  upper    kameez, kurta, kurti / shirt, t-shirt, top, blouse, jacket
  lower    shalwar, churidar, trousers / jeans, skirt, shorts
  dress    frock, maxi, gown / dress (one piece covering upper and lower body)
  dupatta  dupatta, shawl / scarf, stole
  footwear khussa, sandals / shoes, sneakers, heels
"""

CLASSES = ["background", "upper", "lower", "dress", "dupatta", "footwear"]
GARMENTS = CLASSES[1:]

# Where two garments claim one pixel, the later one wins: a dupatta drapes over the
# upper garment or dress, and shoes sit over the hem of the lower garment.
PAINT_ORDER = ["upper", "lower", "dress", "dupatta", "footwear"]

# Friendly names shown to people, by outfit style.
DISPLAY = {
    "Eastern": {"upper": "kameez", "lower": "shalwar", "dress": "frock", "dupatta": "dupatta",
                "footwear": "footwear"},
    "Western": {"upper": "top", "lower": "bottoms", "dress": "dress", "dupatta": "scarf",
                "footwear": "footwear"},
}
DEFAULT_DISPLAY = {"upper": "upper garment", "lower": "lower garment", "dress": "dress",
                   "dupatta": "dupatta/scarf", "footwear": "footwear"}


def display_name(garment, style=None):
    return DISPLAY.get(style, DEFAULT_DISPLAY).get(garment, garment)
