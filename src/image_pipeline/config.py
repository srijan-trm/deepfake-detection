"""Centralized path configuration for the image pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WEIGHTS_DIR = PROJECT_ROOT / "weights"
GFPGAN_MODEL_PATH = WEIGHTS_DIR / "GFPGANv1.4.pth"

GFPGAN_DIR = PROJECT_ROOT / "gfpgan"
GFPGAN_WEIGHTS_DIR = GFPGAN_DIR / "weights"

SOURCE_ROOT = PROJECT_ROOT / "data" / "image" / "source"
DATA_ROOT = SOURCE_ROOT / "real_vs_fake" / "real-vs-fake"

OUTPUT_ROOT = PROJECT_ROOT / "data" / "image" / "outputs"
DEG_ROOT = OUTPUT_ROOT / "deg"
META_CSV = OUTPUT_ROOT / "metadata.csv"
