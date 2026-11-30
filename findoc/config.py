"""Runtime configuration.

Values come from (in order of precedence): environment variables prefixed with
``FINDOC_``, a local ``.env`` file, then the defaults below.
"""

# Postpone evaluation of type hints.
from __future__ import annotations

# lru_cache makes get_settings() build the settings only once.
from functools import lru_cache

# Paths for files and folders.
from pathlib import Path

# Field adds defaults and descriptions to settings.
from pydantic import Field

# BaseSettings reads values from environment variables and .env automatically.
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Read FINDOC_* variables and a .env file; ignore unknown variables.
    model_config = SettingsConfigDict(env_prefix="FINDOC_", env_file=".env", extra="ignore")

    # General
    # How much to log: DEBUG, INFO, WARNING...
    log_level: str = "INFO"
    # Where results (JSON, images) are written.
    output_dir: Path = Path("outputs")
    # Hardware for neural networks.
    device: str = Field(default="auto", description="'auto', 'cpu' or 'cuda'")

    # Capture / quality (Phase 1)
    # Large photos are shrunk so their longest side is at most this many pixels.
    max_side_px: int = 2000
    blur_threshold: float = 100.0  # variance of Laplacian below this = blurry
    min_coverage: float = 0.25  # document area / frame area (cheques are long and thin)

    # Learned page detection (Phase 4): "auto" uses the model if the file exists, "off" never
    segmentation: str = "auto"
    # Path of the exported U-Net.
    segmenter_model: Path = Path("models/docseg.onnx")

    # 3D reconstruction of video input (Phase 5): "auto" or "off"
    recon3d: str = "auto"
    # Camera focal length in pixels at the video's resolution (from `findoc calibrate`); None =
    # estimate it from the video (less accurate: see the Phase 5 guide)
    focal_px: float | None = None

    # Cheques (Phase 2)
    # Folder of custom cheque templates (real banks: kept local, git-ignored). They are added
    # to the twelve built-in fictional banks.
    templates_dir: Path | None = Path("data/templates")
    # Keypoint detector used to match a cheque to its bank template.
    feature_method: str = "sift"  # "sift" or "orb"

    # Invoices (Phase 7): document-type model, LayoutLMv3 model folder, which extractor to use
    # ("auto" = LayoutLMv3 when its model folder exists, else rules; "rules"; "layoutlmv3")
    doctype_model: Path = Path("models/doctype.pkl")
    invoice_model: Path = Path("models/invoice_layoutlmv3")
    invoice_extractor: str = "auto"

    # Video (Phase 3)
    video_max_frames: int = 180  # frames kept for tracking (evenly subsampled)
    video_track_side: int = 960  # longest side of frames used for tracking
    keyframe_min_view_change: float = 0.008  # projective shape change between keyframes
    keyframe_max: int = 25

    # Risk score (Phase 6): bands, and per-check points overriding findoc.fraud.risk.POINTS,
    # e.g. FINDOC_RISK_POINTS='{"DATE_POSTDATED": 40}'
    # Tamper detection (Phase 6): "auto" or "off"; model from `findoc tamper train`
    tamper: str = "auto"
    # Duplicate index (Phase 6): folder of indexed cheques (private: derived from real cheques)
    duplicate_index: Path = Path("data/index")
    # Reference signatures per account (Phase 6; private)
    signatures_dir: Path = Path("data/signatures")
    # The trained tamper classifier.
    tamper_model: Path = Path("models/tamper.pkl")
    # Score at or above this is Medium (send to a person).
    risk_medium: int = 30
    # Score at or above this is High.
    risk_high: int = 70
    # Per-check point overrides (empty = use the defaults in risk.py).
    risk_points: dict[str, float] = Field(default_factory=dict)


# Cached: every caller shares one Settings object (tests clear the cache to change it).
@lru_cache
def get_settings() -> Settings:
    # Build the settings from environment, .env and defaults.
    return Settings()
