"""Constants and error types shared by the RFD4 training driver and the predictor.

The two exception classes are tamarind-utils' run_scripts/rfd4_proteina_utils.py (@ 902329d6fde8543587ff656785029af3b68cfbf8, :150-170);
the bundle constants are run_scripts/rfd4_proteina_checkpoints.py (:13-30), re-pointed from the platform's staged copy to the copy baked
into the image from the public Hugging Face repo.
"""

from pathlib import Path


class Rfd4InputError(ValueError):
    """Raised for a setting combination the model cannot express; the message is shown to the customer as-is."""


class Rfd4ToolFailure(RuntimeError):
    """A run that failed for a reason the INPUT did not cause."""


GENERAL = "general"

# The release with its LoRA merged: nvidia/RFD4-Proteina at this Hub revision, root files config.json + model.safetensors.
# Adapters train and run on it (the denoiser and the autoencoder it was trained against are both in the bundle).
BUNDLE_REPO = "nvidia/RFD4-Proteina"
BUNDLE_REVISION = "a06e2509c7033b010fc43614e9fd840303588502"
BUNDLE_DIR = Path("/opt/rfd4-bundle")
BUNDLE_CONFIG = "config.json"
BUNDLE_WEIGHTS = "model.safetensors"
BUNDLE_WEIGHTS_SIZE = 1742660596
BUNDLE_WEIGHTS_SHA256 = "5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
ADAPTER_META = "finetune_meta.json"
RFD4_ROOT = Path("/opt/rfd4")


def bundle_problem(bundle_dir=None):
    """Why the baked bundle cannot be used, or None. Size, not just presence: a truncated copy loads far enough to fail late."""
    root = Path(bundle_dir) if bundle_dir else BUNDLE_DIR
    weights = root / BUNDLE_WEIGHTS
    if not (root / BUNDLE_CONFIG).is_file() or not weights.is_file() or weights.stat().st_size != BUNDLE_WEIGHTS_SIZE:
        return "The base model for fine-tuned models is missing from this image."
    return None
