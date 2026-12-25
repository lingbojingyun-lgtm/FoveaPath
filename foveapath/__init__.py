"""FoveaPath: Physics-First From-Scratch Pretraining for Subcellular Spatial Pathology."""

from .model import (
    AdaLNScaleModulator,
    DINOPrototypeHead,
    ViTS16ScratchBranch,
    extract_foveapath_embs,
    load_foveapath_checkpoint,
)
from .losses import (
    PairedFIFOQueue,
    area_pooled_scale_coord_loss,
    coord_subgrid_patch_loss_vit16,
    curriculum_geom_weight,
    dino_center_sharpen,
    koleo_loss,
    normalize_imagenet_gpu,
    sample_small_block_masks,
    single_slide_gram_renyi2_hinge,
    split_macro_micro_768,
    strong_pathology_photo_aug,
    within_and_cross_infonce,
    within_slide_leak_hinge,
)

__version__ = "1.0.0"

__all__ = [
    "AdaLNScaleModulator",
    "DINOPrototypeHead",
    "PairedFIFOQueue",
    "ViTS16ScratchBranch",
    "area_pooled_scale_coord_loss",
    "coord_subgrid_patch_loss_vit16",
    "curriculum_geom_weight",
    "dino_center_sharpen",
    "extract_foveapath_embs",
    "koleo_loss",
    "load_foveapath_checkpoint",
    "normalize_imagenet_gpu",
    "sample_small_block_masks",
    "single_slide_gram_renyi2_hinge",
    "split_macro_micro_768",
    "strong_pathology_photo_aug",
    "within_and_cross_infonce",
    "within_slide_leak_hinge",
]
