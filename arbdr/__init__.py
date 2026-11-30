from arbdr.model import (
    GRID_SIZE,
    IMG_SIZE,
    ArbDRNet,
    UVDocnet,
    count_parameters,
    load_arbdr_model,
)
from arbdr.geometry import (
    bilinear_unwarping,
    bilinear_unwarping_with_mask,
    compose_grids,
    convert_grid_to_original_affine,
    convert_grid_to_original_perspective,
    interpolate_sparse_points,
    make_base_grid,
    rec_affine_from_grid,
    rec_affine_from_grid_no_mask,
    rec_perspective_from_grid,
    rec_similarity_from_grid,
)
from arbdr.stopping import (
    compute_line_entropy,
    detect_axis_aligned_lines,
    extract_reference_lines,
    filter_lines_by_mask,
)

try:
    from arbdr.losses import ArbDRLoss
except ImportError:
    ArbDRLoss = None

__all__ = [
    "IMG_SIZE",
    "GRID_SIZE",
    "ArbDRNet",
    "UVDocnet",
    "load_arbdr_model",
    "count_parameters",
    "bilinear_unwarping",
    "bilinear_unwarping_with_mask",
    "make_base_grid",
    "rec_affine_from_grid",
    "rec_affine_from_grid_no_mask",
    "rec_similarity_from_grid",
    "rec_perspective_from_grid",
    "convert_grid_to_original_affine",
    "convert_grid_to_original_perspective",
    "compose_grids",
    "interpolate_sparse_points",
    "detect_axis_aligned_lines",
    "filter_lines_by_mask",
    "compute_line_entropy",
    "extract_reference_lines",
    "ArbDRLoss",
]
