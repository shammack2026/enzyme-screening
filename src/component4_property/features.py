"""Component 4 — sequence featurization (reused from Component 3).

C4 predicts an enzyme property from its sequence alone, which is the same input C3
featurizes, so the descriptor code is imported rather than duplicated: one definition of
"what a sequence looks like numerically" keeps a candidate's C3 and C4 features in step.

`enzyme_features` is this component's name for C3's `enzyme_descriptors`; the matrix
builder and the descriptor name list are re-exported unchanged.
"""

from src.component3_compatibility.features import (
    DESCRIPTOR_NAMES as FEATURE_NAMES,
    descriptor_matrix as feature_matrix,
    enzyme_descriptors as enzyme_features,
)

__all__ = ["FEATURE_NAMES", "feature_matrix", "enzyme_features"]
