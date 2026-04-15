
from __future__ import annotations

SEMANTIC_FIELDS = [
    "subtlety",
    "internalStructure",
    "calcification",
    "sphericity",
    "margin",
    "lobulation",
    "spiculation",
    "texture",
]

LABEL_FIELD = "malignancy"

SEMANTIC_CONCEPT_MEANINGS = {
    "subtlety": ["Subtlety score", "Subtlety"],
    "internalStructure": ["Internal structure"],
    "calcification": ["Calcification"],
    "sphericity": ["Sphericity"],
    "margin": ["Margin"],
    "lobulation": ["Lobular Pattern", "Lobulation"],
    "spiculation": ["Spiculation"],
    "texture": ["Texture"],
    "malignancy": ["Malignancy"],
}

XGB_HYPERPARAM_SPACE = {
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "max_depth": [2, 3, 4, 5, 6, 8, 10],
    "min_child_weight": [1, 2, 3, 5, 7, 10],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.4, 0.6, 0.8, 1.0],
    "gamma": [0.0, 0.1, 0.2, 0.5, 1.0],
    "reg_alpha": [0.0, 1e-3, 1e-2, 0.1, 1.0],
    "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    "n_estimators": [100, 150, 200, 300, 500, 800],
}

MODEL_ORDER = ["LG", "SVM", "KNN", "NB", "DT", "RF", "MLP", "XGB"]
FEATURE_SELECTOR_ORDER = ["CHSQ", "MUIF", "ANOVA", "RELF", "MRMR"]

NON_FEATURE_COLUMNS = {
    "sample_id",
    "patient_id",
    "study_instance_uid",
    "source_series_uid",
    "seg_series_uid",
    "sr_series_uid",
    "nodule_id",
    "annotation_id",
    "group_id",
    "seg_path",
    "sr_path",
    "ct_file_count",
    "slice_thickness",
    "slice_spacing",
    "inconsistent_spacing",
    "missing_slices",
    "malignancy",
    "label",
    "label_text",
    "split",
    "set_name",
}
