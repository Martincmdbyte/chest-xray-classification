"""Hash local image files, group related names, and keep held-out images separate."""
import hashlib
from pathlib import Path
import re
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

def name_group(filename):
    stem = Path(filename).stem
    for pattern in (r"person[0-9]+", r"(?:NORMAL2-)?IM-[0-9]+"):
        match = re.match(pattern, stem)
        if match:
            return match[0]
    return stem

def index_images(root):
    rows = []
    for split in ["train", "test"]:
        for label, folder in enumerate(["NORMAL", "PNEUMONIA"]):
            loc = Path(root) / split / folder
            if not loc.is_dir():
                raise ValueError(f"Missing directory: {loc}")
            images = sorted(p for p in loc.iterdir() if p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png"})
            if not images:
                raise ValueError(f"No images in {loc}")
            for p in images:
                rows.append((str(p), split, label, name_group(p.name), hashlib.sha256(p.read_bytes()).hexdigest()))
    return pd.DataFrame(rows, columns=["path","split","label","group","sha256"])

def partition(frame, n_splits=5):
    if not {"label","split","group","sha256"}.issubset(frame.columns):
        raise ValueError("Missing image-manifest columns.")
    train = frame.loc[frame["split"] == "train"].copy()
    test = frame.loc[frame["split"] == "test"].copy()
    if train.empty or test.empty or train.label.nunique()!=2 or test.label.nunique()!=2:
        raise ValueError("Both supplied partitions need both classes.")
    conflict = frame.groupby("sha256").label.nunique()
    conflicts = set(conflict.index[conflict.gt(1)])
    if conflicts.intersection(test.sha256):
        raise ValueError("The supplied test set contains an image with contradictory labels; resolve it first.")
    # Remove matching filename groups and exact image copies before making folds.
    groups_in_test = train["group"].isin(test["group"])
    bytes_to_skip = set(test["sha256"]) | conflicts
    bytes_match = train["sha256"].isin(bytes_to_skip)
    eligible = train.loc[~groups_in_test & ~bytes_match]
    eligible = eligible.drop_duplicates("sha256").reset_index(drop=True)
    fold = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=417)
    fit_rows, validation_rows = next(fold.split(eligible, eligible.label, groups=eligible.group))
    fit = eligible.iloc[fit_rows].copy()
    valid = eligible.iloc[validation_rows].copy()
    for left, right in [(fit, valid), (fit, test), (valid, test)]:
        shared_groups = set(left.group) & set(right.group)
        shared_bytes = set(left.sha256) & set(right.sha256)
        if shared_groups or shared_bytes:
            raise ValueError("Image bytes or proxy groups cross a split boundary.")
    for part in [fit,valid]:
        if part.label.nunique()!=2:
            raise ValueError("Grouped split omitted a class; this sample cannot support the evaluation.")
    return fit, valid, test
