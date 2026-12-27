"""An experimental, source-grouped DFDC baseline using only visual features."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from frameFilter import sample_frames, select_clips


def features(path):
    rows = []
    for _, frame in sample_frames(path, 10, 3):
        thumb = cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ycc = cv2.cvtColor(thumb, cv2.COLOR_BGR2YCrCb)
        edge = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        residual = gray - cv2.GaussianBlur(gray, (5, 5), 1.0)
        rows.append([gray.mean(), gray.std(), edge.mean(), edge.std(),
                     np.percentile(edge, 95), residual.std(),
                     ycc[:, :, 1].std(), ycc[:, :, 2].std()])
    if len(rows) != 3:
        raise ValueError("A clip must have at least 21 decodable frames")
    return np.concatenate([np.mean(rows, axis=0), np.std(rows, axis=0)])


def pairs(source):
    meta, clips, _ = select_clips(source, 10**9)
    originals = {v.name: v for v in clips if meta[v.name]["label"] == "REAL"}
    variants = defaultdict(list)
    for clip in clips:
        entry = meta[clip.name]
        if entry["label"] == "FAKE" and entry.get("original") in originals:
            variants[entry["original"]].append(clip)
    # Use one variant per source to avoid overweighting prolific groups.
    return [(originals[name], min(variants[name])) for name in sorted(variants)]


def collect(source, dest):
    groups = pairs(source)
    if len(groups) < 5:
        raise ValueError("Need five original clips with matching variants")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        x = np.stack(list(pool.map(features, [v for pair in groups for v in pair])))
    np.savez(dest, x=x)
    print(f"{len(groups)} groups, {len(x)} clips")


def fit(cache, model):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.load(cache, allow_pickle=False)["x"]
    y = np.arange(len(x)) % 2
    groups = np.arange(len(x)) // 2
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    prob = np.zeros(len(y))
    for train, valid in GroupKFold(5).split(x, y, groups):
        pipe.fit(x[train], y[train])
        prob[valid] = pipe.predict_proba(x[valid])[:, 1]
    pred = prob >= .5
    print(json.dumps(dict(clips=len(y), groups=len(x)//2,
                          balanced_accuracy=balanced_accuracy_score(y, pred),
                          roc_auc=roc_auc_score(y, prob),
                          confusion_matrix=confusion_matrix(y, pred).tolist())))
    pipe.fit(x, y)
    scale, clf = pipe.steps[0][1], pipe.steps[1][1]
    weights = clf.coef_[0] / scale.scale_
    model.write_text(json.dumps(dict(weights=weights.tolist(),
                                     bias=float(clf.intercept_[0] - weights @ scale.mean_))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "fit", "score"])
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        collect(args.source, args.dest)
    elif args.action == "fit":
        fit(args.source, args.dest)
    else:
        model = json.loads(args.source.read_text())
        logit = features(args.dest) @ np.asarray(model["weights"]) + model["bias"]
        print(f"Experimental FAKE score: {1/(1+np.exp(-np.clip(logit,-50,50))):.4f}")


if __name__ == "__main__":
    main()
