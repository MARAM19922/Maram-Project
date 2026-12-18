"""COM404 CV-060: Viewpoint robustness of Hu moments vs SIFT on COIL-100.

Run: python main.py --dataset ../dataset/coil-100
The full evaluation uses all 100 objects and all 72 views per object.
"""
import argparse
import csv
import json
import platform
import re
import time
from pathlib import Path
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_ANGLES = tuple(range(0, 360, 60))
RATIO = 0.75
K = 3
NAME_PATTERN = re.compile(r"obj(\d+)__(\d+)\.png", re.IGNORECASE)
METHODS = ("Hu moments + k-NN", "SIFT + ratio test")


def discover_images(root):
    """Validate the complete official dataset and return sorted (object, angle, path)."""
    records = {}
    for path in root.rglob("*.png"):
        match = NAME_PATTERN.fullmatch(path.name)
        if match:
            key = tuple(map(int, match.groups()))
            if key in records:
                raise ValueError(f"Duplicate object/angle pair: {key}")
            records[key] = path
    expected = {(obj, angle) for obj in range(1, 101) for angle in range(0, 360, 5)}
    if set(records) != expected:
        missing = sorted(expected - set(records))
        extra = sorted(set(records) - expected)
        raise ValueError(f"Expected 7200 unique images. Found {len(records)}. "
                         f"Missing examples: {missing[:8]}; extra examples: {extra[:8]}")
    return [(obj, angle, records[obj, angle]) for obj, angle in sorted(records)]


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (128, 128):
        raise ValueError(f"Invalid image (expected 128x128 RGB): {path}")
    return image


def silhouette(image):
    """Use the known black background, then remove small disconnected regions."""
    # Estimate the nearly uniform background color from the four image borders.
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    background = np.median(border, axis=0)
    difference = np.max(np.abs(image.astype(np.float32) - background), axis=2)
    mask = (difference > 15).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8) * 255
    return mask


def hu_features(image):
    """Seven Hu invariants from binary moments, with a signed logarithm."""
    moments = cv2.moments(silhouette(image), binaryImage=True)
    hu = cv2.HuMoments(moments).flatten()
    return -np.sign(hu) * np.log10(np.maximum(np.abs(hu), 1e-30))


def hu_predict(feature, training, labels, mean, scale):
    """Euclidean k-NN with train-only standardization and deterministic voting."""
    query = (feature - mean) / scale
    distances = np.linalg.norm(training - query, axis=1)
    nearest = np.argsort(distances, kind="stable")[:K]
    votes = Counter(int(labels[i]) for i in nearest)
    highest = max(votes.values())
    # A tied vote goes to the class of the nearest of the tied neighbors.
    return next(int(labels[i]) for i in nearest if votes[int(labels[i])] == highest)


def sift_features(image, sift):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return sift.detectAndCompute(gray, None)


def ratio_matches(query, template, matcher):
    """For each query descriptor, accept its best match if it is sufficiently distinct."""
    if query is None or template is None or len(template) < 2:
        return []
    pairs = matcher.knnMatch(query, template, k=2)
    return [pair[0] for pair in pairs
            if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance]


def sift_predict(query, templates, matcher):
    """Match against each training view; choose the view with most good matches."""
    if query is None:
        return 0, 0, None
    best_label, best_count, best_index = 0, 0, None
    best_mean = float("inf")
    for i, (label, angle, path, descriptors) in enumerate(templates):
        good = ratio_matches(query, descriptors, matcher)
        count = len(good)
        if not count or count < best_count:
            continue
        mean_distance = sum(match.distance for match in good) / count
        # Only use descriptor distance to break equal-count ties.
        if count > best_count or mean_distance < best_mean:
            best_label, best_count, best_index = label, count, i
            best_mean = mean_distance
    return best_label, best_count, best_index


def angular_distance(angle):
    return min(min(abs(angle - a), 360 - abs(angle - a)) for a in TRAIN_ANGLES)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    result = []
    for distance in [None, 5, 10, 15, 20, 25, 30]:
        group = [r for r in rows if distance is None or r["angular_distance_deg"] == distance]
        if not group:
            continue
        result.append({
            "angular_distance_deg": "All" if distance is None else distance,
            "n_test": len(group),
            "hu_correct": sum(r["hu_correct"] for r in group),
            "sift_correct": sum(r["sift_correct"] for r in group),
            "hu_accuracy_pct": 100 * np.mean([r["hu_correct"] for r in group]),
            "sift_accuracy_pct": 100 * np.mean([r["sift_correct"] for r in group]),
            "hu_mean_query_ms": np.mean([r["hu_query_ms"] for r in group]),
            "sift_mean_query_ms": np.mean([r["sift_query_ms"] for r in group]),
            "sift_no_match": sum(r["sift_prediction"] == 0 for r in group),
        })
    return result


def save_charts(summary, out):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#176E89", "#D97738"]
    overall = summary[0]
    for keys, name, ylabel in [
        (("hu_accuracy_pct", "sift_accuracy_pct"), "accuracy_comparison.png", "Accuracy (%)"),
        (("hu_mean_query_ms", "sift_mean_query_ms"), "computation_time.png", "Mean query time (ms)"),
    ]:
        fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
        vals = [float(overall[key]) for key in keys]
        bars = ax.bar(["Hu + k-NN", "SIFT + ratio"], vals, color=colors, width=.52)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 110 if "accuracy" in name else max(vals)*1.20)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        fig.savefig(out / name, dpi=180)
        plt.close(fig)
    angle = summary[1:]
    if angle:
        fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
        x = [s["angular_distance_deg"] for s in angle]
        for method, key, color in zip(METHODS, ["hu_accuracy_pct", "sift_accuracy_pct"], colors):
            ax.plot(x, [s[key] for s in angle], marker="o", linewidth=2, label=method, color=color)
        ax.set(xticks=x, ylim=(0, 100), xlabel="Distance from nearest training view (degrees)",
               ylabel="Recognition accuracy (%)")
        ax.grid(alpha=.2)
        ax.legend(loc="best")
        fig.savefig(out / "accuracy_vs_angle.png", dpi=180)
        plt.close(fig)


def save_examples(test, templates, sift, matcher, out):
    """Visualize actual segmentation and the training template selected by SIFT."""
    # Fixed examples, chosen in advance: object 4 at 15 deg and object 19 at 30 deg.
    examples = [item for item in test if (item[0], item[1]) in {(4, 15), (19, 30)}]
    if not examples:
        examples = test[:2]
    fig, axes = plt.subplots(len(examples), 2, figsize=(5.5, 2.8*len(examples)), squeeze=False)
    for axrow, (label, angle, path) in zip(axes, examples):
        img = read_image(path)
        axrow[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axrow[0].set_title(f"Object {label}, {angle}°")
        axrow[1].imshow(silhouette(img), cmap="gray", vmin=0, vmax=255)
        axrow[1].set_title("Binary silhouette")
        for ax in axrow:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "segmentation.png", dpi=180)
    plt.close(fig)
    for label, angle, path in examples:
        img = read_image(path)
        kp, desc = sift_features(img, sift)
        prediction, count, idx = sift_predict(desc, templates, matcher)
        if idx is not None:
            tl, ta, tp, td = templates[idx]
            ref = read_image(tp)
            ref_kp, _ = sift_features(ref, sift)
            good = ratio_matches(desc, td, matcher)
            matched = cv2.drawMatches(img, kp, ref, ref_kp, good, None,
                                      flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
            ax.imshow(cv2.cvtColor(matched, cv2.COLOR_BGR2RGB))
            ax.set_title(f"Query object {label} ({angle}°) | predicted {prediction} ({ta}°)\n"
                         f"{count} good ratio-test matches")
            ax.axis("off")
            fig.savefig(out / "sift_matching.png", dpi=180)
            plt.close(fig)
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/coil-100"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--demo", action="store_true",
                        help="Quick demonstration on 12 fixed queries; results go into results_demo.")
    args = parser.parse_args()
    cv2.setNumThreads(1)  # fixed, single-thread timing
    cv2.setRNGSeed(0)
    out = Path("results_demo") if args.demo and args.results == Path("results") else args.results
    out.mkdir(parents=True, exist_ok=True)
    images = discover_images(args.dataset)
    train = [r for r in images if r[1] in TRAIN_ANGLES]
    test = [r for r in images if r[1] not in TRAIN_ANGLES]
    if args.demo:
        selected = {(obj, a) for obj in (4, 19) for a in (5, 10, 15, 20, 25, 30)}
        test = [r for r in test if r[:2] in selected]

    sift = cv2.SIFT_create()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    train_hu, labels, templates = [], [], []
    print(f"Train: {len(train)}; test: {len(test)}; building training features...", flush=True)
    for obj, angle, path in train:
        img = read_image(path)
        train_hu.append(hu_features(img))
        labels.append(obj)
        _, desc = sift_features(img, sift)
        templates.append((obj, angle, path, desc))
    train_hu = np.asarray(train_hu)
    labels = np.asarray(labels)
    mean = train_hu.mean(axis=0)
    scale = train_hu.std(axis=0)
    scale[scale < 1e-12] = 1.0
    train_hu = (train_hu - mean) / scale

    # Warm up library calls before recording query times.
    warm = read_image(test[0][2])
    hu_predict(hu_features(warm), train_hu, labels, mean, scale)
    _, warm_desc = sift_features(warm, sift)
    sift_predict(warm_desc, templates, matcher)
    rows = []
    wall_start = time.perf_counter()
    for i, (obj, angle, path) in enumerate(test, start=1):
        img = read_image(path)  # disk read excluded equally from both timings
        t0 = time.perf_counter()
        hp = hu_predict(hu_features(img), train_hu, labels, mean, scale)
        hu_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        _, desc = sift_features(img, sift)
        sp, matches, _ = sift_predict(desc, templates, matcher)
        sift_ms = (time.perf_counter() - t0) * 1000
        rows.append({
            "object_id": obj, "angle_deg": angle, "angular_distance_deg": angular_distance(angle),
            "hu_prediction": hp, "sift_prediction": sp,
            "hu_correct": int(hp == obj), "sift_correct": int(sp == obj),
            "hu_query_ms": hu_ms, "sift_query_ms": sift_ms, "sift_good_matches": matches,
        })
        if i % 300 == 0 or i == len(test):
            print(f"Processed {i}/{len(test)} | elapsed {time.perf_counter()-wall_start:.1f}s", flush=True)
    elapsed = time.perf_counter() - wall_start

    summary = summarize(rows)
    write_csv(out / "predictions.csv", rows)
    write_csv(out / "summary.csv", summary)
    stats = {
        "mode": "demo" if args.demo else "full", "training_images": len(train),
        "test_images": len(test), "training_angles": TRAIN_ANGLES,
        "k": K, "ratio": RATIO, "elapsed_test_loop_seconds": elapsed,
        "python_version": platform.python_version(), "opencv_version": cv2.__version__,
        "numpy_version": np.__version__, "platform": platform.platform(),
        "opencv_threads": cv2.getNumThreads(),
        "timing_scope": "Loaded image -> preprocessing/features -> prediction; excludes disk I/O and training",
        "summary": summary,
    }
    (out / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    save_charts(summary, out)
    save_examples(test, templates, sift, matcher, out)
    print(json.dumps(summary[0], indent=2), flush=True)
    print(f"Results saved in {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
