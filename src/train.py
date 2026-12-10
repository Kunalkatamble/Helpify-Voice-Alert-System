"""Train a WavLM Base Plus + Logistic Regression multilingual SOS voice classifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

from audio_utils import SAMPLE_RATE, SUPPORTED_AUDIO, load_audio
from wavlm_engine import EMBEDDING_SIZE, MODEL_NAME, load_wavlm_engine

BACKGROUND_NAMES = {
    "background",
    "normal",
    "normal_background",
    "no_sos",
    "non_sos",
    "no_command",
    "noise",
    "silence",
}

LANGUAGE_METADATA = {
    "English_SOS": {
        "language": "English",
        "native_name": "English",
        "code": "en",
        "is_sos": True,
        "keywords": ["Help!", "Save me!", "Emergency!", "SOS!"],
        "badge_color": "#ef4444",
    },
    "Kannada_SOS": {
        "language": "Kannada",
        "native_name": "ಕನ್ನಡ",
        "code": "kn",
        "is_sos": True,
        "keywords": ["ಕಾಪಾಡಿ! (Kapadi)", "ಸಹಾಯ ಮಾಡಿ! (Sahaya madi)", "ಅಮ್ಮಾ!"],
        "badge_color": "#f97316",
    },
    "Hindi_SOS": {
        "language": "Hindi",
        "native_name": "हिन्दी",
        "code": "hi",
        "is_sos": True,
        "keywords": ["बचाओ! (Bachao)", "मेरी मदद करो! (Madad karo)", "कोई बचाओ!"],
        "badge_color": "#eab308",
    },
    "Marathi_SOS": {
        "language": "Marathi",
        "native_name": "मराठी",
        "code": "mr",
        "is_sos": True,
        "keywords": ["वाचवा! (Wachwa)", "मला मदत करा! (Madat kara)", "धावा!"],
        "badge_color": "#ec4899",
    },
    "Normal_Background": {
        "language": "Ambient / Normal Speech",
        "native_name": "Safe / Non-SOS",
        "code": "bg",
        "is_sos": False,
        "keywords": ["Everyday conversation", "Ambient noise", "Silence"],
        "badge_color": "#10b981",
    },
}


def is_background_label(label: str) -> bool:
    norm = label.strip().lower().replace("-", "_").replace(" ", "_")
    return norm in BACKGROUND_NAMES


def get_label_metadata(label: str) -> dict:
    if label in LANGUAGE_METADATA:
        return LANGUAGE_METADATA[label]
    bg = is_background_label(label)
    clean_lang = label.replace("_SOS", "").replace("_", " ")
    return {
        "language": clean_lang,
        "native_name": clean_lang,
        "code": clean_lang[:2].lower(),
        "is_sos": not bg,
        "keywords": [],
        "badge_color": "#10b981" if bg else "#ef4444",
    }


def discover_data(root: Path) -> tuple[list[str], list[tuple[Path, int]]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {root}")
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(class_dirs) < 2:
        raise ValueError("Create at least two class subfolders inside the dataset folder.")
    labels: list[str] = [p.name for p in class_dirs]
    examples: list[tuple[Path, int]] = []
    for label_id, folder in enumerate(class_dirs):
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO)
        if len(files) < 3:
            raise ValueError(
                f"Class '{folder.name}' needs at least 3 audio files for train/validation/test splits; found {len(files)}."
            )
        examples.extend((path, label_id) for path in files)
    return labels, examples


_SEED_CLEAN_RE = re.compile(r"^seed_clean_(\d+)$")
_SEED_AUG_RE = re.compile(r"^seed_aug_s(\d+)_\d+$")
_REAL_AUG_RE = re.compile(r"^real_aug__(.+)__\d+$")


def _source_group_id(path: Path) -> str:
    """Map augmented derivatives to their source clip ID so splits have zero leakage."""
    stem = path.stem
    m_clean = _SEED_CLEAN_RE.match(stem)
    if m_clean:
        return f"seed_{int(m_clean.group(1)):03d}"
    m_aug = _SEED_AUG_RE.match(stem)
    if m_aug:
        return f"seed_{int(m_aug.group(1)):03d}"
    m_real = _REAL_AUG_RE.match(stem)
    if m_real:
        return m_real.group(1)
    return stem


def split_examples(examples: list[tuple[Path, int]], seed: int):
    """Create a deterministic, leak-free group-aware per-class ~70/15/15 split."""
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for class_id in sorted({label_id for _, label_id in examples}):
        items = [item for item in examples if item[1] == class_id]
        groups_map: dict[str, list[tuple[Path, int]]] = {}
        for path, lid in items:
            groups_map.setdefault(_source_group_id(path), []).append((path, lid))
        group_lists = list(groups_map.values())
        rng.shuffle(group_lists)

        total = len(items)
        target_test = max(1, round(total * 0.15))
        target_val = max(1, round(total * 0.15))

        cls_test, cls_val, cls_train = [], [], []
        for idx, grp in enumerate(group_lists):
            remaining_groups = len(group_lists) - idx
            if len(cls_test) < target_test and remaining_groups > 2:
                cls_test.extend(grp)
            elif len(cls_val) < target_val and remaining_groups > 1:
                cls_val.extend(grp)
            else:
                cls_train.extend(grp)

        # Fallback guard for tiny datasets
        if not cls_test and len(cls_train) > 2:
            cls_test.append(cls_train.pop())
        if not cls_val and len(cls_train) > 1:
            cls_val.append(cls_train.pop())

        test.extend(cls_test)
        validation.extend(cls_val)
        train.extend(cls_train)

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    return train, validation, test


def cache_key(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = f"{MODEL_NAME}|{SAMPLE_RATE}|{EMBEDDING_SIZE}|{digest}"
    return hashlib.sha256(meta.encode("utf-8")).hexdigest()


def build_embedding_table(examples, cache_file: Path, engine, batch_size: int) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = joblib.load(cache_file) if cache_file.exists() else {}
    keyed = [(path, label, cache_key(path)) for path, label in examples]
    pending = [(path, label, key) for path, label, key in keyed if key not in cache]
    print(f"WavLM features ({engine.backend_name}): {len(examples) - len(pending)} cached, {len(pending)} to extract.")
    t0 = time.perf_counter()
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        waveforms = [load_audio(path) for path, _, _ in batch]
        vectors = engine.encode_waveforms(waveforms)
        for (_, _, key), vector in zip(batch, vectors):
            cache[key] = vector
        if ((start // batch_size) + 1) % 5 == 0 or (start + len(batch)) >= len(pending):
            joblib.dump(cache, cache_file)
        done = min(start + len(batch), len(pending))
        elapsed = time.perf_counter() - t0
        rate = done / max(elapsed, 1e-3)
        print(f"  Extracted {done}/{len(pending)} recordings ({rate:.1f} clips/sec)")
    return {str(path.resolve()): cache[key] for path, _, key in keyed}


def arrays(items, table: dict[str, np.ndarray]):
    X = np.stack([table[str(path.resolve())] for path, _ in items])
    y = np.asarray([label for _, label in items], dtype=np.int64)
    return X, y


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("segoeui.ttf", "arial.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_reports_png(output_dir: Path, labels: list[str], selection: list[dict], final_metrics: dict, matrix: np.ndarray):
    """Render clean dark-mode PNG evaluation plots using Pillow."""
    # 1. Confusion Matrix PNG
    n = len(labels)
    cell = 96
    pad_left, pad_top, pad_right, pad_bottom = 210, 90, 60, 110
    width = pad_left + n * cell + pad_right
    height = pad_top + n * cell + pad_bottom
    img = Image.new("RGB", (width, height), (13, 17, 28))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(22)
    label_font = _load_font(15)
    num_font = _load_font(20)

    draw.text((28, 26), "Helpify — Held-Out Test Confusion Matrix", fill=(241, 245, 249), font=title_font)
    max_val = max(1, int(matrix.max()))

    for r in range(n):
        short_r = labels[r].replace("_", " ")
        draw.text((22, pad_top + r * cell + cell // 2 - 10), short_r, fill=(203, 213, 225), font=label_font)
        for c in range(n):
            val = int(matrix[r, c])
            ratio = val / max_val
            if r == c:
                bg = (
                    int(18 + 20 * ratio),
                    int(35 + 145 * ratio),
                    int(55 + 95 * ratio),
                )
            else:
                bg = (
                    int(22 + 195 * ratio),
                    int(28 + 30 * ratio),
                    int(42 + 30 * ratio),
                )
            x0 = pad_left + c * cell + 3
            y0 = pad_top + r * cell + 3
            x1 = x0 + cell - 6
            y1 = y0 + cell - 6
            draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=bg, outline=(45, 55, 78), width=1)
            txt = str(val)
            bbox = draw.textbbox((0, 0), txt, font=num_font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(((x0 + x1 - tw) / 2, (y0 + y1 - th) / 2 - 2), txt, fill=(255, 255, 255), font=num_font)

    for c in range(n):
        short_c = labels[c].replace("_SOS", "").replace("Normal_Background", "Normal")
        bbox = draw.textbbox((0, 0), short_c, font=label_font)
        tw = bbox[2] - bbox[0]
        cx = pad_left + c * cell + (cell - tw) / 2
        draw.text((cx, pad_top + n * cell + 18), short_c, fill=(203, 213, 225), font=label_font)

    draw.text((pad_left, height - 38), "Predicted Class", fill=(148, 163, 184), font=label_font)
    img.save(output_dir / "confusion_matrix.png")

    # 2. Split Accuracy & Log Loss Summary PNG
    s_img = Image.new("RGB", (860, 420), (13, 17, 28))
    s_draw = ImageDraw.Draw(s_img)
    s_draw.text((28, 24), "Helpify — Accuracy & Log Loss Across Splits", fill=(241, 245, 249), font=title_font)
    splits = ["train", "validation", "test"]
    colors = [(59, 130, 246), (16, 185, 129), (245, 158, 11)]
    for i, sp in enumerate(splits):
        acc = final_metrics[sp]["accuracy"]
        bx0 = 70 + i * 110
        by1 = 340
        bh = int(220 * acc)
        s_draw.rounded_rectangle([bx0, by1 - bh, bx0 + 72, by1], radius=8, fill=colors[i])
        s_draw.text((bx0 + 8, by1 - bh - 26), f"{acc:.1%}", fill=(241, 245, 249), font=label_font)
        s_draw.text((bx0 + 8, by1 + 12), sp.title(), fill=(148, 163, 184), font=label_font)

    max_loss = max(0.05, max(final_metrics[sp]["log_loss"] for sp in splits) * 1.2)
    for i, sp in enumerate(splits):
        loss = final_metrics[sp]["log_loss"]
        bx0 = 470 + i * 110
        by1 = 340
        bh = max(6, int(220 * (loss / max_loss)))
        s_draw.rounded_rectangle([bx0, by1 - bh, bx0 + 72, by1], radius=8, fill=colors[i])
        s_draw.text((bx0 + 4, by1 - bh - 26), f"{loss:.4f}", fill=(241, 245, 249), font=label_font)
        s_draw.text((bx0 + 8, by1 + 12), sp.title(), fill=(148, 163, 184), font=label_font)

    s_draw.text((70, 74), "Classification Accuracy", fill=(203, 213, 225), font=label_font)
    s_draw.text((470, 74), "Cross-Entropy Log Loss", fill=(203, 213, 225), font=label_font)
    s_img.save(output_dir / "accuracy_loss_summary.png")

    # 3. Validation Model Search PNG
    v_img = Image.new("RGB", (980, 390), (13, 17, 28))
    v_draw = ImageDraw.Draw(v_img)
    v_draw.text((28, 24), "Model & Regularization Validation Selection", fill=(241, 245, 249), font=title_font)
    pts_acc = []
    pts_loss = []
    shown = selection[:8]
    max_vl = max(0.05, max(r["validation_log_loss"] for r in shown) * 1.15)
    step_x = max(90, int(820 / max(1, len(shown) - 1))) if len(shown) > 1 else 150
    for idx, row in enumerate(shown):
        px = 70 + idx * step_x
        py_acc = 300 - int(200 * row["validation_accuracy"])
        py_loss = 300 - int(200 * (row["validation_log_loss"] / max_vl))
        pts_acc.append((px, py_acc))
        pts_loss.append((px, py_loss))
        tag = str(row.get("name", f"C={row.get('C', '?')}"))[:11]
        v_draw.text((px - 26, 322), tag, fill=(148, 163, 184), font=_load_font(12))
        v_draw.text((px - 22, py_acc - 24), f"{row['validation_accuracy']:.1%}", fill=(52, 211, 153), font=_load_font(13))
    if len(pts_acc) > 1:
        v_draw.line(pts_acc, fill=(52, 211, 153), width=3)
        v_draw.line(pts_loss, fill=(245, 158, 11), width=3)
    for px, py in pts_acc:
        v_draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(52, 211, 153))
    for px, py in pts_loss:
        v_draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(245, 158, 11))
    v_draw.text((620, 28), "Green: Val Accuracy | Amber: Val Log Loss", fill=(203, 213, 225), font=label_font)
    v_img.save(output_dir / "validation_accuracy_loss.png")


def evaluate(classifier, X: np.ndarray, y: np.ndarray, class_ids: np.ndarray) -> dict:
    probs = np.asarray(classifier.predict_proba(X), dtype=np.float64)
    row_sums = np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    probs = probs / row_sums
    return {
        "accuracy": float(accuracy_score(y, probs.argmax(axis=1))),
        "log_loss": float(log_loss(y, probs, labels=class_ids)),
    }


def train_pipeline(
    data_dir: str | Path = "data",
    output_dir: str | Path = "models/sos_wavlm",
    feature_batch_size: int = 8,
    seed: int = 42,
    force_features: bool = False,
    engine=None,
) -> dict:
    """Run full WavLM + LogisticRegression training pipeline and return training report."""
    random.seed(seed)
    np.random.seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_file = out_path / "wavlm_embedding_cache.joblib"
    if force_features and cache_file.exists():
        cache_file.unlink()

    labels, examples = discover_data(Path(data_dir))
    train_items, val_items, test_items = split_examples(examples, seed)
    print(f"Classes ({len(labels)}): {', '.join(labels)}")
    print(f"Clips: {len(examples)} total | {len(train_items)} train | {len(val_items)} val | {len(test_items)} test")

    wavlm_engine = engine or load_wavlm_engine()
    table = build_embedding_table(examples, cache_file, wavlm_engine, feature_batch_size)

    X_train, y_train = arrays(train_items, table)
    X_val, y_val = arrays(val_items, table)
    X_test, y_test = arrays(test_items, table)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    class_ids = np.arange(len(labels))

    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")
    candidates: list[tuple[str, float, callable]] = []
    for c_value in (0.1, 0.5, 1.0, 5.0):
        candidates.append((
            f"LR_C={c_value:g}",
            c_value,
            lambda c=c_value: LogisticRegression(
                C=c, max_iter=2500, class_weight="balanced", solver="lbfgs", random_state=seed
            ),
        ))
    for c_value in (2.0, 3.0, 5.0, 8.0):
        candidates.append((
            f"SVC_C={c_value:g}",
            c_value,
            lambda c=c_value: SVC(
                C=c, kernel="rbf", probability=True, class_weight="balanced", random_state=seed
            ),
        ))
        candidates.append((
            f"L2SVC_C={c_value:g}",
            c_value,
            lambda c=c_value: make_pipeline(
                Normalizer(norm="l2"),
                SVC(C=c, kernel="rbf", probability=True, class_weight="balanced", random_state=seed),
            ),
        ))
    for alpha_val in (0.5, 1.5):
        candidates.append((
            f"MLP_a={alpha_val:g}",
            alpha_val,
            lambda a=alpha_val: make_pipeline(
                Normalizer(norm="l2"),
                MLPClassifier(
                    hidden_layer_sizes=(256, 64),
                    alpha=a,
                    early_stopping=True,
                    validation_fraction=0.12,
                    n_iter_no_change=15,
                    max_iter=400,
                    random_state=seed,
                ),
            ),
        ))

    selection = []
    best_by_family: dict[str, tuple[tuple[float, float], callable]] = {}
    for name, param_val, factory in candidates:
        candidate = factory()
        candidate.fit(X_train_s, y_train)
        metrics = evaluate(candidate, X_val_s, y_val, class_ids)
        score_key = (metrics["accuracy"], -metrics["log_loss"])
        family = name.split("_")[0]
        if family not in best_by_family or score_key > best_by_family[family][0]:
            best_by_family[family] = (score_key, factory)
        selection.append({
            "name": name,
            "C": param_val,
            "validation_accuracy": metrics["accuracy"],
            "validation_log_loss": metrics["log_loss"],
            "_factory": factory,
        })
        print(f"  {name:14s} | val accuracy {metrics['accuracy']:.1%} | val log loss {metrics['log_loss']:.4f}")

    # Evaluate soft-voting ensembles combining top families
    ens_svc_lr_factory = lambda: VotingClassifier(
        estimators=[
            ("lr", best_by_family["LR"][1]()),
            ("svc", best_by_family["SVC"][1]()),
            ("l2svc", best_by_family["L2SVC"][1]()),
        ],
        voting="soft",
    )
    ens_svc_lr = ens_svc_lr_factory()
    ens_svc_lr.fit(X_train_s, y_train)
    ens_svc_lr_metrics = evaluate(ens_svc_lr, X_val_s, y_val, class_ids)
    selection.append({
        "name": "SVC+LR",
        "C": 1.0,
        "validation_accuracy": ens_svc_lr_metrics["accuracy"],
        "validation_log_loss": ens_svc_lr_metrics["log_loss"],
        "_factory": ens_svc_lr_factory,
    })
    print(f"  {'SVC+LR':14s} | val accuracy {ens_svc_lr_metrics['accuracy']:.1%} | val log loss {ens_svc_lr_metrics['log_loss']:.4f}")

    ens_factory = lambda: VotingClassifier(
        estimators=[
            ("lr", best_by_family["LR"][1]()),
            ("svc", best_by_family["SVC"][1]()),
            ("l2svc", best_by_family["L2SVC"][1]()),
            ("mlp", best_by_family["MLP"][1]()),
        ],
        voting="soft",
    )
    ens_model = ens_factory()
    ens_model.fit(X_train_s, y_train)
    ens_metrics = evaluate(ens_model, X_val_s, y_val, class_ids)
    selection.append({
        "name": "Ensemble",
        "C": 1.0,
        "validation_accuracy": ens_metrics["accuracy"],
        "validation_log_loss": ens_metrics["log_loss"],
        "_factory": ens_factory,
    })
    print(f"  {'Ensemble':14s} | val accuracy {ens_metrics['accuracy']:.1%} | val log loss {ens_metrics['log_loss']:.4f}")

    best_index = max(
        range(len(selection)),
        key=lambda i: (selection[i]["validation_accuracy"], -selection[i]["validation_log_loss"]),
    )
    best_entry = selection[best_index]
    best_name = best_entry["name"]
    best_c = best_entry["C"]
    print(f"Selected best model: {best_name}")

    X_fit = np.concatenate((X_train, X_val), axis=0)
    y_fit = np.concatenate((y_train, y_val), axis=0)
    final_scaler = StandardScaler().fit(X_fit)
    classifier = best_entry["_factory"]()
    classifier.fit(final_scaler.transform(X_fit), y_fit)

    for row in selection:
        row.pop("_factory", None)

    selected_val = selection[best_index]
    final_metrics = {
        "train": evaluate(classifier, final_scaler.transform(X_train), y_train, class_ids),
        "validation": {
            "accuracy": selected_val["validation_accuracy"],
            "log_loss": selected_val["validation_log_loss"],
        },
        "test": evaluate(classifier, final_scaler.transform(X_test), y_test, class_ids),
    }

    test_probs = classifier.predict_proba(final_scaler.transform(X_test))
    test_preds = test_probs.argmax(axis=1)
    for idx, (path, true_lid) in enumerate(test_items):
        pred_lid = int(test_preds[idx])
        if pred_lid != true_lid:
            print(f"  [Test Miss] {path.name}: true={labels[true_lid]} -> pred={labels[pred_lid]} ({test_probs[idx, pred_lid]:.1%})")
    cm = confusion_matrix(y_test, test_preds, labels=list(range(len(labels))))
    cls_report = classification_report(
        y_test, test_preds, labels=list(range(len(labels))), target_names=labels, output_dict=True, zero_division=0
    )

    label_meta = {lbl: get_label_metadata(lbl) for lbl in labels}
    per_class_counts = {
        lbl: sum(1 for _, lid in examples if lid == idx) for idx, lbl in enumerate(labels)
    }

    joblib.dump(
        {
            "scaler": final_scaler,
            "classifier": classifier,
            "labels": labels,
            "label_metadata": label_meta,
            "feature_model": MODEL_NAME,
            "embedding_size": EMBEDDING_SIZE,
            "sample_rate": SAMPLE_RATE,
        },
        out_path / "audio_classifier.joblib",
    )
    (out_path / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")

    report = {
        "project": "Helpify — Multilingual Emergency Voice Alert System",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "feature_model": MODEL_NAME,
        "backend": wavlm_engine.backend_name,
        "embedding_size": EMBEDDING_SIZE,
        "embedding_method": "concatenated temporal mean and standard deviation of last hidden states",
        "classes": labels,
        "class_metadata": label_meta,
        "class_counts": per_class_counts,
        "selected_model": best_name,
        "selected_C": best_c,
        "metrics": final_metrics,
        "per_class_test_metrics": {
            lbl: {
                "precision": round(float(cls_report[lbl]["precision"]), 4),
                "recall": round(float(cls_report[lbl]["recall"]), 4),
                "f1_score": round(float(cls_report[lbl]["f1-score"]), 4),
                "support": int(cls_report[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": cm.tolist(),
        "validation_C_search": selection,
        "split_counts": {
            "train": len(train_items),
            "validation": len(val_items),
            "test": len(test_items),
            "total": len(examples),
        },
    }
    (out_path / "training_info.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    render_reports_png(out_path, labels, selection, final_metrics, cm)

    print(f"Saved Helpify model to {out_path.resolve()}")
    print(f"Held-out test accuracy: {final_metrics['test']['accuracy']:.1%} | log loss: {final_metrics['test']['log_loss']:.4f}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train Helpify WavLM + Logistic Regression classifier.")
    parser.add_argument("--data", default="data", help="Dataset root, one immediate folder per class")
    parser.add_argument("--output", default="models/sos_wavlm", help="Where to save model, cache, and reports")
    parser.add_argument("--feature-batch-size", type=int, default=8, help="Audio clips per WavLM feature batch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-features", action="store_true", help="Recompute cached WavLM features")
    args = parser.parse_args()
    if args.feature_batch_size < 1:
        parser.error("--feature-batch-size must be positive.")
    train_pipeline(
        data_dir=args.data,
        output_dir=args.output,
        feature_batch_size=args.feature_batch_size,
        seed=args.seed,
        force_features=args.force_features,
    )


if __name__ == "__main__":
    main()
