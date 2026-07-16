from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from model_utils import FastBioPipelineTransformer, PlattProbabilityCalibrator
from train_combined_calibrated import (
    DEFAULT_TRAIN_LABELS_PATH,
    DEFAULT_TRAIN_MATRIX_PATH,
    DEFAULT_VALIDATION_LABELS_PATH,
    DEFAULT_VALIDATION_MATRIX_PATH,
    build_threshold_report,
    choose_threshold,
    load_split,
)
from train_external_augmented import align_to_base_gene_columns, load_dataset_manifest, load_external_dataset

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover - clear runtime message for missing optional dependency.
    raise SystemExit(
        "PyTorch가 필요합니다. Python 3.11 환경에서 `/usr/local/bin/pip3.11 install torch`를 실행하세요."
    ) from exc


DEFAULT_OUTPUT_PATH = Path("torch_deep_lung_cancer_models.joblib")
DEFAULT_VALIDATION_REPORT_PATH = Path("torch_deep_validation_report.csv")
DEFAULT_EXTERNAL_REPORT_PATH = Path("torch_deep_external_validation_report.csv")
DEFAULT_PREDICTIONS_PATH = Path("torch_deep_external_predictions.csv")
DEFAULT_DATASET_MANIFEST_PATH = Path("external_datasets_manifest.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


class TorchCNN(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x.unsqueeze(1))
        pooled = torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)
        return self.head(pooled).squeeze(1)


class TorchTransformer(nn.Module):
    def __init__(self, n_features: int, d_model: int = 32, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.value_projection = nn.Linear(1, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, n_features, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=96,
            dropout=0.15,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.value_projection(x.unsqueeze(-1)) + self.position_embedding
        encoded = self.encoder(tokens)
        pooled = torch.cat([encoded.mean(dim=1), encoded.amax(dim=1)], dim=1)
        return self.head(pooled).squeeze(1)


@dataclass
class TorchModelBundle:
    model_kind: str
    model_state: dict[str, torch.Tensor]
    selected_features: list[str]
    mean: np.ndarray
    scale: np.ndarray
    calibrator: PlattProbabilityCalibrator
    threshold: float
    training_history: list[dict[str, float]]


def prepare_tensor(x: pd.DataFrame, selected_features: list[str], mean: np.ndarray, scale: np.ndarray) -> torch.Tensor:
    aligned = x[selected_features].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    return torch.tensor((aligned - mean) / scale, dtype=torch.float32)


def train_one_model(
    model_kind: str,
    train_x: pd.DataFrame,
    train_y: pd.Series,
    validation_x: pd.DataFrame,
    validation_y: pd.Series,
    selected_features: list[str],
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[TorchModelBundle, np.ndarray]:
    set_seed(seed)
    raw_train = train_x[selected_features].to_numpy(dtype=np.float32)
    mean = raw_train.mean(axis=0)
    scale = raw_train.std(axis=0)
    scale[scale == 0] = 1.0

    y_array = train_y.to_numpy(dtype=np.float32)
    train_idx, early_idx = train_test_split(
        np.arange(len(train_y)),
        test_size=0.15,
        stratify=train_y,
        random_state=seed,
    )
    x_tensor = prepare_tensor(train_x, selected_features, mean, scale)
    y_tensor = torch.tensor(y_array, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(x_tensor[train_idx], y_tensor[train_idx]),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    early_x = x_tensor[early_idx]
    early_y = y_tensor[early_idx]

    model = TorchCNN(len(selected_features)) if model_kind == "cnn" else TorchTransformer(len(selected_features))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    positive = float(y_tensor[train_idx].sum())
    negative = float(len(train_idx) - positive)
    pos_weight = torch.tensor([negative / max(positive, 1.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_state = None
    best_loss = float("inf")
    stale_epochs = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_y)

        model.eval()
        with torch.no_grad():
            early_loss = float(criterion(model(early_x), early_y).item())
        train_loss = running_loss / len(train_idx)
        history.append({"epoch": float(epoch), "train_loss": train_loss, "early_loss": early_loss})
        if early_loss < best_loss - 1e-5:
            best_loss = early_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    validation_probability = predict_torch_probability(model, validation_x, selected_features, mean, scale)
    calibrator = PlattProbabilityCalibrator().fit(validation_probability, validation_y)
    calibrated_validation_probability = calibrator.predict(validation_probability)
    threshold_report = build_threshold_report(validation_y, calibrated_validation_probability)
    selected_threshold = choose_threshold(threshold_report, minimum_sensitivity=0.90)

    bundle = TorchModelBundle(
        model_kind=model_kind,
        model_state={key: value.cpu() for key, value in model.state_dict().items()},
        selected_features=selected_features,
        mean=mean,
        scale=scale,
        calibrator=calibrator,
        threshold=float(selected_threshold["threshold"]),
        training_history=history,
    )
    return bundle, calibrated_validation_probability


def predict_torch_probability(
    model: nn.Module,
    x: pd.DataFrame,
    selected_features: list[str],
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(prepare_tensor(x, selected_features, mean, scale))
        return torch.sigmoid(logits).cpu().numpy()


def load_model_from_bundle(bundle: TorchModelBundle) -> nn.Module:
    model = TorchCNN(len(bundle.selected_features)) if bundle.model_kind == "cnn" else TorchTransformer(len(bundle.selected_features))
    model.load_state_dict(bundle.model_state)
    model.eval()
    return model


def metrics_row(dataset: str, model_name: str, y: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, object]:
    predicted = probability >= threshold / 100
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    roc_auc = roc_auc_score(y, probability) if y.nunique() == 2 else np.nan
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "dataset": dataset,
        "model": model_name,
        "samples": int(len(y)),
        "positive_samples": int(y.sum()),
        "normal_samples": int((y == 0).sum()),
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y, predicted)), 4),
        "roc_auc": round(float(roc_auc), 4) if not np.isnan(roc_auc) else np.nan,
        "brier": round(float(brier_score_loss(y, probability)), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def evaluate_external(
    bundles: dict[str, TorchModelBundle],
    dataset_names: list[str],
    manifest_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    datasets = load_dataset_manifest(manifest_path)
    rows = []
    prediction_rows = []
    for dataset_name in dataset_names:
        external_x, external_y, _ = load_external_dataset(dataset_name, datasets)
        for model_name, bundle in bundles.items():
            model = load_model_from_bundle(bundle)
            aligned_x = align_to_base_gene_columns(external_x, pd.Index(bundle.selected_features))
            missing = [gene for gene in bundle.selected_features if gene not in aligned_x.columns]
            if missing:
                preview = ", ".join(missing[:5])
                raise ValueError(f"{dataset_name}에 {model_name} marker가 없습니다: {preview}")
            raw_probability = predict_torch_probability(model, aligned_x, bundle.selected_features, bundle.mean, bundle.scale)
            probability = bundle.calibrator.predict(raw_probability)
            rows.append(metrics_row(dataset_name, model_name, external_y, probability, bundle.threshold))
            for patient_id, truth, prob in zip(aligned_x.index, external_y, probability):
                prediction_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model_name,
                        "patient_id": patient_id,
                        "true_label": int(truth),
                        "probability": round(float(prob), 6),
                        "threshold": float(bundle.threshold),
                        "predicted_label": int(prob >= bundle.threshold / 100),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(prediction_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch end-to-end CNN/Transformer 학습 및 외부 검증 비교")
    parser.add_argument("--train-matrix", type=Path, default=DEFAULT_TRAIN_MATRIX_PATH)
    parser.add_argument("--train-labels", type=Path, default=DEFAULT_TRAIN_LABELS_PATH)
    parser.add_argument("--validation-matrix", type=Path, default=DEFAULT_VALIDATION_MATRIX_PATH)
    parser.add_argument("--validation-labels", type=Path, default=DEFAULT_VALIDATION_LABELS_PATH)
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST_PATH)
    parser.add_argument("--external-datasets", nargs="*", default=["GSE198288_BLIND_FULL", "GSE140343_FULL"])
    parser.add_argument("--n-markers", type=int, default=100, help="up/down 각각 선택할 marker 수")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT_PATH)
    parser.add_argument("--external-report", type=Path, default=DEFAULT_EXTERNAL_REPORT_PATH)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_x, train_y, train_groups, _ = load_split(args.train_matrix, args.train_labels)
    validation_x, validation_y, _, _ = load_split(args.validation_matrix, args.validation_labels)

    selector = FastBioPipelineTransformer(n_markers=args.n_markers)
    selector.fit(train_x, train_y, sample_groups=train_groups)
    selected_features = list(selector.selected_features_)
    validation_rows = []
    bundles = {}

    for model_kind in ["cnn", "transformer"]:
        bundle, validation_probability = train_one_model(
            model_kind,
            train_x,
            train_y,
            validation_x,
            validation_y,
            selected_features,
            args.epochs,
            args.patience,
            args.batch_size,
            args.learning_rate,
            args.seed,
        )
        bundles[model_kind] = bundle
        validation_rows.append(
            metrics_row(
                "COMBINED_80_20_VALIDATION",
                model_kind,
                validation_y,
                validation_probability,
                bundle.threshold,
            )
        )

    validation_report = pd.DataFrame(validation_rows)
    validation_report.insert(2, "selected_marker_count", len(selected_features))
    validation_report.to_csv(args.validation_report, index=False, encoding="utf-8-sig")

    external_report, predictions = evaluate_external(bundles, args.external_datasets, args.dataset_manifest)
    external_report.insert(2, "selected_marker_count", len(selected_features))
    external_report.to_csv(args.external_report, index=False, encoding="utf-8-sig")
    predictions.to_csv(args.predictions, index=False, encoding="utf-8-sig")

    joblib.dump(
        {
            "kind": "torch_deep_models",
            "models": bundles,
            "selected_features": selected_features,
            "training_sources": ["COMBINED_80_20_TRAIN"],
            "validation_sources": ["COMBINED_80_20_VALIDATION"],
            "external_validation_sources": args.external_datasets,
            "notes": (
                "PyTorch end-to-end CNN and Transformer models trained on selected RNA expression markers. "
                "Combined validation is used for Platt calibration and threshold selection."
            ),
        },
        args.output,
    )

    print(f"torch 모델 저장: {args.output}")
    print(f"validation report 저장: {args.validation_report}")
    print(validation_report.to_string(index=False))
    print(f"external report 저장: {args.external_report}")
    print(external_report.to_string(index=False))
    print(f"external predictions 저장: {args.predictions}")


if __name__ == "__main__":
    main()
