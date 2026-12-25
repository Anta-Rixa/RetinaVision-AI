import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, models
from utils import CLASS_NAMES, eval_transform, train_transform

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"


def build_model(model_name: str, num_classes: int):
    if model_name == "efficientnet_b0":
        try:
            model = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT
            )
        except Exception as e:
            raise SystemExit(
                "Gagal mengunduh bobot pretrained EfficientNet-B0. Detail: " + str(e)
            )
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, num_classes
        )
        return model

    if model_name == "resnet18":
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception as e:
            raise SystemExit(
                "Gagal mengunduh bobot pretrained ResNet-18. Detail: " + str(e)
            )
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    raise SystemExit(f"Model tidak dikenali: {model_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        choices=["efficientnet_b0", "resnet18"],
        help="Pilih arsitektur model yang akan dilatih",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0002)
    args = parser.parse_args()

    MODELS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    EXPECTED_FOLDERS = [
        "1. No DR signs",
        "2. Mild (or early) NPDR",
        "3. Moderate NPDR",
        "4. Severe NPDR",
        "5. Very Severe NPDR",
        "6. PDR",
        "7. Advanced PDR",
    ]
    missing = [folder for folder in EXPECTED_FOLDERS if not (DATA / folder).is_dir()]
    if missing:
        raise SystemExit(f"Folder dataset tidak ditemukan: {missing}")

    print("Semua 7 folder dataset berhasil ditemukan!")
    print(f"Model yang dilatih: {args.model}")

    # Tentukan nama file output terpisah agar tidak saling menimpa
    if args.model == "efficientnet_b0":
        model_file = MODELS / "best_model.pth"
        metrics_file = OUT / "metrics.json"
        cm_file = OUT / "confusion_matrix.png"
    else:
        model_file = MODELS / f"best_{args.model}.pth"
        metrics_file = OUT / f"metrics_{args.model}.json"
        cm_file = OUT / f"confusion_matrix_{args.model}.png"

    raw = datasets.ImageFolder(DATA)
    if raw.classes != CLASS_NAMES:
        print("Urutan kelas terdeteksi:", raw.classes)
        print("Pastikan nama folder kelas sama persis dengan yang tercantum di README.md.")

    targets = np.array(raw.targets)
    indices = np.arange(len(targets))
    print("Total gambar:", len(indices))
    for i, name in enumerate(raw.classes):
        print(f"  {name}: {(targets == i).sum()}")

    # Gunakan random_state=42 yang sama agar split validasi adil & bisa dibandingkan
    train_idx, val_idx = train_test_split(
        indices, test_size=0.20, random_state=42, stratify=targets
    )
    train_set = datasets.ImageFolder(DATA, transform=train_transform())
    val_set = datasets.ImageFolder(DATA, transform=eval_transform())

    train_ds, val_ds = Subset(train_set, train_idx), Subset(val_set, val_idx)
    train_targets = targets[train_idx]
    counts = np.bincount(train_targets, minlength=len(raw.classes))
    weights = np.array(
        [1.0 / max(counts[y], 1) for y in train_targets], dtype=np.float64
    )
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        len(weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Perangkat:", device)

    model = build_model(args.model, len(raw.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    best_qwk = -2
    history = []

    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)

        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device)).argmax(1).cpu().numpy()
                yp.extend(pred.tolist())
                yt.extend(y.numpy().tolist())

        qwk = cohen_kappa_score(yt, yp, weights="quadratic")
        row = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / len(train_ds),
            "accuracy": accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(yt, yp),
            "quadratic_weighted_kappa": float(qwk) if np.isfinite(qwk) else None,
        }
        history.append(row)
        print(
            f"Epoch {epoch+1}/{args.epochs} | loss={row['train_loss']:.4f} | "
            f"acc={row['accuracy']:.4f} | macro-F1={row['macro_f1']:.4f} | QWK={qwk:.4f}"
        )

        score = qwk if np.isfinite(qwk) else -1
        if score > best_qwk:
            best_qwk = score
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "class_names": raw.classes,
                    "image_size": 224,
                },
                model_file,
            )

    ckpt = torch.load(model_file, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for x, y in val_loader:
            yp.extend(model(x.to(device)).argmax(1).cpu().numpy().tolist())
            yt.extend(y.numpy().tolist())

    report = classification_report(
        yt,
        yp,
        labels=list(range(len(raw.classes))),
        target_names=raw.classes,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "model_name": args.model,
        "classes": raw.classes,
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(yt, yp, weights="quadratic")
        ),
        "classification_report": report,
        "history": history,
        "validation_size": len(val_idx),
        "note": "Dataset kecil dan tidak seimbang; metrik validasi awal memiliki ketidakpastian tinggi, terutama kelas Mild yang hanya memiliki 4 gambar total.",
    }
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = confusion_matrix(yt, yp, labels=list(range(len(raw.classes))))
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(raw.classes)),
        yticks=np.arange(len(raw.classes)),
        xticklabels=raw.classes,
        yticklabels=raw.classes,
        xlabel="Prediksi",
        ylabel="Label sebenarnya",
        title=f"Confusion Matrix - {args.model}",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(cm_file, dpi=160)
    plt.close(fig)

    print("\nTraining selesai.")
    print(f"Model: {model_file}")
    print(f"Evaluasi: {metrics_file} dan {cm_file}")


if __name__ == "__main__":
    main()