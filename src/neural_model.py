"""Neural architecture, data preparation and training helpers."""

import torch
from torch import nn

RANDOM_STATE = 42
STAGE2_SHA256 = "b9dac7e546040f21726e966a7c0536f54d315f40071de9516f7ad4b8c92ecc92"


class CancelMLP(nn.Module):
    """Neural network for binary cancellation prediction."""

    def __init__(self, input_features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

        # He (Kaiming) initialization for all linear layers.
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    mode="fan_in",
                    nonlinearity="relu",
                )

                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        """Return raw cancellation logits."""
        return self.network(x)


def verify_parameter_count(model, input_features):
    """Compare manual and actual trainable parameter counts."""

    # Linear layer parameters: inputs * outputs + biases.
    linear_1 = input_features * 64 + 64
    linear_2 = 64 * 32 + 32
    linear_3 = 32 * 1 + 1

    # BatchNorm parameters: learnable scale and shift.
    batchnorm_1 = 2 * 64
    batchnorm_2 = 2 * 32

    formula_count = (
        linear_1
        + linear_2
        + linear_3
        + batchnorm_1
        + batchnorm_2
    )

    actual_count = sum(
        p.numel() for p in model.parameters()
    )

    print("Parameter count (formula):", formula_count)
    print("Parameter count (PyTorch):", actual_count)

    assert formula_count == actual_count, (
        "Parameter count mismatch."
    )

    print("Parameter count verification: PASS")

    return formula_count


def build_training_components(
    model, y_train, learning_rate=0.001
):
    """Create weighted BCE loss and Adam optimizer."""

    device = next(model.parameters()).device

    targets = torch.as_tensor(
        y_train, dtype=torch.float32, device=device
    ).reshape(-1)

    assert targets.numel() > 0

    assert torch.all(
        (targets == 0) | (targets == 1)
    ).item(), "Targets must be binary."

    negative_count = int(
        (targets == 0).sum().item()
    )

    positive_count = int(
        (targets == 1).sum().item()
    )

    assert negative_count > 0
    assert positive_count > 0

    positive_weight = negative_count / positive_count

    pos_weight = torch.tensor(
        [positive_weight],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    print("Negative training samples:", negative_count)
    print("Positive training samples:", positive_count)
    print("Positive class weight:", positive_weight)
    print("Loss function:", type(criterion).__name__)
    print("Optimizer:", type(optimizer).__name__)
    print("Learning rate:", optimizer.param_groups[0]["lr"])

    return criterion, optimizer, positive_weight


def prepare_training_data(pipeline_sha256=STAGE2_SHA256):
    """Reuse fitted Stage 2 preprocessing and split training data."""

    import hashlib
    from pathlib import Path

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset

    from src.features import RAW_INPUT_COLUMNS

    path = Path("models/cancel_pipeline.joblib")

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == pipeline_sha256, "Stage 2 artifact checksum mismatch."

    pipeline = joblib.load(path)

    train = pd.read_csv("data/train.csv")

    X = pipeline[:-1].transform(
        train[RAW_INPUT_COLUMNS]
    )

    if hasattr(X, "toarray"):
        X = X.toarray()

    X = np.asarray(X, dtype=np.float32)

    y = train["cancelled"].to_numpy(
        dtype=np.float32
    )

    assert X.shape == (9568, 30)
    assert np.isfinite(X).all()
    assert np.isin(y, [0, 1]).all()

    train_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    assert len(train_idx) == 7654
    assert len(val_idx) == 1914

    assert np.intersect1d(
        train_idx, val_idx
    ).size == 0

    assert len(
        np.union1d(train_idx, val_idx)
    ) == len(y)

    X_train = torch.from_numpy(X[train_idx])
    y_train = torch.from_numpy(
        y[train_idx]
    ).reshape(-1, 1)

    X_val = torch.from_numpy(X[val_idx])
    y_val = torch.from_numpy(
        y[val_idx]
    ).reshape(-1, 1)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=256,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=256,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    print("Fitted preprocessing reuse: PASS")
    print("Inner training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    return train_loader, val_loader, y_train, X.shape[1]


def train_one_epoch(model, loader, criterion, optimizer):
    """Run the five required training steps per batch."""

    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, targets in loader:

        # Step 1: Zero gradients.
        optimizer.zero_grad(set_to_none=True)

        # Step 2: Forward pass.
        logits = model(features)

        # Step 3: Calculate loss.
        loss = criterion(logits, targets)

        assert torch.isfinite(loss).item()

        # Step 4: Backward pass.
        loss.backward()

        # Step 5: Optimizer step.
        optimizer.step()

        batch_size = targets.shape[0]

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    assert total_samples == len(loader.dataset)

    return total_loss / total_samples


def evaluate_model(model, loader, criterion):
    """Evaluate without gradients or weight updates."""

    from sklearn.metrics import average_precision_score

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_logits = []
    all_targets = []

    with torch.no_grad():

        assert not torch.is_grad_enabled()

        for features, targets in loader:

            logits = model(features)
            loss = criterion(logits, targets)

            assert not logits.requires_grad
            assert torch.isfinite(logits).all().item()
            assert torch.isfinite(loss).item()

            batch_size = targets.shape[0]

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_logits.append(logits.cpu())
            all_targets.append(targets.cpu())

    assert total_samples == len(loader.dataset)

    logits = torch.cat(all_logits).reshape(-1)
    targets = torch.cat(all_targets).reshape(-1)

    probabilities = torch.sigmoid(logits)

    pr_auc = average_precision_score(
        targets.numpy(),
        probabilities.numpy(),
    )

    return {
        "loss": total_loss / total_samples,
        "pr_auc": float(pr_auc),
        "logits": logits,
        "probabilities": probabilities,
        "targets": targets,
    }


def verify_b17_b19(pipeline_sha256=STAGE2_SHA256):
    """Reproduce architecture, loss and one-epoch checks without saving weights."""
    import math
    import time
    from torch.utils.data import RandomSampler, SequentialSampler

    start = time.perf_counter()
    torch.manual_seed(RANDOM_STATE)
    torch.set_num_threads(2)
    train_loader, val_loader, y_train, n_features = prepare_training_data(pipeline_sha256)
    assert train_loader.batch_size == val_loader.batch_size == 256
    assert isinstance(train_loader.sampler, RandomSampler)
    assert isinstance(val_loader.sampler, SequentialSampler)
    assert not train_loader.drop_last and not val_loader.drop_last

    model = CancelMLP(n_features)
    layers = list(model.network)
    assert [type(layer) for layer in layers] == [
        nn.Linear, nn.BatchNorm1d, nn.ReLU,
        nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear,
    ]
    assert [(layer.in_features, layer.out_features)
            for layer in layers if isinstance(layer, nn.Linear)] == [
        (n_features, 64), (64, 32), (32, 1),
    ]
    assert layers[1].num_features == 64 and layers[4].num_features == 32
    for layer in layers:
        if isinstance(layer, nn.Linear):
            assert torch.isfinite(layer.weight).all().item()
            assert torch.count_nonzero(layer.bias).item() == 0
    count = verify_parameter_count(model, n_features)

    # Use a slice, not the shuffled loader, to keep the training RNG untouched.
    features = train_loader.dataset.tensors[0][:256]
    model.eval()
    with torch.no_grad():
        logits = model(features)
        assert not logits.requires_grad
        assert logits.shape == (len(features), 1)
        assert torch.isfinite(logits).all().item()
    model.train()
    model(features).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item()
               for p in model.parameters())
    print("B17 architecture and gradient checks: PASS")

    # Fresh model and original seed for the one-epoch verification.
    torch.manual_seed(RANDOM_STATE)
    model = CancelMLP(n_features)
    criterion, optimizer, weight = build_training_components(model, y_train)
    neg = int((y_train == 0).sum().item())
    pos = int((y_train == 1).sum().item())
    assert math.isclose(weight, neg / pos)
    assert isinstance(criterion, nn.BCEWithLogitsLoss)
    assert isinstance(optimizer, torch.optim.Adam)
    assert math.isclose(criterion.pos_weight.item(), weight, rel_tol=1e-6)
    lr = optimizer.param_groups[0]["lr"]
    assert lr == 0.001
    assert {id(p) for p in model.parameters()} == {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }
    manual = math.log(2) * (1 + weight) / 2
    actual = criterion(torch.zeros(2, 1), torch.tensor([[0.], [1.]])).item()
    assert math.isclose(manual, actual, rel_tol=1e-6)
    print("Manual weighted BCE:", manual)
    print("PyTorch weighted BCE:", actual)
    print("B18 weighted loss and optimizer checks: PASS")

    before = [p.detach().clone() for p in model.parameters()]
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
    assert math.isfinite(train_loss)
    assert any(not torch.equal(old, p.detach())
               for old, p in zip(before, model.parameters()))
    state = {name: value.clone() for name, value in model.state_dict().items()}
    val = evaluate_model(model, val_loader, criterion)
    assert not val["logits"].requires_grad
    assert math.isfinite(val["loss"]) and 0 <= val["pr_auc"] <= 1
    assert len(val["targets"]) == len(val_loader.dataset)
    assert all(torch.equal(state[name], value)
               for name, value in model.state_dict().items())
    val_pos = int(val["targets"].sum().item())
    result = dict(
        features=n_features, parameters=count, batch_size=len(features),
        train_rows=len(train_loader.dataset), val_rows=len(val_loader.dataset),
        train_neg=neg, train_pos=pos, val_pos=val_pos,
        val_neg=len(val_loader.dataset)-val_pos,
        train_batches=len(train_loader), val_batches=len(val_loader),
        weight=weight, lr=lr, manual_bce=manual, actual_bce=actual,
        train_loss=train_loss, val_loss=val["loss"], val_ap=val["pr_auc"],
        runtime=time.perf_counter()-start,
    )
    print("Training loss:", result["train_loss"])
    print("Validation loss:", result["val_loss"])
    print("Validation PR-AUC:", result["val_ap"])
    print("Verification runtime seconds:", result["runtime"])
    print("B19 training and evaluation checks: PASS")
    return result
