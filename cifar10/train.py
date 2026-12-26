import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision import transforms

from .optims import ADA_FFD_M, ADA_FFD_P, FTFSL, FTSLShampoo, S_ADA
from .resnet import ResNet18, ResNet34

OPTIMIZERS = {
    "S-ADA": S_ADA,
    "ADA-FFD-M": ADA_FFD_M,
    "ADA-FFD-P": ADA_FFD_P,
    "FTFSL": FTFSL,
    "FTSL-Shampoo": FTSLShampoo,
}


def optimizer_name(name):
    key = name.upper().replace("_", "-").replace("ADA-FDD", "ADA-FFD")
    aliases = {
        "OURS": "FTSL-Shampoo",
        "ADA-FFD": "ADA-FFD-P", "SADA": "S-ADA",
    }
    names = {opt.upper(): opt for opt in OPTIMIZERS}
    return aliases.get(key, names.get(key, name))


def loaders(root, workers, name="cifar10"):
    dataset = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train = dataset(root=root, train=True, download=False, transform=train_transform)
    test = dataset(root=root, train=False, download=False, transform=test_transform)
    return (
        torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, num_workers=workers),
        torch.utils.data.DataLoader(test, batch_size=100, shuffle=False, num_workers=workers),
    )


def set_gradient_weight(optimizer, epoch, epochs):
    weight = 0.5 * (1.0 + math.cos(math.pi * epoch / epochs))
    for group in optimizer.param_groups:
        group["grad_weight"] = weight


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    correct = count = 0
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss encountered")
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(1) == y).sum().item()
            count += y.size(0)
    return 100 * correct / count, total_loss / len(loader)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar10")
    parser.add_argument("--opt", type=optimizer_name, choices=OPTIMIZERS, default="FTFSL")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--eps", type=float, default=1.0,
                        help="Initial alpha for FTFSL or rho for FTSL-Shampoo")
    parser.add_argument("--gpu", help="CUDA device ID or cpu. Defaults to the visible device.")
    parser.add_argument("--ep", type=int, default=200, help="Number of training epochs (1 to 200)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Local CIFAR data directory")
    args = parser.parse_args()
    if (not math.isfinite(args.lr) or not math.isfinite(args.eps)
            or args.lr <= 0 or args.eps < 0 or not 1 <= args.ep <= 200):
        parser.error("Expected lr > 0, eps >= 0 and 1 to 200 epochs")
    if args.workers < 0:
        parser.error("Expected a nonnegative worker count")
    if args.opt in ("ADA-FFD-M", "ADA-FFD-P") and args.eps == 0:
        parser.error("ADA-FFD requires --eps > 0")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.gpu == "cpu" else args.gpu
    device = torch.device("cuda" if args.gpu != "cpu" and torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_loader, test_loader = loaders(args.data_root, args.workers, args.dataset)
    model = (ResNet18() if args.dataset == "cifar10" else ResNet34()).to(device)
    optimizer = OPTIMIZERS[args.opt](model.parameters(), lr=args.lr, epsilon=args.eps)
    elapsed = 0.0
    best_acc = 0.0
    print(f"{args.dataset} {type(model).__name__} classes={model.linear.out_features} "
          f"{device} {args.opt} lr={args.lr} eps={args.eps} seed={args.seed}", flush=True)
    for epoch in range(args.ep):
        set_gradient_weight(optimizer, epoch, args.ep)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        train_acc, train_loss = run_epoch(model, train_loader, device, optimizer)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        acc, loss = run_epoch(model, test_loader, device)
        best_acc = max(best_acc, acc)
        print(f"Epoch {epoch + 1}/{args.ep}  train {train_acc:.2f}%  test {acc:.2f}%  "
              f"loss {loss:.5f}  train time {elapsed:.2f}s  train loss {train_loss:.5f}  "
              f"best test {best_acc:.2f}%", flush=True)


if __name__ == "__main__":
    main()
