# Training examples

Run from the repository root with Python 3.10.

```bash
python -m pip install --no-cache-dir -r requirements.txt
```

## CIFAR-10 and CIFAR-100

Set `--data-root` to the directory containing the extracted CIFAR datasets.

```bash
python -B -m cifar10.train --data-root ../data --dataset cifar10 --opt FTFSL --lr 5 --eps 25
python -B -m cifar10.train --data-root ../data --dataset cifar100 --opt FTSL-Shampoo --lr 1 --eps 25
```
