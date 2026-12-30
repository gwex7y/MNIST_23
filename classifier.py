"""Обучение свёрточного классификатора рукописных цифр MNIST."""

import argparse
from copy import deepcopy
import gzip
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "digits.pt"
BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
BATCH = 128


def read_idx(name, magic, dimensions):
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    path = directory / name
    if not path.exists():
        with NamedTemporaryFile(dir=directory, delete=False) as handle:
            temp = Path(handle.name)
        try:
            urlretrieve(BASE + name, temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    with gzip.open(path, "rb") as stream:
        header = stream.read(4 * (dimensions + 1))
        if len(header) != 4 * (dimensions + 1):
            raise ValueError(f"Неполный заголовок IDX в {path.name}")
        code, *shape = struct.unpack(">" + "I" * (dimensions + 1), header)
        pixels = np.frombuffer(stream.read(), dtype=np.uint8)
    if code != magic or pixels.size != np.prod(shape):
        raise ValueError(f"Некорректный архив IDX: {path.name}")
    return torch.from_numpy(pixels.copy().reshape(shape))


def mnist(split):
    images = read_idx(f"{split}-images-idx3-ubyte.gz", 2051, 3)
    labels = read_idx(f"{split}-labels-idx1-ubyte.gz", 2049, 1)
    if images.shape != (len(labels), 28, 28) or not len(labels) or labels.max() > 9:
        raise ValueError("Размеры изображений и меток MNIST не совпадают.")
    return images, labels.long()


def normalize(pixels):
    return pixels.unsqueeze(1).float() / 255.0


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 1 × 28 × 28 → 16 × 28 × 28: локальные признаки штрихов.
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        # 16 × 28 × 28 → 16 × 14 × 14: уменьшение разрешения.
        self.pool = nn.MaxPool2d(2)
        # 16 × 14 × 14 → 32 × 7 × 7: признаки сочетаний штрихов.
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        # Развёртка карт признаков и один логит для каждой цифры.
        self.fc = nn.Linear(32 * 7 * 7, 10)

    def forward(self, image):
        features = self.pool(self.conv1(image).relu())
        features = self.conv2(features).relu()
        return self.fc(features.flatten(1))


def loader(images, labels, shuffle=False):
    return DataLoader(TensorDataset(images, labels), batch_size=BATCH, shuffle=shuffle)


def epoch(model, batches, loss_fn, optimizer=None, cancelled=lambda: False):
    training = optimizer is not None
    model.train(training)
    loss_total = right = count = 0
    with torch.set_grad_enabled(training):
        for pixels, labels in batches:
            if cancelled():
                raise InterruptedError("Обучение отменено.")
            if training:
                optimizer.zero_grad()
            logits = model(normalize(pixels))
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count += len(labels)
            loss_total += loss.item() * len(labels)
            right += int(logits.argmax(dim=1).eq(labels).sum())
    return loss_total / count, right / count


@torch.inference_mode()
def test(model, images, labels, cancelled=lambda: False):
    model.eval()
    predictions, confidence = [], []
    for pixels in images.split(BATCH):
        if cancelled():
            raise InterruptedError("Обучение отменено.")
        values, classes = model(normalize(pixels)).softmax(1).max(1)
        predictions.append(classes)
        confidence.append(values)
    predicted = torch.cat(predictions)
    scores = torch.cat(confidence)
    matrix = torch.bincount(labels * 10 + predicted, minlength=100).reshape(10, 10)
    return {
        "matrix": matrix,
        "wrong": predicted.ne(labels).nonzero().flatten(),
        "predicted": predicted,
        "scores": scores,
        "accuracy": matrix.diag().sum().item() / len(labels),
    }


def train(epochs, output=MODEL, progress=None, cancelled=lambda: False):
    if epochs < 1:
        raise ValueError("Число эпох должно быть положительным.")
    torch.manual_seed(42)
    images, labels = mnist("train")
    order = torch.randperm(len(labels))
    val, learning = order[:5000], order[5000:]
    training = loader(images[learning], labels[learning], shuffle=True)
    validation = loader(images[val], labels[val])
    model = DigitCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_accuracy = -1
    for number in range(1, epochs + 1):
        loss, accuracy = epoch(model, training, loss_fn, optimizer, cancelled)
        val_loss, val_accuracy = epoch(model, validation, loss_fn, cancelled=cancelled)
        row = dict(epoch=number, loss=loss, accuracy=accuracy,
                   val_loss=val_loss, val_accuracy=val_accuracy)
        history.append(row)
        if progress:
            progress(row)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = number
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    evaluation = test(model, *mnist("t10k"), cancelled=cancelled)
    result = {"state": best_state, "history": history, "best_epoch": best_epoch, **evaluation}
    with NamedTemporaryFile(dir=output.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(result, temp)
        if cancelled():
            raise InterruptedError("Обучение отменено.")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return result


def load_model(path=MODEL):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DigitCNN()
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint


def prepare_drawing(canvas):
    """Вырезает штрихи, вписывает их в 20 × 20 и выравнивает центр масс."""
    bounds = canvas.getbbox()
    if bounds is None:
        raise ValueError("Нарисуйте одну цифру.")
    digit = canvas.crop(bounds)
    scale = 20 / max(digit.size)
    digit = digit.resize(tuple(max(1, round(side * scale)) for side in digit.size),
                         Image.Resampling.LANCZOS)
    pixels = np.asarray(digit, dtype=float)
    yy, xx = np.indices(pixels.shape)
    mass = pixels.sum()
    x = round(13.5 - (xx * pixels).sum() / mass)
    y = round(13.5 - (yy * pixels).sum() / mass)
    result = Image.new("L", (28, 28))
    result.paste(digit, (max(0, min(x, 28 - digit.width)), max(0, min(y, 28 - digit.height))))
    return result


@torch.inference_mode()
def predict(model, image):
    pixels = torch.from_numpy(np.array(image)).unsqueeze(0)
    return model(normalize(pixels)).softmax(1)[0].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))

    def progress(row):
        print(f"Эпоха {row['epoch']}: loss {row['loss']:.4f}, "
              f"val loss {row['val_loss']:.4f}, val accuracy {row['val_accuracy']:.2%}", flush=True)

    result = train(args.epochs, args.output, progress)
    print(f"Лучшая эпоха: {result['best_epoch']}. Точность на тесте: {result['accuracy']:.2%}. "
          f"Ошибок: {len(result['wrong'])}.")


if __name__ == "__main__":
    main()
