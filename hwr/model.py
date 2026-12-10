"""CNN classifier for 28x28 grayscale characters."""
import torch
import torch.nn as nn

MEAN, STD = 0.1307, 0.3081   # MNIST statistics (normalisation is inside the model)


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class HandwritingCNN(nn.Module):
    def __init__(self, num_classes: int = 10, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(_block(1, 32), nn.Dropout2d(0.1),
                                      _block(32, 64), nn.Dropout2d(0.1),
                                      _block(64, 128))           # 28 -> 14 -> 7 -> 3
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):                 # x in [0, 1], shape (N, 1, 28, 28)
        x = (x - MEAN) / STD
        return self.classifier(self.features(x))
