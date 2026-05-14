import torch.nn as nn


class SimpleCNN(nn.Module):
    # CNN a 3 blocs convolutifs + classifieur MLP, entraine depuis zero.
    # Chaque bloc double le nombre de filtres et reduit la resolution par 2 (MaxPool).
    # Le dropout dans le classifieur reduit l'overfitting.

    def __init__(self, num_classes=3):
        super().__init__()

        # Bloc 1 : 3 canaux RGB -> 32 filtres, 224x224 -> 112x112
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # Bloc 2 : 32 -> 64 filtres, 112x112 -> 56x56
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # Bloc 3 : 64 -> 128 filtres, 56x56 -> 28x28
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # Classifieur : 128*28*28 features -> 3 classes
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)
