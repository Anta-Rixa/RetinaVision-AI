from torchvision import transforms

CLASS_NAMES = [
    "1. No DR signs",
    "2. Mild (or early) NPDR",
    "3. Moderate NPDR",
    "4. Severe NPDR",
    "5. Very Severe NPDR",
    "6. PDR",
    "7. Advanced PDR",
]
IMAGE_SIZE = 224

def train_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
