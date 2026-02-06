import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import random
from PIL import Image
import matplotlib.pyplot as plt
from timeit import default_timer as timer
from tqdm.auto import tqdm
from torch.utils.data import random_split


# Helper Functions -----------------------------------------------------------------------------------------------------
def print_train_time(start: float, end: float, device: torch.device = None):
  """Prints difference between start and end time."""
  total_time = end - start
  print(f"Train time on {device}: {total_time:.3f} seconds")
  return total_time


def accuracy_fn(y_true, y_pred):
  correct = torch.eq(y_true, y_pred).sum().item()
  acc = (correct/len(y_pred))*100
  return acc


def train_step(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               accuracy_fn,
               device: torch.device):
  """Performs training step on model trying to learn data loader"""

  train_loss, train_acc = 0, 0

  model.train()
  for batch, (x, y) in enumerate(data_loader):
    x, y = x.to(device), y.to(device)

    # Forward pass
    y_logits = model(x)
    y_pred = y_logits.argmax(dim=1)

    # Calculate loss and accuracy (per batch)
    loss = loss_fn(y_logits, y)
    train_loss += loss
    train_acc += accuracy_fn(y_true=y, y_pred=y_pred)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

  # Get mean loss and accuracy per batch
  train_loss /= len(data_loader)
  train_acc /= len(data_loader)

  print(f"\nTrain loss: {train_loss:.5f} | Train acc: {train_acc:.5f}%")


def test_step(model: torch.nn.Module,
              data_loader: torch.utils.data.DataLoader,
              loss_fn: torch.nn.Module,
              accuracy_fn,
              device: torch.device):
  """Performs testing step on model against the test data loader"""

  test_loss, test_acc = 0, 0
  model.eval()
  with torch.inference_mode():
    for x_test, y_test in data_loader:
      x_test, y_test = x_test.to(device), y_test.to(device)

      # Forward pass
      test_logits = model(x_test)
      test_pred = test_logits.argmax(dim=1)

      # Calculate loss and accuracy
      test_loss += loss_fn(test_logits, y_test)
      test_acc += accuracy_fn(y_true=y_test, y_pred=test_pred)

    test_loss /= len(data_loader)
    test_acc /= len(data_loader)

  print(f"Test loss: {test_loss:.5f}, Test acc: {test_acc:.5f}%")


def make_predictions(model: torch.nn.Module,
                     data: list,
                     device: torch.device):
  pred_probs = []
  model.to(device)
  model.eval()
  with torch.inference_mode():
    for sample in data:
      # Prepare sample
      sample = torch.unsqueeze(sample, dim=0).to(device) # unsqueeze to add batch dimension

      # Forward pass
      pred_logit = model(sample)

      # Get pred probability using activation function
      pred_prob = torch.softmax(pred_logit.squeeze(), dim=0)

      # Get pred prob off GPU for calculations
      pred_probs.append(pred_prob.cpu())

  return torch.stack(pred_probs)



# Model Classes --------------------------------------------------------------------------------------------------------
class DetectPinch(nn.Module):
    """Model architecture that replicates TinyVGG from CNN explainer site"""

    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * self.get_classifier_input_shape_product(1080, 1920),
                      out_features=output_shape)
        )

    def get_classifier_input_shape_product(self, img_dim_x, img_dim_y):
        dummy_input = torch.randn(1, 3, img_dim_x // 4, img_dim_y // 4)

        # Pass the dummy input through the convolutional blocks
        output_conv_block_1 = self.conv_block_1(dummy_input)
        output_conv_block_2 = self.conv_block_2(output_conv_block_1)
        return output_conv_block_2.size()[-1] * output_conv_block_2.size()[-2]

    def forward(self, x):
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))



# Model Workflow -------------------------------------------------------------------------------------------------------

def load_model(model_name, class_names, device):
    print("Loading model...")

    # Create models directory
    MODEL_PATH = Path("models")
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    # Create model save path
    MODEL_SAVE_PATH = MODEL_PATH / model_name

    loaded_model_0 = DetectPinch(input_shape=3, hidden_units=10, output_shape=len(class_names)).to(device)
    loaded_model_0.load_state_dict(torch.load(f=MODEL_SAVE_PATH))

    return loaded_model_0


def transform_load():
    print("Transforming and loading data...")

    # Transforming data
    data_transform = transforms.Compose([
        transforms.Resize(size=(1080 // 4, 1920 // 4)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.8, contrast=0.9),
        transforms.ToTensor()
    ])

    data_path = Path("data/")
    image_path = data_path / "gestures"
    open_path = image_path / "open"
    closed_path = image_path / "closed"

    if not image_path.is_dir():
        image_path.mkdir(parents=True, exist_ok=True)
        open_path.mkdir(parents=True, exist_ok=True)
        closed_path.mkdir(parents=True, exist_ok=True)

    # Some files prevented data navigation so were removed
    checkpoint_path = image_path / ".ipynb_checkpoints"
    if checkpoint_path.is_dir():
        import shutil
        shutil.rmtree(checkpoint_path)

    # Convert data into dataset
    data = datasets.ImageFolder(root=image_path,
                                transform=data_transform,
                                target_transform=None)

    train_size = int(0.8 * len(data))
    test_size = len(data) - train_size

    train_data, test_data = random_split(
        data, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    BATCH_SIZE = 32
    NUM_WORKERS = 0

    train_dataloader = DataLoader(dataset=train_data,
                                  batch_size=BATCH_SIZE,
                                  shuffle=True,
                                  pin_memory=True,
                                  num_workers=NUM_WORKERS)

    test_dataloader = DataLoader(dataset=test_data,
                                 batch_size=BATCH_SIZE,
                                 shuffle=False,
                                 pin_memory=True,
                                 num_workers=NUM_WORKERS)

    class_names = data.classes

    return train_dataloader, test_dataloader, class_names, test_data, data_transform


def build_train(epochs, train_dataloader, test_dataloader, class_names, device, model=None):
    print("Building and training...")

    torch.manual_seed(42)

    if model is None:
        model = DetectPinch(input_shape=3, hidden_units=10, output_shape=len(class_names)).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(params=model.parameters(), lr=0.01)

    torch.manual_seed(42)
    train_time_start_on_cpu = timer()

    # around 50-60 epochs seemed good

    for epoch in tqdm(range(epochs)):
        print(f"\nEpoch: {epoch}\n------")

        train_step(model, train_dataloader, loss_fn, optimizer, accuracy_fn, device)
        test_step(model, test_dataloader, loss_fn, accuracy_fn, device)

        train_time_end_cpu = timer()
        print_train_time(train_time_start_on_cpu, train_time_end_cpu, next(model.parameters()).device)

    return model


def predictions(test_data, model, class_names, device):
    print("Making predictions...")

    test_samples = []
    test_labels = []
    for sample, label in random.sample(list(test_data), k=9):
        test_samples.append(sample)
        test_labels.append(label)

    pred_probs = make_predictions(model=model, data=test_samples, device=device)
    pred_classes = pred_probs.argmax(dim=1)

    # Plot predictions
    plt.figure(figsize=(9, 9))
    nrows = 3
    ncols = 3
    for i, sample in enumerate(test_samples):
        plt.subplot(nrows, ncols, i + 1)
        plt.imshow(sample.permute(1, 2, 0))
        pred_label = class_names[pred_classes[i]]
        truth_label = class_names[test_labels[i]]
        title_text = f"Pred: {pred_label} | Truth: {truth_label}"

        if pred_label == truth_label:
            plt.title(title_text, fontsize=10, c="g")
        else:
            plt.title(title_text, fontsize=10, c="r")

        plt.axis(False)
    plt.show()


def real_predictions(data_transform, model, class_names):
    print("Making real predictions...")

    new_image_paths = [
        Path('open_test.jpg'),
        Path('open_test2.jpg'),
        Path('open_check.jpg'),
        Path('closed_test.jpg')
    ]

    # Load and transform new images
    def predict_image(path):
        img = Image.open(path)
        transformed_img = data_transform(img)

        image_probs = make_predictions(model=model, data=[transformed_img], device=device)
        image_pred = image_probs.argmax(dim=1)

        plt.figure(figsize=(10, 5))
        plt.imshow(transformed_img.permute(1, 2, 0))
        pred_label = class_names[image_pred]
        plt.title(f'Prediction: {pred_label}', fontsize=12)
        plt.axis(False)
        plt.show()

    predict_image(new_image_paths[0])
    predict_image(new_image_paths[1])
    predict_image(new_image_paths[2])
    predict_image(new_image_paths[3])


def save_model(model):
    print("Saving model...")

    # Create models directory
    MODEL_PATH = Path("models")
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    # Create model save path
    MODEL_NAME = "model_0.pth"
    MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

    # Save model state dict
    torch.save(obj=model.state_dict(), f=MODEL_SAVE_PATH)


if __name__ == "__main__":
    load = True

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if load:
        train_dataloader, test_dataloader, class_names, test_data, data_transform = transform_load()
        model = load_model("model_0_epoch_50_flip_colour_tilt.pth", class_names, device)
        model = build_train(10, train_dataloader, test_dataloader, class_names, device, model)
        predictions(test_data, model, class_names, device)
        real_predictions(data_transform, model, class_names)
        save_model(model)
    else:
        train_dataloader, test_dataloader, class_names, test_data, data_transform = transform_load()
        model = build_train(50, train_dataloader, test_dataloader, class_names, device)
        predictions(test_data, model, class_names, device)
        real_predictions(data_transform, model, class_names)
        save_model(model)
