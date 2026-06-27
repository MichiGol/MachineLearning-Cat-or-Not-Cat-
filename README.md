# Cat or Not-Cat Classifier

This is my first machine learning project. It is a binary image classifier that decides whether a photo contains a cat or not. The model is trained on the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset using PyTorch.

## How it works

The classifier supports two backends:

- **cifar** - A small convolutional neural network (`SmallCNN`) trained from scratch on CIFAR-10. The trained weights are saved in `cifar_cat_model.pt` and are included in the repository so you can run predictions immediately without retraining.
- **imagenet** - Uses a pretrained ResNet-50 from torchvision. No training needed; it simply checks whether the model's ImageNet predictions fall into any of the domestic cat classes.

The predictor cuts the input image into several overlapping crops at different scales and aggregates their probabilities, which helps when the cat is not perfectly centered.

## Sample photos

A set of sample images is included in the root directory so you can try the classifier right away:

| File | Subject |
|------|---------|
| `cat1.jpg`, `cat2.jpg`, `cat3.jpg` | Cats |
| `corgi.jpg`, `retriever.jpg` | Dogs |
| `pigeon.jpeg` | Bird |
| `fish.jpg` | Fish |
| `ozelot.jpg`, `tiger.jpg` | Wild cats |

## Requirements

- Python 3.10+
- PyTorch 2.0+
- torchvision 0.15+
- Pillow 9.0+

Install all dependencies:

```bash
pip install -r requirements.txt
```

## Running a prediction

Use `predict_cat.py` to classify any image:

```bash
# Using the custom CIFAR-trained model (default)
python predict_cat.py --backend cifar --image cat1.jpg

# Using the pretrained ImageNet ResNet-50
python predict_cat.py --backend imagenet --image corgi.jpg
```

Full list of options:

```
--backend     imagenet or cifar (default: imagenet)
--model       Path to the .pt checkpoint (default: cifar_cat_model.pt, cifar backend only)
--image       Path to the image file (required)
--threshold   Probability threshold for the "cat" decision (default: 0.08 for imagenet, 0.50 for cifar)
--agg         How to combine crop scores: max or mean (default: max for imagenet, mean for cifar)
--crop_fracs  Comma-separated crop scale fractions (default: 1.0,0.9,0.8,0.7)
```

Example output:

```
Prediction: cat
P(cat): 0.8312
Backend: cifar
Aggregation: mean
Threshold: 0.5
Crops used: 17
Crop probs (first 10): [0.8312, 0.7901, 0.8105, ...]
```

## Training the model yourself

Run `train_cifar_cat.py` to train a fresh model. It downloads CIFAR-10 automatically on the first run.

```bash
python train_cifar_cat.py
```

The best checkpoint (by validation accuracy) is saved to `cifar_cat_model.pt`.

### Training options

```
--epochs      Number of training epochs (default: 10)
--batch_size  Mini-batch size (default: 128)
--lr          Learning rate (default: 0.001)
--out         Output path for the model checkpoint (default: cifar_cat_model.pt)
--seed        Random seed for reproducibility (default: 42)
```

## Improving the model

The default training run uses 10 epochs and produces a reasonable baseline. Here are concrete ways to push accuracy higher:

**Train for more epochs**

The most straightforward improvement. The learning rate scheduler halves every 5 epochs, so longer runs let the model fine-tune at smaller learning rates.

```bash
python train_cifar_cat.py --epochs 50
```

**Lower the learning rate**

A smaller initial learning rate often converges to a better minimum, at the cost of needing more epochs.

```bash
python train_cifar_cat.py --lr 0.0003 --epochs 40
```

**Increase the batch size**

Larger batches provide more stable gradient estimates. Useful if you have a GPU with enough memory.

```bash
python train_cifar_cat.py --batch_size 256
```

**Add more data augmentation**

The training transforms in `train_cifar_cat.py` currently use random crops and horizontal flips. Adding color jitter, random rotation, or cutout regularization would make the model more robust.

**Replace SmallCNN with a larger architecture**

`SmallCNN` is intentionally lightweight. Swapping it for a ResNet-18 or EfficientNet-B0 (pretrained on ImageNet, then fine-tuned on CIFAR-10) would give a significant accuracy boost with relatively little code change.

**Use a GPU**

Training on CPU is slow. If you have an NVIDIA GPU, PyTorch will use it automatically when CUDA is available. Check with:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Project structure

```
cat-or-dog/
  train_cifar_cat.py   - training script
  predict_cat.py       - command-line prediction tool
  cat_classifier.py    - CatClassifier class (shared by both backends)
  cifar_cat_model.pt   - pre-trained checkpoint (included)
  requirements.txt     - Python dependencies
  data/                - CIFAR-10 dataset (downloaded automatically)
  *.jpg / *.jpeg       - sample images for quick testing
```
