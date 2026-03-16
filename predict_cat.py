import argparse

from PIL import Image

from cat_classifier import CatClassifier, parse_fracs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("imagenet", "cifar"), default="imagenet")
    ap.add_argument("--model", default="cifar_cat_model.pt", help="Only used for --backend cifar.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--agg", choices=("max", "mean"), default=None)
    ap.add_argument("--crop_fracs", default="1.0,0.9,0.8,0.7")
    args = ap.parse_args()

    crop_fracs = parse_fracs(args.crop_fracs)
    classifier = CatClassifier(backend=args.backend, model_path=args.model)

    img = Image.open(args.image).convert("RGB")
    result = classifier.predict(
        img=img,
        threshold=args.threshold,
        agg=args.agg,
        crop_fracs=crop_fracs,
    )

    print("Prediction:", result.prediction)
    print("P(cat):", result.prob_cat)
    print("Backend:", result.backend)
    print("Aggregation:", result.aggregation)
    print("Threshold:", result.threshold)
    print("Crops used:", result.crops_used)
    print("Crop probs (first 10):", [round(p, 4) for p in result.crop_probs[:10]])


if __name__ == "__main__":
    main()
