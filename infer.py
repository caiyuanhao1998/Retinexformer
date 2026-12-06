"""Enhance a single low-light image with Retinexformer."""

import argparse
from pathlib import Path

from gradio import Error as GradioError
from PIL import Image

from app import ROOT, Enhancer


def main():
    weights_dir = ROOT / "pretrained_weights"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "demo/examples/111.png", help="Input image")
    parser.add_argument("--weights", type=Path, default=weights_dir / "LOL_v1.pth",
                        help="Retinexformer checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("results/demo"), help="Directory for the enhanced PNG")
    args = parser.parse_args()

    image_path = args.image.expanduser()
    output = args.output_dir.expanduser() / f"{image_path.stem}.png"
    if output.resolve() == image_path.resolve():
        parser.error("Choose a different --output-dir to preserve the input image.")
    try:
        with Image.open(image_path) as image:
            enhancer = Enhancer(weights_dir, ROOT / "Options/RetinexFormer_LOL_v1.yml", "auto", args.weights)
            result, _ = enhancer.process(image, enhancer.default_weight())
        output.parent.mkdir(parents=True, exist_ok=True)
        result.save(output)
    except (OSError, ValueError, GradioError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
