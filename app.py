"""Gradio inference demo for Retinexformer (no dataset or BasicSR install needed)."""

import argparse
from base64 import b64encode
import importlib.util
from inspect import signature
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent


def load_architecture():
    # Import only the standalone architecture: BasicSR's package imports also
    # initialize training datasets, metrics and optional compiled extensions.
    spec = importlib.util.spec_from_file_location(
        "retinexformer_demo_arch", ROOT / "basicsr/models/archs/RetinexFormer_arch.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RetinexFormer


def select_device(name):
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use auto, cpu, cuda, or cuda:N for --device.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; launch with --cpu.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} does not exist.")
    return device


@torch.inference_mode()
def forward_image(model, tensor, ensemble=False):
    """Match test_from_dataset.py's padding and eight-way self-ensemble."""
    height, width = tensor.shape[-2:]
    pad_h, pad_w = (-height) % 4, (-width) % 4
    # Reflection requires padding smaller than the input dimension.
    mode = "reflect" if height > pad_h and width > pad_w else "replicate"
    tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    if not ensemble:
        output = model(tensor)
    else:
        output = torch.zeros_like(tensor)
        for hflip in (False, True):
            for vflip in (False, True):
                for rotate in (False, True):
                    sample = tensor
                    if hflip:
                        sample = sample.flip(-2)
                    if vflip:
                        sample = sample.flip(-1)
                    if rotate:
                        sample = torch.rot90(sample, 1, (-2, -1))
                    prediction = model(sample)
                    if rotate:
                        prediction = torch.rot90(prediction, 3, (-2, -1))
                    if vflip:
                        prediction = prediction.flip(-1)
                    if hflip:
                        prediction = prediction.flip(-2)
                    output.add_(prediction)
        output.div_(8)
    return output[..., :height, :width].clamp(0, 1)


class Enhancer:
    def __init__(self, weights_dir, config, device, initial_weights=None):
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        self.device = select_device(device)
        with Path(config).expanduser().open(encoding="utf-8") as stream:
            network = dict(yaml.safe_load(stream)["network_g"])
        if network.pop("type") != "RetinexFormer":
            raise ValueError("The demo supports RetinexFormer configurations only.")
        self.network = network
        self.model_class = load_architecture()
        self.model = None
        self.loaded_path = None
        self.loaded_stamp = None
        self.lock = Lock()
        self.checkpoints = {}
        self.refresh()
        self.initial_weights = None
        if initial_weights:
            path = Path(initial_weights).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            self.initial_weights = str(path)
            self.checkpoints[str(path)] = path

    def refresh(self):
        checkpoints = {
            str(path.relative_to(self.weights_dir)): path
            for path in sorted(self.weights_dir.rglob("*.pth"))
            if "mst" not in str(path.relative_to(self.weights_dir)).lower()
        }
        if getattr(self, "initial_weights", None):
            checkpoints[self.initial_weights] = Path(self.initial_weights)
        self.checkpoints = checkpoints
        return list(checkpoints)

    def default_weight(self):
        return self.initial_weights or next(
            (key for key in self.checkpoints if Path(key).name == "LOL_v1.pth"),
            next(iter(self.checkpoints), None),
        )

    def load_model(self, path):
        stamp = (path.stat().st_mtime_ns, path.stat().st_size)
        if self.loaded_path == path and self.loaded_stamp == stamp:
            return self.model
        # Use CPU while deserializing and strict loading to catch wrong models.
        load_options = {"map_location": "cpu"}
        # PyTorch 1.11 predates weights_only; newer releases can restrict loading
        # to tensor state dictionaries. Both accept the official checkpoints.
        if "weights_only" in signature(torch.load).parameters:
            load_options["weights_only"] = True
        checkpoint = torch.load(path, **load_options)
        if not isinstance(checkpoint, dict):
            raise TypeError("Expected a state dictionary checkpoint.")
        state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model = self.model_class(**self.network)
        model.load_state_dict(state, strict=True)
        # Release the previous model before moving the new one to the GPU.
        self.model = None
        self.loaded_path = None
        self.model = model.eval().to(self.device)
        self.loaded_path, self.loaded_stamp = path, stamp
        return self.model

    @torch.inference_mode()
    def process(self, image, weights, gamma=1.0, max_size=1280, ensemble=False):
        if image is None:
            raise gr.Error("Upload a low-light image first.")
        checkpoint = self.checkpoints.get(weights)
        if checkpoint is None:
            raise gr.Error("Add a Retinexformer .pth checkpoint to the weights directory and reload the page.")
        if not 0.1 <= float(gamma) <= 5:
            raise gr.Error("Gamma must be between 0.1 and 5.")
        if max_size is None or int(max_size) < 0:
            raise gr.Error("Maximum image size must be zero or positive.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        original_size = image.size
        max_size = int(max_size)
        if max_size and max(image.size) > max_size:
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        tensor = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        try:
            with self.lock:
                started = perf_counter()
                model = self.load_model(checkpoint)
                tensor = tensor.to(self.device).pow(float(gamma))
                output = forward_image(model, tensor, bool(ensemble))
                array = output[0].permute(1, 2, 0).cpu().numpy()
                elapsed = perf_counter() - started
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            # PyTorch 1.11 reports CUDA OOM as RuntimeError rather than exposing
            # the newer torch.cuda.OutOfMemoryError exception class.
            if self.device.type == "cuda" and "out of memory" in str(error).lower():
                raise gr.Error("GPU memory is full. Reduce Maximum image size or restart with --cpu.") from error
            raise gr.Error(f"Could not run this checkpoint. Check --opt and the weights file. {error}") from error
        result = Image.fromarray(np.rint(array * 255).astype(np.uint8))
        info = (
            f"{Path(weights).name} | {self.device} | {elapsed:.2f} s (including weight loading on first run)\n"
            f"Input: {original_size[0]} × {original_size[1]} → Output: {result.width} × {result.height} | "
            f"Gamma: {gamma:g} | Self-ensemble: {'on (8 passes)' if ensemble else 'off'}"
        )
        return result, info


def apply_brightness(image, brightness, details=""):
    """Adjust a cached model result so slider changes never compound or rerun it."""
    if not 0.1 <= float(brightness) <= 3.0:
        raise gr.Error("Output brightness must be between 0.1 and 3.0.")
    if image is None:
        return None, details
    result = ImageEnhance.Brightness(image).enhance(float(brightness))
    return result, f"{details}\nOutput brightness: {float(brightness):.2f}×"


def project_badges():
    def badge_image(name):
        svg = (ROOT / "figure/badges" / f"{name}.svg").read_bytes()
        data = b64encode(svg).decode("ascii")
        return f'<img src="data:image/svg+xml;base64,{data}" alt="">'

    resources = (
        ("GitHub", "github", "https://github.com/caiyuanhao1998/Retinexformer"),
        ("Zhihu", "zhihu", "https://zhuanlan.zhihu.com/p/657927878"),
        ("arXiv", "arxiv", "https://arxiv.org/abs/2303.06705"),
        ("Project page", "project", "https://caiyuanhao1998.github.io/project/Retinexformer/"),
        ("NTIRE 2024 leaderboard", "ntire", "https://codalab.lisn.upsaclay.fr/competitions/17640#results"),
    )
    badges = [(label, url, badge_image(name)) for label, name, url in resources]
    logo = badge_image("huggingface")
    for label, brand, resource, url in (
        ("Hugging Face models", "Hugging Face", "models", "https://huggingface.co/CaiYuanhao/Retinexformer"),
        ("Gradio online demo", "Gradio", "online demo", "https://huggingface.co/spaces/CaiYuanhao/Retinexformer"),
    ):
        badge = (f'<span class="hub-brand">{logo}<span>{brand}</span></span>'
                 f'<span class="hub-resource">{resource}</span>')
        badges.append((label, url, badge))
    current_space_url = f"https://huggingface.co/spaces/{os.getenv('SPACE_ID', '')}"
    links = (f'<a href="{url}" aria-label="{label}" title="{label}" target="_blank" '
             f'rel="noopener noreferrer">{badge}</a>' for label, url, badge in badges if url != current_space_url)
    return '<nav aria-label="Project resources">' + "".join(links) + '</nav>'


def build_demo(enhancer, *, max_size_choices=None, default_max_size=1280, on_success=None, usage=None):
    sizes = max_size_choices if max_size_choices is not None else [
        ("512 px", 512), ("1024 px", 1024),
        ("1280 px", 1280), ("2048 px", 2048),
    ]
    examples = sorted((ROOT / "demo/examples").glob("*.png"))
    theme = gr.themes.Base(primary_hue="indigo", neutral_hue="slate", font=("Inter", "system-ui", "sans-serif")).set(
        body_background_fill="#f5f7fb", border_color_primary="#d6deea",
        body_text_color_subdued="#475870", body_text_color_subdued_dark="*neutral_300",
        button_primary_background_fill="#3659a1", button_primary_background_fill_hover="#294783",
        button_primary_text_color="white", button_primary_text_color_dark="white",
        button_primary_background_fill_dark="#425fa6", block_shadow="none", layout_gap="14px",
        slider_color="#3659a1", slider_color_dark="#a5b7ff",
    )
    with gr.Blocks(title="Retinexformer · ICCV 2023", theme=theme,
                   css_paths=ROOT / "demo.css", analytics_enabled=False) as demo:
        with gr.Row(elem_id="rx-header"):
            gr.HTML('<h1>Retinexformer <span>· ICCV 2023</span></h1>',
                    elem_id="rx-title", padding=False)
            if usage is not None:
                usage.render_header()
            gr.HTML(project_badges(), elem_id="rx-badges", padding=False)

        base_image = gr.State(None)
        # Keep the existing /enhance response (PNG, details) for API clients.
        details_output = gr.Textbox(visible=False)
        with gr.Row(elem_id="rx-workspace"):
            with gr.Column(min_width=0, elem_id="rx-input-pane", elem_classes="rx-pane"):
                source = gr.Image(label="Low-light image", type="pil", sources=["upload"], show_share_button=True,
                                  height="var(--rx-image-height)", elem_id="rx-source")
                if examples:
                    thumbs = gr.Examples(examples=[[str(path)] for path in examples], inputs=source,
                                         elem_id="rx-examples", examples_per_page=5, cache_examples=False)
                    thumbs.dataset.show_label = False
                weights = gr.Dropdown(choices=list(enhancer.checkpoints), value=enhancer.default_weight(),
                                      label="Model weights", filterable=False, elem_id="rx-model")
                with gr.Row(elem_id="rx-actions"):
                    run = gr.Button("Enhance image", variant="primary", elem_id="rx-run")
                    clear = gr.ClearButton(value="Clear images", elem_id="rx-clear")
            with gr.Column(min_width=0, elem_id="rx-output-pane", elem_classes="rx-pane"):
                result = gr.Image(label="Enhanced result", type="pil", format="png", interactive=False,
                                  show_download_button=True, show_share_button=True,
                                  height="var(--rx-image-height)", elem_id="rx-result")
                with gr.Accordion("Advanced settings", open=True, elem_id="rx-advanced"):
                    with gr.Row(elem_id="rx-settings"):
                        gamma = gr.Slider(minimum=0.1, maximum=5.0, value=1.0, step=0.01,
                                          label="Input gamma", elem_id="rx-gamma")
                        brightness = gr.Slider(minimum=0.1, maximum=3.0, value=1.0, step=0.01,
                                               label="Output brightness", elem_id="rx-brightness")
                    with gr.Row(elem_id="rx-options"):
                        max_size = gr.Dropdown(choices=sizes, value=default_max_size, label="Max image size",
                                               filterable=False, elem_id="rx-size")
                        ensemble = gr.Checkbox(value=False, label="Use self-ensemble", elem_id="rx-ensemble")
        clear.add([source, result])

        if usage is None:
            def refresh_weights(selected):
                choices = enhancer.refresh()
                value = selected if selected in choices else enhancer.default_weight()
                return gr.Dropdown(choices=choices, value=value)

            demo.load(refresh_weights, inputs=weights, outputs=weights, queue=False,
                      show_progress="hidden", api_name="refresh_weights")

        def enhance(image, weight, gamma_value, size, use_ensemble, brightness_value):
            if image is None:
                raise gr.Error("Upload a low-light image or select an example.")
            if gamma_value is None or brightness_value is None:
                raise gr.Error("Enter a number for input gamma and output brightness.")
            original, details = enhancer.process(image, weight, gamma_value, size, use_ensemble)
            adjusted, message = apply_brightness(original, brightness_value, details)
            if on_success is not None:
                on_success()
            return adjusted, message, original

        def update_brightness(image, value):
            if image is None or value is None:
                return gr.skip()
            return apply_brightness(image, value)[0]

        source.change(lambda: (None, None), outputs=[result, base_image], queue=False, api_name=False)
        clear.click(lambda: None, outputs=base_image, queue=False, api_name=False)
        generation = run.click(enhance, [source, weights, gamma, max_size, ensemble, brightness],
                               [result, details_output, base_image], api_name="enhance", concurrency_limit=1,
                               show_progress_on=result)
        # Also pick up brightness changes made while a new image was being enhanced.
        gr.on([brightness.change, base_image.change], update_brightness, [base_image, brightness], result,
              queue=False, trigger_mode="always_last", show_progress="hidden", api_name=False)
        demo.load(fn=None, js="""() => {
            document.querySelectorAll("#rx-examples button.gallery-item").forEach((button, index) => {
                button.setAttribute("aria-label", `Select example ${index + 1}`);
            });
            // Give the local toolbar the same discussion destination as the hosted demo.
            if (!window.__gradio_space__) {
                const shareSpace = "CaiYuanhao/Retinexformer";
                window.__gradio_space__ = shareSpace;
                document.addEventListener("gradio", ({detail}) => {
                    if (detail?.event !== "share" || !detail.data?.description) return;
                    const url = new URL(`https://huggingface.co/spaces/${shareSpace}/discussions/new`);
                    url.searchParams.set("description", detail.data.description);
                    window.open(url.toString(), "_blank", "noopener,noreferrer");
                });
            }
            // In the Hub iframe, viewport units include the height Gradio reports for its footer.
            if (window.parent === window) return;
            function fitToHub() {
                if (!window.parentIFrame?.getPageInfo) return;
                window.removeEventListener("message", fitToHub);
                window.parentIFrame.getPageInfo(({clientHeight, offsetTop}) => {
                    const height = clientHeight - Math.max(0, offsetTop) - 54;
                    if (height > 0) document.documentElement.style.setProperty("--rx-hub-height", `${height}px`);
                });
            }
            window.addEventListener("message", fitToHub);
            fitToHub();
        }""", api_name=False)
        if usage is not None:
            usage.bind(demo, generation)
    return demo.queue(max_size=16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "pretrained_weights")
    parser.add_argument("--weights", type=Path, help="Optional initial checkpoint, including outside weights-dir")
    parser.add_argument("--opt", type=Path, default=ROOT / "Options/RetinexFormer_LOL_v1.yml",
                        help="YAML containing the matching RetinexFormer network_g architecture")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--cpu", action="store_true", help="Run on CPU; overrides --device")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio sharing link")
    args = parser.parse_args()
    try:
        enhancer = Enhancer(args.weights_dir, args.opt, "cpu" if args.cpu else args.device, args.weights)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not enhancer.checkpoints:
        print(f"No weights found. Download a Retinexformer .pth into {enhancer.weights_dir}, then reload the page.")
    build_demo(enhancer).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
