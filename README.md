# manim_docker_examples
manim example using docker

# installation
pulling manim docker image
```
docker pull manimcommunity/manim:stable
```

setup environment
```
source setup.sh
```


# usage
starting docker container
```
docker compose run --rm manim \
  manim -ql --media_dir output scene.py Demo
```

OpenGL rendering (with GPU)
```
docker compose -f compose.gpu.yaml   run --rm manim   manim --renderer=opengl   -ql   --media_dir output  four_bar_linkage/scene_3d_opengl.py CrossedFourBar
```

## Tendon length (PyTorch + OpenGL)

Train a two-output network on all 400 CSV rows using a Python environment
with NumPy and PyTorch. CPU training is sufficient. With uv installed, run

```bash
uv run --with numpy --with torch python four_bar_linkage/train_tendon_length.py
```

This saves the weights and normalization statistics in `output/tendon/model.pt`
and a 61 × 61 prediction grid in `output/tendon/predictions.npz`.
Repeat training after changing the CSV. Rendering only needs the grid.

```bash
docker compose -f compose.gpu.yaml run --rm manim \
  manim --renderer=opengl -ql --media_dir output \
  four_bar_linkage/scene_tendon_length.py TendonLength
```

The movie shows straight and curved lengths in CSV units against theta and
phi in radians. Output is `output/videos/scene_tendon_length/480p15/TendonLength.mp4`.
