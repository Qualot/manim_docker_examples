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
