# mlex_lightlytrain_prototype

lightly_train DINOv3 EoMT models for image segmentation in MLExchange.

## Supported models

| UI name | lightly_train model |
|---|---|
| lightly_train DINOv3 ViTS16 EoMT | dinov3/vits16-eomt |
| lightly_train DINOv3 ViTS16 EoMT COCO | dinov3/vits16-eomt-coco |
| lightly_train DINOv3 ViTS16 EoMT Cityscapes | dinov3/vits16-eomt-cityscapes |

## Usage

```bash
# Train
python mlex_lightly/main.py example_yamls/example_lightly_train.yaml --train

# Inference
python mlex_lightly/main.py example_yamls/example_lightly_train.yaml
```

## Docker

```bash
docker build -t mlex_lightlytrain_prototype .
docker run --gpus all mlex_lightlytrain_prototype python mlex_lightly/main.py <yaml_path> --train
```