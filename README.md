# ResUNETR

ResUNETR is a CNN–Transformer hybrid variant of UNETR for 3D medical image segmentation.

## Overview

Vision Transformers (ViT) have demonstrated strong global context modeling, and prior work suggests that CNN–Transformer hybrid architectures can outperform pure ViT models under certain settings. However, UNETR directly adopts a ViT as its encoder, which raises the question of whether explicitly strengthening local feature extraction can further improve performance in 3D medical image segmentation.

To investigate this, we propose **ResUNETR**, which integrates a 3D CNN backbone before the ViT encoder.

## Method

- Hybrid **3D ResNet34 + ViT + UNETR decoder** architecture  
- ResNet34 initialized with **Med3D pretrained weights** trained on **23 medical datasets**
- CNN backbone used as a **frozen local feature extractor**
- ResNet feature maps are fed into the ViT encoder
- Only the ViT encoder and decoder are trained

## Experiments

- **Dataset**: BTCV (multi-organ abdominal CT)
- **Baseline**: UNETR
- **Metric**: Dice score

## Results

ResUNETR achieves a Dice score approximately **0.01 lower than the UNETR baseline**, despite enhanced local feature modeling.

## Discussion

This result suggests that UNETR already captures sufficiently strong global representations, and that naïvely injecting CNN-based local features may reduce the representational flexibility of the transformer.

## Conclusion

Our findings indicate that CNN–Transformer hybrid designs do not necessarily improve performance for 3D medical image segmentation without careful architectural alignment.
