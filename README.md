# CasualtyNet

**Casualty detection and posture classification for a rescue robot, using deep learning.**

CasualtyNet is the vision system of a rescue robot. From an RGB or thermal camera image it finds every person and outputs:

| Output | Example |
|---|---|
| Bounding box | `[412, 230, 690, 410]` |
| Posture | standing / sitting / lying / fallen |
| Confidence score | `0.87` |
| Casualty flag | `True` when a person stays lying or fallen for 5 frames |
| Head direction | `left` (one of 8 directions), so the robot knows how to approach |

> This is a **decision-support** system. A human operator always makes the final decision.

## Pipeline

```
Camera (RGB / thermal)
   -> Preprocessing + disaster augmentation (fog, smoke, low light, blur, noise, occlusion)
   -> Detector (YOLOv8n / YOLO11n / Faster R-CNN): box + posture + confidence
   -> YOLOv8-Pose: 17 body keypoints
   -> ByteTrack: same ID for each person across frames
   -> Casualty rule: lying/fallen for 5 frames in a row
   -> Head direction from keypoints
   -> Alert to the human operator
```

## Algorithms (12 learned models + supporting algorithms)

| Group | Models |
|---|---|
| Detection (3) | YOLOv8n (main), YOLO11n, Faster R-CNN ResNet-50 FPN |
| Pose (1) | YOLOv8n-Pose |
| Posture from keypoints (5) | Logistic Regression, SVM, Random Forest, XGBoost, MLP |
| Posture from image crops (3) | MobileNetV3-Large, EfficientNet-B0, ResNet-50 |
| Supporting | Augmentation, IoU, NMS, ByteTrack, 5-frame casualty rule, head direction, best-model selection |

The notebook trains all of them, scores them with the same evaluator, and picks the best real-time model automatically.

## Datasets

| Dataset | Used for | Link |
|---|---|---|
| FPDS + AI-generated (Extended) | Main posture data (robot-height camera) | https://universe.roboflow.com/rescue-robot-datasets/fpds-ai-generated-extended-dataset |
| Thermal Dogs and People | Thermal experiment | https://universe.roboflow.com/joseph-nelson/thermal-dogs-and-people |
| COCO 2017 keypoints (subset) | Extra posture crops | https://cocodataset.org |
| LLVIP (optional) | RGB + infrared fusion | https://bupt-ai-cz.github.io/LLVIP/ |

Datasets are **not** stored in this repository. The notebook downloads them (a free Roboflow API key is needed).

## Repository structure

```
CasualtyNet/
├── notebooks/
│   └── CasualtyNet_Code.ipynb        # full training + evaluation (Google Colab)
├── src/
│   └── casualtynet_infer.py          # run the trained model on images / video / webcam
├── docs/
│   └── CasualtyNet_Complete_Explanation.pdf
├── weights/                          # put best.pt / best.onnx here
├── results/                          # results CSV, charts, demo outputs
├── requirements.txt
└── LICENSE
```

## How to train (Google Colab)

1. Open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** → choose [`notebooks/CasualtyNet_Code.ipynb`](notebooks/CasualtyNet_Code.ipynb).
2. **Runtime → Change runtime type → T4 GPU**.
3. Make a free account at [roboflow.com](https://roboflow.com) → Settings → API Keys → copy the private key.
4. **Runtime → Run all**. Paste the API key when asked.
5. `MODE = "QUICK"` takes about 2–3 hours. Use `MODE = "FULL"` for final results.

Outputs: trained weights in `runs/*/weights/best.pt`, all metrics in `casualtynet_results.csv`, charts, a demo video and an ONNX model.

## How to run the trained model (your PC)

Download this repository (green **Code** button → **Download ZIP**, or `git clone` with the repository URL), then:

```bash
cd CasualtyNet
pip install -r requirements.txt

# copy your trained best.pt into weights/, then:
python src/casualtynet_infer.py --source path/to/image.jpg
python src/casualtynet_infer.py --source path/to/folder/
python src/casualtynet_infer.py --source path/to/video.mp4
python src/casualtynet_infer.py --source 0          # webcam
```

Results are saved in `results/`. Red boxes mark casualties with the head direction.

## Results

After training, all metrics (mAP50, mAP50-95, recall, precision, FPS, posture accuracy and F1) are saved in `results/casualtynet_results.csv`, with charts and confusion matrices in `results/`. The model is chosen automatically: the most robust detector that runs at 15 FPS or more.

## Deployment

The final model is exported to **ONNX** and can be converted to **TensorRT (FP16)** on an NVIDIA Jetson:

```bash
yolo export model=weights/best.pt format=engine half=True imgsz=640
```

## Limitations

- Public datasets do not fully match real battlefield or disaster scenes; part of the data is synthetic.
- Shadows or objects can look like a lying person, and lying does not always mean injured.
- Head direction is 2D (image plane only).

## License

Code: MIT License (see `LICENSE`). Datasets keep their own licenses: check each dataset page before reuse.
