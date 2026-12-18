"""
CasualtyNet - run the trained model on an image, a folder, a video or a webcam.

Examples
    python src/casualtynet_infer.py --source test.jpg
    python src/casualtynet_infer.py --source images_folder/
    python src/casualtynet_infer.py --source video.mp4
    python src/casualtynet_infer.py --source 0            # webcam

Output: annotated images / video in results/ and a printed list of detections.
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

DIRS = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]
CASUALTY_KEYS = ("fall", "lying", "laying", "lie")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def box_iou(a, boxes):
    """IoU between one box a (x1, y1, x2, y2) and many boxes (N, 4)."""
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(a[0], boxes[:, 0]); y1 = np.maximum(a[1], boxes[:, 1])
    x2 = np.minimum(a[2], boxes[:, 2]); y2 = np.minimum(a[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(a) + area(boxes) - inter + 1e-9)


def head_direction(kp):
    """Direction of the head in the image, from feet (or hips) to shoulders."""
    seen = lambda i: kp[i][0] > 0 or kp[i][1] > 0
    if not (seen(5) and seen(6)):
        return None
    head = (kp[5] + kp[6]) / 2
    if seen(15) and seen(16):
        feet = (kp[15] + kp[16]) / 2
    elif seen(11) and seen(12):
        feet = (kp[11] + kp[12]) / 2
    else:
        return None
    ang = math.degrees(math.atan2(-(head[1] - feet[1]), head[0] - feet[0])) % 360
    return DIRS[int(((ang + 22.5) % 360) // 45)]


class CasualtyNet:
    def __init__(self, det_weights, pose_weights="yolov8n-pose.pt", conf=0.4, lying_frames=5, device=None):
        self.det, self.pose = YOLO(det_weights), YOLO(pose_weights)
        self.names, self.conf, self.need, self.device = self.det.names, conf, lying_frames, device
        self.count = {}

    def is_casualty_class(self, name):
        return any(k in name.lower() for k in CASUALTY_KEYS)

    def __call__(self, img, video=False):
        kw = dict(conf=self.conf, verbose=False, device=self.device)
        r = (self.det.track(img, persist=True, **kw) if video else self.det.predict(img, **kw))[0]
        p = self.pose.predict(img, conf=0.25, verbose=False, device=self.device)[0]
        pboxes = p.boxes.xyxy.cpu().numpy() if p.boxes is not None else np.zeros((0, 4))
        kps = p.keypoints.xy.cpu().numpy() if (p.keypoints is not None and len(pboxes)) else None
        ids = r.boxes.id.int().tolist() if (video and r.boxes.id is not None) else list(range(len(r.boxes)))

        vis, out = img.copy(), []
        th, fs = max(2, img.shape[1] // 400), max(0.5, img.shape[1] / 1400)
        for i, tid in enumerate(ids):
            box = r.boxes.xyxy[i].cpu().numpy()
            cls = self.names[int(r.boxes.cls[i])]
            score = float(r.boxes.conf[i])
            self.count[tid] = self.count.get(tid, 0) + 1 if self.is_casualty_class(cls) else 0
            casualty = self.count[tid] >= (self.need if video else 1)
            direction = None
            if kps is not None:
                iou = box_iou(box, pboxes); j = int(iou.argmax())
                if iou[j] > 0.3:
                    direction = head_direction(kps[j])
            color = (0, 0, 255) if casualty else (0, 200, 0)
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, th)
            label = f"{cls} {score:.2f}" + (f" | CASUALTY head:{direction or '?'}" if casualty else "")
            cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 2)
            out.append(dict(id=tid, posture=cls, conf=round(score, 3), casualty=casualty,
                            head_direction=direction, box=[round(float(v), 1) for v in box]))
        return vis, out


def main():
    ap = argparse.ArgumentParser(description="CasualtyNet inference")
    ap.add_argument("--weights", default="weights/best.pt", help="trained detector (best.pt)")
    ap.add_argument("--pose", default="yolov8n-pose.pt", help="pose model (downloaded automatically)")
    ap.add_argument("--source", required=True, help="image, folder, video file, or 0 for webcam")
    ap.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    ap.add_argument("--frames", type=int, default=5, help="frames in a row before a casualty alert (video)")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--show", action="store_true", help="show a window while processing video")
    args = ap.parse_args()

    net = CasualtyNet(args.weights, args.pose, args.conf, args.frames)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    src = args.source

    is_cam = src.isdigit()
    path = Path(src)
    if is_cam or path.suffix.lower() in VID_EXT:
        cap = cv2.VideoCapture(int(src) if is_cam else src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"Cannot open {src}")
        h, w = frame.shape[:2]
        out_path = out_dir / ("webcam.mp4" if is_cam else f"{path.stem}_casualtynet.mp4")
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        while ok:
            vis, dets = net(frame, video=True)
            writer.write(vis)
            for d in dets:
                if d["casualty"]:
                    print("CASUALTY", d)
            if args.show or is_cam:
                cv2.imshow("CasualtyNet", vis)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            ok, frame = cap.read()
        writer.release(); cap.release(); cv2.destroyAllWindows()
        print("Saved", out_path)
    else:
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT) if path.is_dir() else [path]
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print("skip", f); continue
            vis, dets = net(img)
            cv2.imwrite(str(out_dir / f"{f.stem}_casualtynet.jpg"), vis)
            print(f.name, dets)
        print("Saved results to", out_dir)


if __name__ == "__main__":
    main()
