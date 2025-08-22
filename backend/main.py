from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any
import os
import sys
import shutil
import tempfile
import uvicorn

# Ensure YOLOv7 repo is available locally for imports
YOLOV7_DIR = os.path.join(os.path.dirname(__file__), 'yolov7')
if not os.path.isdir(YOLOV7_DIR):
	import subprocess
	print('Cloning YOLOv7 into backend...')
	subprocess.run(['git', 'clone', 'https://github.com/WongKinYiu/yolov7.git', YOLOV7_DIR], check=True)

# Add to python path and import
if YOLOV7_DIR not in sys.path:
	sys.path.insert(0, YOLOV7_DIR)

import torch
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox
import numpy as np
import cv2

WEIGHTS_PATH = os.environ.get('WEIGHTS_PATH', os.path.join(os.path.dirname(__file__), 'weights', 'best.pt'))
DEVICE = 'cpu'

app = FastAPI(title='Fire/Smoke Detection API (YOLOv7)')
app.add_middleware(
	CORSMiddleware,
	allow_origins=['*'],
	allow_credentials=True,
	allow_methods=['*'],
	allow_headers=['*'],
)

model = None
model_stride = 32
model_names: List[str] = ['fire', 'smoke']


def load_model() -> None:
	global model, model_stride, model_names
	if not os.path.exists(WEIGHTS_PATH):
		raise FileNotFoundError(f"Weights not found at {WEIGHTS_PATH}. Place your trained best.pt there or set WEIGHTS_PATH env var.")
	model = attempt_load(WEIGHTS_PATH, map_location=DEVICE)
	model.eval()
	try:
		model_stride = int(model.stride.max()) if hasattr(model, 'stride') else 32
		model_names = model.names if hasattr(model, 'names') else model_names
	except Exception:
		pass


def preprocess_bgr(image_bgr: np.ndarray, img_size: int = 640) -> torch.Tensor:
	img = letterbox(image_bgr, new_shape=img_size, stride=model_stride, auto=True)[0]
	img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, to CHW
	img = np.ascontiguousarray(img)
	tensor = torch.from_numpy(img).float()
	tensor /= 255.0
	if tensor.ndimension() == 3:
		tensor = tensor.unsqueeze(0)
	return tensor


def run_inference(image_bgr: np.ndarray, conf_thres: float = 0.25, iou_thres: float = 0.45) -> List[Dict[str, Any]]:
	assert model is not None
	im = preprocess_bgr(image_bgr)
	with torch.no_grad():
		pred = model(im)[0]
	pred = non_max_suppression(pred, conf_thres, iou_thres, classes=None, agnostic=False)
	results: List[Dict[str, Any]] = []
	im_shape = im.shape[2:]
	for det in pred:
		if det is not None and len(det):
			det[:, :4] = scale_coords(im_shape, det[:, :4], im_shape).round()
			for *xyxy, conf, cls in reversed(det):
				bbox = [int(x) for x in xyxy]
				results.append({
					"bbox": bbox,
					"confidence": float(conf),
					"class_id": int(cls),
					"class_name": str(model_names[int(cls)]) if int(cls) < len(model_names) else str(int(cls)),
				})
	return results


@app.on_event('startup')
async def _startup():
	load_model()
	os.makedirs(os.path.join(os.path.dirname(__file__), 'tmp'), exist_ok=True)


@app.get('/health')
async def health():
	return {"status": "ok", "weights": os.path.basename(WEIGHTS_PATH)}


@app.post('/detect/image')
async def detect_image(file: UploadFile = File(...)):
	data = await file.read()
	np_img = np.frombuffer(data, np.uint8)
	img_bgr = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
	if img_bgr is None:
		return {"error": "Invalid image"}
	results = run_inference(img_bgr)
	return {"detections": results}


@app.post('/detect/video')
async def detect_video(file: UploadFile = File(...), stride_frames: int = 5):
	# Save to temp, sample frames for detections
	tmp_dir = os.path.join(os.path.dirname(__file__), 'tmp')
	os.makedirs(tmp_dir, exist_ok=True)
	with tempfile.NamedTemporaryFile(delete=False, dir=tmp_dir, suffix='.mp4') as tmp:
		content = await file.read()
		tmp.write(content)
		video_path = tmp.name
	cap = cv2.VideoCapture(video_path)
	frame_idx = 0
	all_results: List[Dict[str, Any]] = []
	while True:
		ret, frame = cap.read()
		if not ret:
			break
		if frame_idx % max(1, stride_frames) == 0:
			res = run_inference(frame)
			all_results.append({"frame": frame_idx, "detections": res})
		frame_idx += 1
	cap.release()
	try:
		os.remove(video_path)
	except Exception:
		pass
	return {"frames": len(all_results), "results": all_results[:100]}  # limit response size


if __name__ == '__main__':
	uvicorn.run(app, host='0.0.0.0', port=8000)