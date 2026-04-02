const backendUrlEl = document.getElementById('backendUrl');

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const imageInput = document.getElementById('imageInput');
const imageSend = document.getElementById('imageSend');
const imageJson = document.getElementById('imageJson');

const videoInput = document.getElementById('videoInput');
const videoSend = document.getElementById('videoSend');
const videoJson = document.getElementById('videoJson');

function drawDetectionsOnCanvas(img, detections) {
	canvas.width = img.width;
	canvas.height = img.height;
	ctx.drawImage(img, 0, 0);
	ctx.lineWidth = 2;
	ctx.font = '14px sans-serif';
	for (const d of detections) {
		const [x1,y1,x2,y2] = d.bbox;
		ctx.strokeStyle = '#ff3b30';
		ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
		ctx.fillStyle = 'rgba(255,59,48,0.2)';
		ctx.fillRect(x1, y1 - 18, ctx.measureText(d.class_name).width + 60, 18);
		ctx.fillStyle = '#fff';
		ctx.fillText(`${d.class_name} ${d.confidence.toFixed(2)}`, x1 + 4, y1 - 4);
	}
}

imageSend.addEventListener('click', async () => {
	const file = imageInput.files && imageInput.files[0];
	if (!file) return alert('Select an image');
	const form = new FormData();
	form.append('file', file);
	const url = backendUrlEl.value.replace(/\/$/, '') + '/detect/image';
	const res = await fetch(url, { method: 'POST', body: form });
	const json = await res.json();
	imageJson.textContent = JSON.stringify(json, null, 2);
	const img = new Image();
	img.onload = () => drawDetectionsOnCanvas(img, json.detections || []);
	img.src = URL.createObjectURL(file);
});

videoSend.addEventListener('click', async () => {
	const file = videoInput.files && videoInput.files[0];
	if (!file) return alert('Select a video');
	const form = new FormData();
	form.append('file', file);
	const url = backendUrlEl.value.replace(/\/$/, '') + '/detect/video';
	const res = await fetch(url, { method: 'POST', body: form });
	const json = await res.json();
	videoJson.textContent = JSON.stringify(json, null, 2);
});