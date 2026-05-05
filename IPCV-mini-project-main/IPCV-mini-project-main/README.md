## Gun Detection using Python OpenCV (Web App)

Web-based college-level Image Processing project using **Flask + OpenCV + Ultralytics YOLO**.

### Features

- **Upload image** or **capture from webcam**
- Runs **YOLO detection** and returns an **annotated image** (bounding boxes + label)
- Displays:
  - **Gun Detected** (red) / **No Gun Detected** (green)
  - **Confidence score**
  - Whether the detection is using a **real weapon class** or a **simulated fallback**

### Project Structure

```
gun-detection-app/
├── backend/
│   ├── app.py
│   ├── model/
│   │   └── (YOLO model files here)
│   ├── utils/
│   │   └── detection.py
│   ├── static/
│   │   └── uploads/
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
└── README.md
```

### Important Note (About “Gun” Class)

Standard YOLO models trained on **COCO** (like `yolov8n.pt`) do **not** include a `"gun"` class.

This project is built to work end-to-end in two modes:

- **Real gun/weapon model mode (recommended)**:
  - Place your custom weapon-detection weights at `backend/model/best.pt`
  - The backend will automatically load it
- **Fallback simulation mode (default)**:
  - If no weapon class exists in the loaded model, it uses a known COCO class (default: `"cell phone"`) as a **simulation**
  - The UI will show **“Gun Detected (Simulated)”**

You can change the confidence threshold using an environment variable:

- `CONF_THRESH=0.35` (default is `0.25`)

---

## Setup & Run

### 1) Create a Python environment (recommended)

From the project root:

```bash
python -m venv .venv
```

Activate:

- Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

### 2) Install backend dependencies

```bash
pip install -r backend/requirements.txt
```

### 3) Run the Flask backend

```bash
python backend/app.py
```

Backend runs at:

- `http://127.0.0.1:5000`

Test health:

- `http://127.0.0.1:5000/health`

### 4) Open the frontend

Open `frontend/index.html` in your browser (double-click it).

- If your backend is on a different host/port, change **Backend URL** in the UI.

---

## API

### `POST /detect`

- **Content-Type**: `multipart/form-data`
- **Field name**: `image`

Response:

```json
{
  "detected": true,
  "simulated": false,
  "confidence": 0.87,
  "image_url": "/uploads/processed_<uuid>.jpg"
}
```

Open the returned image at:

- `http://127.0.0.1:5000/uploads/...`

---

## Using a Custom Weapon Model (best results)

1. Put your YOLO weights here:
   - `backend/model/best.pt`
2. Start the backend again:
   - `python backend/app.py`

The backend will prefer `best.pt` automatically.

---

## Troubleshooting

- **Webcam not working**:
  - Use `http://` or `https://` origins for stricter browsers. If `file://` blocks it, serve `frontend/` with a simple server.
- **Ultralytics downloads weights slowly**:
  - First run may download `yolov8n.pt` automatically.
- **Large images fail**:
  - Max upload size is 10MB (config in `backend/app.py`).

