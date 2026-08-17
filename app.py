import sys
import os
import io
import uuid
import time
import base64
import numpy as np
from PIL import Image, ImageStat
import torch
import torchvision.transforms.functional as TF
from torchvision import transforms
from skimage.measure import shannon_entropy
import pyiqa
import importlib.util

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Add directories to sys.path
sys.path.insert(0, "./SwinLLIE")

from swinllie import SwinLLIE
from swinllie.utils import calculate_psnr, calculate_ssim
print("✅ Using SwinLLIE's calculate_psnr & calculate_ssim")

# ── SwinLLIE ──
CHECKPOINT_PATH = "./pth/best.pth"
quality_model = SwinLLIE()
ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
quality_model.load_state_dict(ckpt["model_state_dict"], strict=False)
quality_model = quality_model.to(DEVICE).eval()
print("✅ SwinLLIE (quality) loaded!")

# ── Zero-DCE shared loader ──
ZDCE_DIR    = "./Zero_DCE-LowLight"
ZDCE_CODE   = f"{ZDCE_DIR}/Zero-DCE/Zero-DCE_code"

spec = importlib.util.spec_from_file_location("zdce_model", f"{ZDCE_CODE}/model.py")
zdce_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zdce_module)
enhance_net_nopool = zdce_module.enhance_net_nopool

ZDCE_CKPT_DARK = "./pth/Epoch99.pth"
zdce_model_dark = enhance_net_nopool()
ckpt1 = torch.load(ZDCE_CKPT_DARK, map_location=DEVICE, weights_only=False)
md1 = zdce_model_dark.state_dict()
md1.update({k: v for k, v in ckpt1.items() if k in md1})
zdce_model_dark.load_state_dict(md1)
zdce_model_dark = zdce_model_dark.to(DEVICE).eval()
print("✅ Zero-DCE Model 1 (dark) loaded!")

ZDCE_CKPT_VERY_DARK = "./pth/Epoch99.pth"
zdce_model_very_dark = enhance_net_nopool()
ckpt2 = torch.load(ZDCE_CKPT_VERY_DARK, map_location=DEVICE, weights_only=False)
md2 = zdce_model_very_dark.state_dict()
md2.update({k: v for k, v in ckpt2.items() if k in md2})
zdce_model_very_dark.load_state_dict(md2)
zdce_model_very_dark = zdce_model_very_dark.to(DEVICE).eval()
print("✅ Zero-DCE Model 2 (very_dark) loaded!")

# ── Brightness Classifier ──
CLASSIFIER_DIR = "./Bclassify"
sys.path.insert(0, CLASSIFIER_DIR)

classifier_spec = importlib.util.spec_from_file_location(
    "classifier_model", f"{CLASSIFIER_DIR}/model.py"
)
classifier_module = importlib.util.module_from_spec(classifier_spec)
classifier_spec.loader.exec_module(classifier_module)

CLASSIFIER_CKPT = "./pth/model.pth"

classifier_model = classifier_module.get_model(num_classes=2)
if os.path.exists(CLASSIFIER_CKPT):
    classifier_model.load_state_dict(torch.load(CLASSIFIER_CKPT, map_location=DEVICE, weights_only=False))
    print("✅ Brightness classifier loaded!")
else:
    print("⚠️  classifier model.pth not found — brightness fallback only")

classifier_model = classifier_model.to(DEVICE).eval()

classifier_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

CLASSIFIER_CLASSES = ['dark', 'very_dark']

# ── DiffuNet ──
DIFFUNET_DIR = "./Diffusion_new_final"
sys.path.insert(0, DIFFUNET_DIR)

diffunet_config_spec = importlib.util.spec_from_file_location(
    "diffunet_config", f"{DIFFUNET_DIR}/config.py"
)
diffunet_config_module = importlib.util.module_from_spec(diffunet_config_spec)
diffunet_config_spec.loader.exec_module(diffunet_config_module)

diffunet_model_spec = importlib.util.spec_from_file_location(
    "diffunet_model", f"{DIFFUNET_DIR}/model.py"
)
diffunet_model_module = importlib.util.module_from_spec(diffunet_model_spec)
diffunet_model_spec.loader.exec_module(diffunet_model_module)

diffunet_diffusion_spec = importlib.util.spec_from_file_location(
    "diffunet_diffusion", f"{DIFFUNET_DIR}/diffusion.py"
)
diffunet_diffusion_module = importlib.util.module_from_spec(diffunet_diffusion_spec)
diffunet_diffusion_spec.loader.exec_module(diffunet_diffusion_module)

DIFFUNET_CKPT = "./pth/final.pth"

diffunet_model = diffunet_model_module.ResidualConditionedUNet().to(DEVICE)
diffunet_engine = diffunet_diffusion_module.DiffusionEngine()

diffunet_ckpt = torch.load(DIFFUNET_CKPT, map_location=DEVICE, weights_only=False)
if "ema" in diffunet_ckpt:
    diffunet_model.load_state_dict(diffunet_ckpt["ema"])
    print("✅ DiffuNet loaded (EMA weights)!")
elif "model" in diffunet_ckpt:
    diffunet_model.load_state_dict(diffunet_ckpt["model"])
    print("✅ DiffuNet loaded (standard weights)!")
else:
    diffunet_model.load_state_dict(diffunet_ckpt)
    print("✅ DiffuNet loaded (raw state_dict)!")

diffunet_model.eval()

print("✅ ALL models loaded! (Zero-DCE×2, Classifier, SwinLLIE, DiffuNet)")

# ── Shared helpers ──
def tensor_to_pil(t):
    arr = t.squeeze(0).permute(1, 2, 0).cpu().numpy()
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def pil_to_tensor(img):
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

def pad_to_multiple(x, unit=32):
    H, W = x.shape[2], x.shape[3]
    pad_h = (unit - H % unit) % unit
    pad_w = (unit - W % unit) % unit
    return torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect"), H, W

def compute_metrics(orig_pil, enhanced_pil):
    orig_arr     = np.array(orig_pil)
    enhanced_arr = np.array(enhanced_pil)
    assert orig_arr.shape == enhanced_arr.shape
    p = round(float(calculate_psnr(orig_arr, enhanced_arr)), 2)
    s = round(float(calculate_ssim(orig_arr, enhanced_arr)), 4)
    return p, s

IQA_CACHE_DIR = "./model_cache/pyiqa"
NIQE_MODEL_PATH = f"{IQA_CACHE_DIR}/niqe_modelparameters.mat"
BRISQUE_MODEL_PATH = f"{IQA_CACHE_DIR}/brisque_svm_weights.pth"

_niqe_metric = pyiqa.create_metric(
    "niqe",
    device=DEVICE,
    pretrained_model_path=NIQE_MODEL_PATH,
)
_brisque_metric = pyiqa.create_metric(
    "brisque",
    device=DEVICE,
    pretrained_model_path=BRISQUE_MODEL_PATH,
)
print("✅ IQA metrics (NIQE/BRISQUE) loaded!")

def compute_niqe(enhanced_pil: Image.Image) -> float:
    x = pil_to_tensor(enhanced_pil).to(DEVICE)
    with torch.no_grad():
        return round(float(_niqe_metric(x).item()), 4)

def compute_brisque(enhanced_pil: Image.Image) -> float:
    x = pil_to_tensor(enhanced_pil).to(DEVICE)
    with torch.no_grad():
        return round(float(_brisque_metric(x).item()), 4)

def compute_entropy(enhanced_pil: Image.Image) -> float:
    gray = np.array(enhanced_pil.convert("L"), dtype=np.uint8)
    return round(float(shannon_entropy(gray)), 4)

def compute_contrast(enhanced_pil: Image.Image) -> float:
    gray = np.array(enhanced_pil.convert("L"), dtype=np.float32) / 255.0
    return round(float(np.std(gray)), 4)

def compute_additional_metrics(enhanced_pil: Image.Image):
    try:
        niqe = compute_niqe(enhanced_pil)
        brisque = compute_brisque(enhanced_pil)
    except Exception as e:
        print(f"⚠️ NIQE/BRISQUE unavailable: {e}")
        niqe, brisque = None, None

    entropy = compute_entropy(enhanced_pil)
    contrast = compute_contrast(enhanced_pil)

    return {
        "niqe": niqe,
        "entropy": entropy,
        "contrast": contrast,
        "brisque": brisque,
    }

TILE_SIZE    = 512
TILE_OVERLAP = 32

def tile_inference(x, mdl, tile=TILE_SIZE, overlap=TILE_OVERLAP):
    B, C, H, W = x.shape
    stride = tile - overlap
    def get_starts(dim):
        if dim <= tile:
            return [0]
        starts = list(range(0, dim - tile, stride))
        if starts[-1] + tile < dim:
            starts.append(dim - tile)
        return starts
    h_starts = get_starts(H)
    w_starts = get_starts(W)
    output = torch.zeros(B, C, H, W, dtype=x.dtype, device=x.device)
    weight = torch.zeros(B, 1, H, W, dtype=x.dtype, device=x.device)
    with torch.no_grad():
        for hs in h_starts:
            he = min(hs + tile, H)
            for ws in w_starts:
                we = min(ws + tile, W)
                tile_in  = x[:, :, hs:he, ws:we]
                tile_out = mdl(tile_in)
                output[:, :, hs:he, ws:we] += tile_out
                weight[:, :, hs:he, ws:we] += 1.0
                if x.device.type == "cuda":
                    torch.cuda.empty_cache()
    return output / weight.clamp(min=1e-8)

def classify_brightness(img: Image.Image) -> str:
    grayscale = img.convert('L')
    stat = ImageStat.Stat(grayscale)
    avg_brightness = stat.mean[0]
    if avg_brightness > 80:
        return 'dark'
    input_tensor = classifier_transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = classifier_model(input_tensor)
        _, predicted = outputs.max(1)
        category = CLASSIFIER_CLASSES[predicted.item()]
    return category

def _run_zdce(img_bytes: bytes, zdce_model, iterations: int):
    start = time.time()
    orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x = pil_to_tensor(orig).to(DEVICE)
    padded, H, W = pad_to_multiple(x, unit=32)

    with torch.no_grad():
        out = padded
        for _ in range(iterations):
            model_out = zdce_model(out)
            out = model_out[0] if isinstance(model_out, (tuple, list)) else model_out

    out = out[:, :, :H, :W]
    enhanced = tensor_to_pil(out)
    p, s = compute_metrics(orig, enhanced)
    extra = compute_additional_metrics(enhanced)
    buf = io.BytesIO(); enhanced.save(buf, format="PNG")
    elapsed = round(time.time() - start, 2)
    return buf.getvalue(), p, s, extra["niqe"], extra["entropy"], extra["contrast"], extra["brisque"], elapsed

def enhance_fast(img_bytes: bytes):
    orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    category = classify_brightness(orig)
    print(f"🔍 Classified as: {category}")

    if category == "very_dark":
        result = _run_zdce(img_bytes, zdce_model_very_dark, iterations=2)
        return result + (category,)
    else:
        result = _run_zdce(img_bytes, zdce_model_dark, iterations=1)
        return result + (category,)

def enhance_quality(img_bytes: bytes):
    start = time.time()
    orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x = pil_to_tensor(orig).to(DEVICE)
    out = tile_inference(x, quality_model, tile=TILE_SIZE, overlap=TILE_OVERLAP)
    enhanced = tensor_to_pil(out)
    p, s = compute_metrics(orig, enhanced)
    extra = compute_additional_metrics(enhanced)
    buf = io.BytesIO(); enhanced.save(buf, format="PNG")
    elapsed = round(time.time() - start, 2)
    return buf.getvalue(), p, s, extra["niqe"], extra["entropy"], extra["contrast"], extra["brisque"], elapsed

def _pad_to_multiple_of_8(img: Image.Image):
    w, h = img.size
    new_w = ((w + 7) // 8) * 8
    new_h = ((h + 7) // 8) * 8
    pad_w = new_w - w
    pad_h = new_h - h
    padded = TF.pad(img, [0, 0, pad_w, pad_h], fill=0)
    return padded, (w, h)

def enhance_diffunet(img_bytes: bytes):
    start = time.time()
    orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    low_padded, original_size = _pad_to_multiple_of_8(orig)
    low_tensor = (TF.to_tensor(low_padded) - 0.5) * 2.0
    low_tensor = low_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        gen_tensor = diffunet_engine.sample(diffunet_model, low_tensor)

    gen_tensor = (gen_tensor + 1.0) / 2.0
    gen_tensor = torch.clamp(gen_tensor, 0.0, 1.0)

    enhanced = TF.to_pil_image(gen_tensor.squeeze(0).cpu())
    enhanced = enhanced.crop((0, 0, original_size[0], original_size[1]))

    p, s = compute_metrics(orig, enhanced)
    extra = compute_additional_metrics(enhanced)

    buf = io.BytesIO()
    enhanced.save(buf, format="PNG")
    elapsed = round(time.time() - start, 2)

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return buf.getvalue(), p, s, extra["niqe"], extra["entropy"], extra["contrast"], extra["brisque"], elapsed

app = FastAPI(title="Low-Light Enhancement API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSIONS: dict[str, bytes] = {}

class QualityRequest(BaseModel):
    session_id: str

@app.get("/")
def root():
    return {"status": "ok", "gpu": DEVICE}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "gpu": DEVICE,
        "cuda_name": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "N/A",
        "models": {
            "fast": ["zerodce_dark", "zerodce_very_dark"],
            "quality": "swinllie",
            "diffunet": "diffunet",
            "classifier": "brightness_classifier",
        },
    }

@app.post("/api/enhance/fast")
async def api_enhance_fast(image: UploadFile = File(...)):
    allowed = {"image/jpeg", "image/jpg", "image/png"}
    if image.content_type not in allowed:
        raise HTTPException(400, "Only JPG / PNG allowed.")
    contents = await image.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 10 MB).")

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = contents

    try:
        enhanced_bytes, p, s, niqe, entropy, contrast, brisque, elapsed, category = enhance_fast(contents)
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, str(e))

    orig_b64     = base64.b64encode(contents).decode()
    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()

    return {
        "success": True,
        "session_id": session_id,
        "original_url": f"data:image/png;base64,{orig_b64}",
        "image_url":    f"data:image/png;base64,{enhanced_b64}",
        "psnr": p, "ssim": s,
        "niqe": niqe, "entropy": entropy, "contrast": contrast, "brisque": brisque,
        "mode": "fast",
        "model_used": f"zerodce_{category}",
        "brightness_class": category,
        "processing_time": elapsed,
    }

@app.post("/api/enhance/quality")
async def api_enhance_quality(req: QualityRequest):
    contents = SESSIONS.get(req.session_id)
    if contents is None:
        raise HTTPException(404, "Session not found. Please upload image again.")
    try:
        enhanced_bytes, p, s, niqe, entropy, contrast, brisque, elapsed = enhance_quality(contents)
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, str(e))

    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()
    return {
        "success": True,
        "session_id": req.session_id,
        "image_url": f"data:image/png;base64,{enhanced_b64}",
        "psnr": p, "ssim": s,
        "niqe": niqe, "entropy": entropy, "contrast": contrast, "brisque": brisque,
        "mode": "quality",
        "model": "swinllie",
        "processing_time": elapsed,
    }

@app.post("/api/enhance/diffunet")
async def api_enhance_diffunet(req: QualityRequest):
    contents = SESSIONS.get(req.session_id)
    if contents is None:
        raise HTTPException(404, "Session not found. Please upload image again.")
    try:
        enhanced_bytes, p, s, niqe, entropy, contrast, brisque, elapsed = enhance_diffunet(contents)
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, str(e))

    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()
    return {
        "success": True,
        "session_id": req.session_id,
        "image_url": f"data:image/png;base64,{enhanced_b64}",
        "psnr": p, "ssim": s,
        "niqe": niqe, "entropy": entropy, "contrast": contrast, "brisque": brisque,
        "mode": "quality",
        "model": "diffunet",
        "processing_time": elapsed,
    }

@app.post("/api/enhance/zdce_dark")
async def api_enhance_zdce_dark(req: QualityRequest):
    contents = SESSIONS.get(req.session_id)
    if contents is None:
        raise HTTPException(404, "Session not found. Please upload image again.")
    try:
        enhanced_bytes, p, s, niqe, entropy, contrast, brisque, elapsed = _run_zdce(contents, zdce_model_dark, iterations=1)
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, str(e))

    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()
    return {
        "success": True,
        "session_id": req.session_id,
        "image_url": f"data:image/png;base64,{enhanced_b64}",
        "psnr": p, "ssim": s,
        "niqe": niqe, "entropy": entropy, "contrast": contrast, "brisque": brisque,
        "mode": "quality",
        "model": "zerodce_dark",
        "processing_time": elapsed,
    }

@app.post("/api/enhance/zdce_very_dark")
async def api_enhance_zdce_very_dark(req: QualityRequest):
    contents = SESSIONS.get(req.session_id)
    if contents is None:
        raise HTTPException(404, "Session not found. Please upload image again.")
    try:
        enhanced_bytes, p, s, niqe, entropy, contrast, brisque, elapsed = _run_zdce(contents, zdce_model_very_dark, iterations=2)
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, str(e))

    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()
    return {
        "success": True,
        "session_id": req.session_id,
        "image_url": f"data:image/png;base64,{enhanced_b64}",
        "psnr": p, "ssim": s,
        "niqe": niqe, "entropy": entropy, "contrast": contrast, "brisque": brisque,
        "mode": "quality",
        "model": "zerodce_very_dark",
        "processing_time": elapsed,
    }

@app.post("/api/enhance/zerodce")
async def api_enhance_zerodce(image: UploadFile = File(...)):
    allowed = {"image/jpeg", "image/jpg", "image/png"}
    if image.content_type not in allowed:
        raise HTTPException(400, "Only JPG / PNG allowed.")
    contents = await image.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 10 MB).")

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = contents

    try:
        enhanced_bytes, p, s, niqe, entropy, contrast, brisque, elapsed, category = enhance_fast(contents)
    except Exception as e:
        raise HTTPException(500, str(e))

    orig_b64     = base64.b64encode(contents).decode()
    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()

    return {
        "success": True,
        "session_id": session_id,
        "original_url": f"data:image/png;base64,{orig_b64}",
        "image_url":    f"data:image/png;base64,{enhanced_b64}",
        "psnr": p, "ssim": s,
        "niqe": niqe, "entropy": entropy, "contrast": contrast, "brisque": brisque,
        "model": f"zerodce_{category}",
        "brightness_class": category,
        "processing_time": elapsed,
    }

@app.post("/api/enhance/swinllie")
async def api_enhance_swinllie(image: UploadFile = File(...)):
    allowed = {"image/jpeg", "image/jpg", "image/png"}
    if image.content_type not in allowed:
        raise HTTPException(400, "Only JPG / PNG allowed.")
    contents = await image.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 10 MB).")

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = contents

    try:
        enhanced_bytes, p, s, niqe, entropy, contrast, brisque, elapsed = enhance_quality(contents)
    except Exception as e:
        raise HTTPException(500, str(e))

    orig_b64     = base64.b64encode(contents).decode()
    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()

    return {
        "success": True,
        "session_id": session_id,
        "original_url": f"data:image/png;base64,{orig_b64}",
        "image_url":    f"data:image/png;base64,{enhanced_b64}",
        "psnr": p, "ssim": s,
        "niqe": niqe, "entropy": entropy, "contrast": contrast, "brisque": brisque,
        "model": "swinllie",
        "processing_time": elapsed,
    }

@app.post("/api/enhance/diffunet/upload")
async def api_enhance_diffunet_upload(image: UploadFile = File(...)):
    allowed = {"image/jpeg", "image/jpg", "image/png"}
    if image.content_type not in allowed:
        raise HTTPException(400, "Only JPG / PNG allowed.")
    contents = await image.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 10 MB).")

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = contents

    try:
        enhanced_bytes, p, s, niqe, entropy, contrast, brisque, elapsed = enhance_diffunet(contents)
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, str(e))

    orig_b64     = base64.b64encode(contents).decode()
    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()

    return {
        "success": True,
        "session_id": session_id,
        "original_url": f"data:image/png;base64,{orig_b64}",
        "image_url":    f"data:image/png;base64,{enhanced_b64}",
        "psnr": p, "ssim": s,
        "niqe": niqe, "entropy": entropy, "contrast": contrast, "brisque": brisque,
        "model": "diffunet",
        "processing_time": elapsed,
    }

if __name__ == "__main__":
    import uvicorn
    print("Starting Uvicorn server on port 7860")
    uvicorn.run(app, host="0.0.0.0", port=7860)
