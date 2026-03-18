"""
app_full.py - Fix lỗi
"""

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from pathlib import Path  # ← THÊM DÒNG NÀY
import os, tempfile, shutil, zipfile, io, cv2, numpy as np, json

from gradeall2 import (
    detect_and_crop_boxes, load_pytorch_model, get_transform,
    parse_and_classify_boxes, extract_student_answers_120
)
from chamdiem import router as chamdiem_router, set_model as chamdiem_set_model

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(chamdiem_router)

MODEL, CLASSES, DEVICE, TRANSFORM = None, None, None, None

@app.on_event("startup")
async def load_model():
    global MODEL, CLASSES, DEVICE, TRANSFORM
    if os.path.exists("best_model.pth"):
        try:
            MODEL, CLASSES, DEVICE = load_pytorch_model("best_model.pth")
            TRANSFORM = get_transform()
            chamdiem_set_model(MODEL, CLASSES, DEVICE, TRANSFORM)
            print("✅ Model loaded!")
        except Exception as e:
            print(f"❌ Model load failed: {e}")
    else: 
        print("⚠️  Model not found")

# === CROP FUNCTIONS ===
def rotate_image(img, angle):
    if angle == 0: return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    cos, sin = np.abs(M[0,0]), np.abs(M[0,1])
    nW, nH = int(h*sin + w*cos), int(h*cos + w*sin)
    M[0,2] += nW/2 - w/2
    M[1,2] += nH/2 - h/2
    return cv2.warpAffine(img, M, (nW, nH), borderValue=(255,255,255))

def crop_with_params(img, p):
    if p.get('rotation_angle', 0) != 0: 
        img = rotate_image(img, p['rotation_angle'])
    h, w = img.shape[:2]
    t, b = int(h*p['top_percent']/100), int(h*p['bottom_percent']/100)
    l, r = int(w*p['left_percent']/100), int(w*p['right_percent']/100)
    return img[t:b, l:r]

# === GRADE FUNCTIONS ===
def format_output(results):
    out = []
    for r in results:
        q, a, s = r['question'], r['answer'], r['status']
        if s in ['OK','LOW_CONFIDENCE']: out.append(f"{q}{a}")
        elif s == 'EMPTY': out.append(f"{q}_")
        elif s == 'MULTIPLE': out.append(f"{q}{a}")
    return " ".join(out)

def process_single(img_path, temp_folder):
    try:
        if detect_and_crop_boxes(img_path, temp_folder) == 0:
            return {"error": "Không detect được ô", "output": "", "stats": {}, "details": []}
        
        boxes = parse_and_classify_boxes(temp_folder, MODEL, CLASSES, DEVICE, TRANSFORM)
        results, skipped = extract_student_answers_120(boxes)
        
        results_list = []
        for r in results:
            if isinstance(r, tuple):
                results_list.append({'question':r[0],'answer':r[1],'status':r[2],'confidence':r[3]})
            else:
                results_list.append(r)
        
        stats = {'OK':0,'LOW_CONFIDENCE':0,'EMPTY':0,'MULTIPLE':0}
        for r in results_list: 
            stats[r['status']] += 1
        
        # Cleanup temp boxes
        for f in Path(temp_folder).glob("o*.png"): 
            f.unlink()
        
        return {"output": format_output(results_list), "stats": stats, "details": results_list}
    except Exception as e:
        print(f"Error processing image: {e}")
        return {"error": str(e), "output": "", "stats": {}, "details": []}

# === API ROUTES ===
@app.post("/batch-crop")
async def batch_crop(files: List[UploadFile], params: str = Form(...)):
    try:
        p = json.loads(params)
        print(f"📦 Crop params: {p}")
        print(f"📁 Processing {len(files)} files")
        
        zip_buf = io.BytesIO()
        
        with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
            for idx, file in enumerate(files):
                print(f"  [{idx+1}/{len(files)}] Processing {file.filename}")
                
                # Read image
                content = await file.read()
                img_arr = np.frombuffer(content, np.uint8)
                img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                
                if img is None:
                    print(f"    ❌ Failed to decode {file.filename}")
                    continue
                
                # Crop
                cropped = crop_with_params(img, p)
                
                # Encode to JPG
                success, buf = cv2.imencode('.jpg', cropped)
                if success:
                    zf.writestr(file.filename, buf.tobytes())
                    print(f"    ✅ Done")
                else:
                    print(f"    ❌ Failed to encode")
        
        zip_buf.seek(0)
        print(f"✅ ZIP created successfully")
        
        return StreamingResponse(
            zip_buf, 
            media_type='application/zip', 
            headers={'Content-Disposition': 'attachment; filename=cropped.zip'}
        )
        
    except Exception as e:
        print(f"❌ Error in batch_crop: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

@app.post("/predict-batch")
async def predict_batch(files: List[UploadFile]):
    if not MODEL: 
        return {"error": "Model not loaded"}
    
    temp_base = tempfile.mkdtemp()
    results = []
    
    try:
        for file in files:
            fname = file.filename
            print(f"📝 Grading: {fname}")
            
            if fname.endswith('.zip'):
                zip_content = await file.read()
                with zipfile.ZipFile(io.BytesIO(zip_content)) as zf:
                    for name in zf.namelist():
                        if name.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                            path = os.path.join(temp_base, os.path.basename(name))
                            with open(path, 'wb') as f: 
                                f.write(zf.read(name))
                            
                            temp_boxes = os.path.join(temp_base, f"boxes_{name}")
                            os.makedirs(temp_boxes, exist_ok=True)
                            
                            result = process_single(path, temp_boxes)
                            result['filename'] = os.path.basename(name)
                            results.append(result)
                            
                            shutil.rmtree(temp_boxes, ignore_errors=True)
            else:
                path = os.path.join(temp_base, fname)
                with open(path, 'wb') as f: 
                    f.write(await file.read())
                
                temp_boxes = os.path.join(temp_base, f"boxes_{fname}")
                os.makedirs(temp_boxes, exist_ok=True)
                
                result = process_single(path, temp_boxes)
                result['filename'] = fname
                results.append(result)
                
                shutil.rmtree(temp_boxes, ignore_errors=True)
        
        return {"results": results}
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}
    finally:
        shutil.rmtree(temp_base, ignore_errors=True)

@app.get("/", response_class=HTMLResponse)
async def index():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    except:
        return "<h1>Error: index.html not found</h1>"

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*70)
    print("🚀 HỆ THỐNG CẮT & CHẤM BÀI TRẮC NGHIỆM")
    print("="*70)
    print("\n📝 Truy cập: http://localhost:8000")
    print("📋 Bấm Ctrl+C để thoát")
    print("="*70 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)