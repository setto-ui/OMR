"""
chamdiem.py - Tính năng chấm điểm trắc nghiệm với đáp án
Router này được include vào app4.py
"""

from fastapi import APIRouter, File, UploadFile, Form
from fastapi.responses import HTMLResponse
from typing import List
from pathlib import Path
import os, tempfile, shutil, json, cv2, numpy as np

# Import từ gradeall2
from gradeall2 import (
    parse_and_classify_boxes,
    extract_student_answers_120
)

router = APIRouter()

# MODEL được inject từ app4.py
_model_ref = {}

def set_model(model, classes, device, transform):
    """Gọi hàm này từ app4.py sau khi load model xong"""
    _model_ref['model']     = model
    _model_ref['classes']   = classes
    _model_ref['device']    = device
    _model_ref['transform'] = transform


# ================================================================
# LOGIC CHẤM ĐIỂM
# ================================================================

def grade_answers(student_answers: dict, answer_key: dict, total_questions: int) -> dict:
    """
    Chấm điểm dựa trên đáp án.
    student_answers: {1: 'A', 2: 'B', ...}
    answer_key:      {"1": "C", "2": "D", ...}
    """
    score_per_q = 10.0 / total_questions
    correct = 0
    details = []

    for q in range(1, total_questions + 1):
        student_ans = student_answers.get(q)
        correct_ans = answer_key.get(str(q)) or answer_key.get(q)

        if not student_ans or student_ans in ('EMPTY', '_'):
            status = 'EMPTY'
        elif student_ans == correct_ans:
            status = 'CORRECT'
            correct += 1
        else:
            status = 'WRONG'

        details.append({
            'question': q,
            'student':  student_ans or '_',
            'correct':  correct_ans or '?',
            'result':   status
        })

    return {
        'score':       round(correct * score_per_q, 2),
        'correct':     correct,
        'total':       total_questions,
        'score_per_q': round(score_per_q, 4),
        'details':     details
    }


# ================================================================
# API ENDPOINT
# ================================================================

@router.post("/grade-exam")
async def grade_exam(
    files:           List[UploadFile],
    answer_key:      str = Form(...),    # JSON: {"1":"C","2":"D",...}
    total_questions: str = Form(...),    # "40" | "80" | "100" | "120"
    ma_de:           str = Form(""),
    ma_hs:           str = Form("")
):
    model     = _model_ref.get('model')
    classes   = _model_ref.get('classes')
    device    = _model_ref.get('device')
    transform = _model_ref.get('transform')

    if not model:
        return {"error": "Model chưa load"}

    try:
        key = json.loads(answer_key)
        nq  = int(total_questions)
    except:
        return {"error": "answer_key hoặc total_questions không hợp lệ"}

    # Import detect ở đây để tránh circular import
    from gradeall2 import detect_and_crop_boxes

    temp_base   = tempfile.mkdtemp()
    all_results = []

    try:
        for file in files:
            fname = file.filename
            path  = os.path.join(temp_base, fname)
            with open(path, 'wb') as f:
                f.write(await file.read())

            temp_boxes = os.path.join(temp_base, f"boxes_{fname}")
            os.makedirs(temp_boxes, exist_ok=True)

            n = detect_and_crop_boxes(path, temp_boxes)
            if n == 0:
                all_results.append({
                    'filename': fname, 'ma_hs': ma_hs, 'ma_de': ma_de,
                    'error': 'Không detect được ô'
                })
                continue

            boxes_data = parse_and_classify_boxes(temp_boxes, model, classes, device, transform)
            results, _ = extract_student_answers_120(boxes_data)

            # Chuyển sang dict {câu: đáp án}
            student_answers = {}
            for r in results:
                q, a, status, conf = r if isinstance(r, tuple) else \
                    (r['question'], r['answer'], r['status'], r.get('confidence', 0))
                if status in ('OK', 'LOW_CONFIDENCE', 'MULTIPLE') and q <= nq:
                    student_answers[q] = a

            graded = grade_answers(student_answers, key, nq)

            all_results.append({
                'filename': fname,
                'ma_hs':   ma_hs,
                'ma_de':   ma_de,
                'score':   graded['score'],
                'correct': graded['correct'],
                'total':   graded['total'],
                'details': graded['details']
            })

            # Cleanup
            for f2 in Path(temp_boxes).glob("o*.png"):
                f2.unlink()

        return {"results": all_results}

    except Exception as e:
        import traceback; traceback.print_exc()
        return {"error": str(e)}
    finally:
        shutil.rmtree(temp_base, ignore_errors=True)


# ================================================================
# TRANG WEB
# ================================================================

@router.get("/cham-diem", response_class=HTMLResponse)
async def cham_diem_page():
    return """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Chấm Điểm Trắc Nghiệm</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #f0f4f8; color: #1a202c; }
  .header { background: linear-gradient(135deg, #667eea, #764ba2); color: white; padding: 24px 32px; }
  .header h1 { font-size: 24px; font-weight: 700; }
  .header p  { opacity: 0.85; margin-top: 4px; font-size: 14px; }
  .container { max-width: 1100px; margin: 28px auto; padding: 0 16px; display: grid; grid-template-columns: 380px 1fr; gap: 20px; }
  .card { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 1px 6px rgba(0,0,0,.08); }
  .card h2 { font-size: 16px; font-weight: 700; color: #4a5568; margin-bottom: 16px; display: flex; align-items: center; gap: 8px; }
  label { display: block; font-size: 13px; font-weight: 600; color: #4a5568; margin-bottom: 6px; margin-top: 14px; }
  input, select { width: 100%; padding: 9px 12px; border: 1.5px solid #e2e8f0; border-radius: 8px; font-size: 14px; outline: none; transition: border .2s; }
  input:focus, select:focus { border-color: #667eea; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .key-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-top: 10px; max-height: 340px; overflow-y: auto; padding-right: 4px; }
  .key-item { display: flex; flex-direction: column; align-items: center; }
  .key-item span { font-size: 11px; font-weight: 700; color: #718096; margin-bottom: 3px; }
  .key-item select { padding: 5px 2px; font-size: 13px; text-align: center; }
  .upload-zone { border: 2px dashed #cbd5e0; border-radius: 10px; padding: 28px; text-align: center; cursor: pointer; transition: all .2s; background: #f7fafc; }
  .upload-zone:hover, .upload-zone.drag { border-color: #667eea; background: #ebf4ff; }
  .upload-zone svg { width: 40px; height: 40px; color: #a0aec0; margin-bottom: 10px; }
  .upload-zone p { color: #718096; font-size: 14px; }
  #fileList { margin-top: 12px; display: flex; flex-direction: column; gap: 6px; }
  .file-item { display: flex; align-items: center; gap: 8px; background: #f7fafc; border-radius: 8px; padding: 8px 12px; font-size: 13px; }
  .file-item .name { flex: 1; color: #2d3748; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .btn { width: 100%; padding: 12px; border: none; border-radius: 10px; font-size: 15px; font-weight: 700; cursor: pointer; margin-top: 18px; transition: all .2s; }
  .btn-grade { background: linear-gradient(135deg, #667eea, #764ba2); color: white; }
  .btn-grade:hover { transform: translateY(-1px); box-shadow: 0 4px 15px rgba(102,126,234,.4); }
  .btn-grade:disabled { opacity: .6; cursor: not-allowed; transform: none; }
  .results-area { display: none; }
  .result-card { background: white; border-radius: 12px; padding: 20px; box-shadow: 0 1px 6px rgba(0,0,0,.08); margin-bottom: 16px; }
  .result-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; flex-wrap: wrap; gap: 8px; }
  .result-header h3 { font-size: 15px; font-weight: 700; color: #2d3748; }
  .score-badge { border-radius: 20px; padding: 6px 18px; font-size: 20px; font-weight: 800; color: white; }
  .score-badge.high { background: linear-gradient(135deg, #48bb78, #38a169); }
  .score-badge.mid  { background: linear-gradient(135deg, #ed8936, #dd6b20); }
  .score-badge.low  { background: linear-gradient(135deg, #fc8181, #e53e3e); }
  .meta { font-size: 13px; color: #718096; }
  .detail-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(110px, 1fr)); gap: 6px; margin-top: 14px; }
  .detail-item { border-radius: 8px; padding: 8px 10px; font-size: 12px; display: flex; flex-direction: column; gap: 2px; }
  .detail-item .q  { font-weight: 700; color: #4a5568; }
  .detail-item .ans { display: flex; gap: 6px; align-items: center; }
  .detail-item.correct { background: #f0fff4; border: 1.5px solid #9ae6b4; }
  .detail-item.wrong   { background: #fff5f5; border: 1.5px solid #fed7d7; }
  .detail-item.empty   { background: #f7fafc; border: 1.5px solid #e2e8f0; }
  .s-ans { font-weight: 700; }
  .correct .s-ans { color: #276749; }
  .wrong   .s-ans { color: #c53030; }
  .empty   .s-ans { color: #a0aec0; }
  .c-ans { color: #718096; font-size: 11px; }
  .spinner { display: none; text-align: center; padding: 40px; color: #667eea; font-size: 15px; }
  @media (max-width: 768px) { .container { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="header">
  <h1>📝 Chấm Điểm Trắc Nghiệm</h1>
  <p>Nhập đáp án → Upload ảnh phiếu → Chấm điểm tự động trên thang 10</p>
</div>

<div class="container">
  <!-- CỘT TRÁI -->
  <div>
    <div class="card">
      <h2>⚙️ Thông tin đề thi</h2>
      <div class="row2">
        <div>
          <label>Mã học sinh</label>
          <input id="maHS" placeholder="VD: HS001" />
        </div>
        <div>
          <label>Mã đề</label>
          <input id="maDe" placeholder="VD: 132" />
        </div>
      </div>

      <label>Số câu hỏi</label>
      <select id="totalQ" onchange="buildKeyGrid()">
        <option value="40">40 câu (0.25đ/câu)</option>
        <option value="60">60 câu (~0.167đ/câu)</option>
        <option value="80">80 câu (0.125đ/câu)</option>
        <option value="100">100 câu (0.1đ/câu)</option>
        <option value="120" selected>120 câu (~0.083đ/câu)</option>
      </select>

      <label>Đáp án đúng</label>

      <!-- Nhập nhanh -->
      <div style="background:#f7fafc;border-radius:8px;padding:12px;margin-bottom:10px">
        <div style="font-size:12px;color:#718096;margin-bottom:6px">
          ⚡ Nhập nhanh (VD: <b>ABCDABCD...</b> hoặc <b>A B C D...</b>)
        </div>
        <div style="display:flex;gap:8px">
          <input id="quickInput" placeholder="ABCDABCD... hoặc A B C D..."
            style="flex:1;font-family:monospace"
            oninput="applyQuickInput()" />
          <button onclick="clearAll()"
            style="padding:8px 12px;border:1.5px solid #e2e8f0;border-radius:8px;background:white;cursor:pointer;font-size:12px;color:#718096">
            Xóa
          </button>
        </div>
        <div id="quickStatus" style="font-size:11px;color:#48bb78;margin-top:4px"></div>
      </div>

      <!-- Grid dropdown -->
      <div class="key-grid" id="keyGrid"></div>
    </div>

    <div class="card" style="margin-top:16px">
      <h2>📸 Ảnh phiếu trả lời</h2>
      <div class="upload-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
        <svg fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5"
            d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"/>
        </svg>
        <p>Kéo thả hoặc <strong>click</strong> để chọn ảnh</p>
        <p style="font-size:12px;margin-top:4px;color:#a0aec0">JPG, PNG, BMP</p>
      </div>
      <input type="file" id="fileInput" multiple accept="image/*" style="display:none" onchange="addFiles(this.files)">
      <div id="fileList"></div>
      <button class="btn btn-grade" id="gradeBtn" onclick="submitGrade()" disabled>🎯 Chấm điểm</button>
    </div>
  </div>

  <!-- CỘT PHẢI: KẾT QUẢ -->
  <div>
    <div class="spinner" id="spinner">⏳ Đang xử lý, vui lòng chờ...</div>
    <div class="results-area" id="resultsArea"></div>
    <div id="emptyState" style="text-align:center;padding:60px 20px;color:#a0aec0">
      <div style="font-size:48px;margin-bottom:12px">📋</div>
      <p>Kết quả sẽ hiển thị ở đây</p>
    </div>
  </div>
</div>

<script>
let selectedFiles = [];

function applyQuickInput() {
  const raw = document.getElementById('quickInput').value;
  // Chấp nhận "ABCD..." hoặc "A B C D..." hoặc "A,B,C,D..."
  const cleaned = raw.toUpperCase().replace(/[^ABCD]/g, '');
  const n = parseInt(document.getElementById('totalQ').value);
  let filled = 0;
  for (let i = 0; i < Math.min(cleaned.length, n); i++) {
    const sel = document.getElementById('k' + (i+1));
    if (sel) { sel.value = cleaned[i]; filled++; }
  }
  const status = document.getElementById('quickStatus');
  if (filled > 0) {
    status.textContent = `✅ Đã điền ${filled}/${n} câu`;
    status.style.color = '#48bb78';
  } else {
    status.textContent = '';
  }
}

function clearAll() {
  document.getElementById('quickInput').value = '';
  document.getElementById('quickStatus').textContent = '';
  const n = parseInt(document.getElementById('totalQ').value);
  for (let i = 1; i <= n; i++) {
    const sel = document.getElementById('k'+i);
    if (sel) sel.value = '';
  }
}

function buildKeyGrid() {
  const n = parseInt(document.getElementById('totalQ').value);
  const g = document.getElementById('keyGrid');
  g.innerHTML = '';
  for (let i = 1; i <= n; i++) {
    g.innerHTML += `
      <div class="key-item">
        <span>C${i}</span>
        <select id="k${i}">
          <option value="">-</option>
          <option>A</option><option>B</option><option>C</option><option>D</option>
        </select>
      </div>`;
  }
  // Reapply quick input nếu đã nhập
  const qi = document.getElementById('quickInput');
  if (qi && qi.value) applyQuickInput();
}
buildKeyGrid();

function addFiles(files) {
  for (const f of files) selectedFiles.push(f);
  renderFileList();
}
function renderFileList() {
  document.getElementById('fileList').innerHTML = selectedFiles.map((f,i) => `
    <div class="file-item">
      <span>🖼️</span>
      <span class="name">${f.name}</span>
      <span style="cursor:pointer;color:#fc8181" onclick="removeFile(${i})">✕</span>
    </div>`).join('');
  document.getElementById('gradeBtn').disabled = selectedFiles.length === 0;
}
function removeFile(i) { selectedFiles.splice(i,1); renderFileList(); }

const dz = document.getElementById('dropZone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => { e.preventDefault(); dz.classList.remove('drag'); addFiles(e.dataTransfer.files); });

async function submitGrade() {
  const n = parseInt(document.getElementById('totalQ').value);
  const key = {};
  for (let i = 1; i <= n; i++) {
    const v = document.getElementById('k'+i)?.value;
    if (v) key[i] = v;
  }

  document.getElementById('gradeBtn').disabled = true;
  document.getElementById('spinner').style.display = 'block';
  document.getElementById('resultsArea').style.display = 'none';
  document.getElementById('emptyState').style.display = 'none';

  const fd = new FormData();
  selectedFiles.forEach(f => fd.append('files', f));
  fd.append('answer_key',      JSON.stringify(key));
  fd.append('total_questions', n);
  fd.append('ma_hs',           document.getElementById('maHS').value);
  fd.append('ma_de',           document.getElementById('maDe').value);

  try {
    const res  = await fetch('/grade-exam', { method: 'POST', body: fd });
    const data = await res.json();
    renderResults(data.results || []);
  } catch(e) {
    alert('Lỗi: ' + e.message);
  } finally {
    document.getElementById('gradeBtn').disabled = false;
    document.getElementById('spinner').style.display = 'none';
  }
}

function renderResults(results) {
  const area = document.getElementById('resultsArea');
  area.style.display = 'block';
  area.innerHTML = results.map(r => {
    if (r.error) return `<div class="result-card"><b>${r.filename}</b>: ❌ ${r.error}</div>`;
    const sc  = r.score;
    const cls = sc >= 8 ? 'high' : sc >= 5 ? 'mid' : 'low';
    const details = (r.details || []).map(d => `
      <div class="detail-item ${d.result.toLowerCase()}">
        <span class="q">Câu ${d.question}</span>
        <span class="ans">
          <span class="s-ans">${d.student}</span>
          <span class="c-ans">/ ${d.correct}</span>
        </span>
      </div>`).join('');
    return `
      <div class="result-card">
        <div class="result-header">
          <div>
            <h3>🖼️ ${r.filename}</h3>
            <div class="meta">
              ${r.ma_hs ? `HS: <b>${r.ma_hs}</b>` : ''}
              ${r.ma_de ? ` &nbsp;|&nbsp; Đề: <b>${r.ma_de}</b>` : ''}
              &nbsp;|&nbsp; Đúng: <b>${r.correct}/${r.total}</b>
            </div>
          </div>
          <div class="score-badge ${cls}">${sc.toFixed(2)}</div>
        </div>
        <div class="detail-grid">${details}</div>
      </div>`;
  }).join('');
}
</script>
</body>
</html>"""
