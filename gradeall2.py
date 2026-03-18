import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
from collections import defaultdict
import json
import shutil
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components


# ==================== PHẦN 1: DETECT & CROP ====================

def preprocess_robust(img_gray):
    blurred  = cv2.GaussianBlur(img_gray, (5, 5), 0)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    enhanced = clahe.apply(blurred)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary_display = cv2.bitwise_not(binary)   # nền trắng, mực đen
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    return binary, binary_display, enhanced


def detect_and_crop_boxes(img_path, temp_folder):
    """
    Detect và crop đúng 600 ô từ 1 ảnh phiếu (30 hàng × 20 cột).
    Crop từ ảnh grayscale để khớp với định dạng mô hình đã train.
    Returns: số lượng ô đã crop.
    """
    print(f"\n📸 Đang xử lý: {Path(img_path).name}")
    img = cv2.imread(img_path)
    if img is None:
        print("❌ Không đọc được ảnh!")
        return 0

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_h, img_w = img_gray.shape

    print("   ⏳ Tiền xử lý ảnh...")
    img_bin, img_bin_display, img_enhanced = preprocess_robust(img_gray)

    print("   🔍 Detect các thành phần...")
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(img_bin, 8, cv2.CV_32S)

    # --- Median từ components sơ bộ ---
    all_areas, all_widths, all_heights = [], [], []
    for lb in range(1, num_labels):
        a = stats[lb, cv2.CC_STAT_AREA]
        w = stats[lb, cv2.CC_STAT_WIDTH]
        h = stats[lb, cv2.CC_STAT_HEIGHT]
        if 50 < a < 5000:
            all_areas.append(a); all_widths.append(w); all_heights.append(h)

    if not all_areas:
        print("   ❌ Không tìm thấy components hợp lệ.")
        return 0

    median_area = np.median(all_areas)
    median_w    = np.median(all_widths)
    median_h    = np.median(all_heights)

    min_area = max(50,  median_area * 0.15)
    min_w    = max(8,   median_w    * 0.30)
    min_h    = max(8,   median_h    * 0.30)
    margin   = 10

    # --- Lọc component ---
    char_boxes = []
    for lb in range(1, num_labels):
        lx   = stats[lb, cv2.CC_STAT_LEFT]
        ty   = stats[lb, cv2.CC_STAT_TOP]
        w    = stats[lb, cv2.CC_STAT_WIDTH]
        h    = stats[lb, cv2.CC_STAT_HEIGHT]
        area = stats[lb, cv2.CC_STAT_AREA]
        if area < min_area or w < min_w or h < min_h:          continue
        if area > median_area * 8:                              continue
        if w > median_w * 4 or h > median_h * 4:               continue
        ar = w / h if h > 0 else 0
        if ar < 0.2 or ar > 4.0:                               continue
        if area / (w * h) < 0.2:                               continue
        if lx < margin or ty < margin:                         continue
        if lx+w > img_w-margin or ty+h > img_h-margin:        continue
        char_boxes.append([lx, ty, w, h])

    if not char_boxes:
        print("   ❌ Không tìm thấy box nào sau khi lọc.")
        return 0

    boxes = np.array(char_boxes)

    # --- NMS ---
    bl  = boxes.copy(); bl[:,2]+=bl[:,0]; bl[:,3]+=bl[:,1]
    ar2 = (bl[:,2]-bl[:,0]) * (bl[:,3]-bl[:,1])
    keep = []
    for i in range(len(boxes)):
        l1,t1,r1,b1=bl[i]; ok=True
        for j in range(len(boxes)):
            if i==j: continue
            l2,t2,r2,b2=bl[j]
            xi,yi=max(l1,l2),max(t1,t2); xa,ya=min(r1,r2),min(b1,b2)
            if xa>xi and ya>yi:
                inter=(xa-xi)*(ya-yi); union=ar2[i]+ar2[j]-inter
                iou=inter/union if union>0 else 0
                if (iou>0.7 and ar2[i]<ar2[j]) or (l1>=l2 and t1>=t2 and r1<=r2 and b1<=b2):
                    ok=False; break
        if ok: keep.append(i)
    boxes = boxes[keep]

    # --- Lọc X (bỏ Y filter tránh mất hàng đầu/cuối) ---
    cx = boxes[:,0] + boxes[:,2]/2
    cy = boxes[:,1] + boxes[:,3]/2

    hist_x, edges_x = np.histogram(cx, bins=max(20, img_w//30))
    hd_x = np.where(hist_x >= np.percentile(hist_x, 30))[0]
    if len(hd_x):
        x_min = edges_x[max(0, hd_x[0]-1)]
        x_max = edges_x[min(len(edges_x)-1, hd_x[-1]+2)]
        mask  = (cx >= x_min) & (cx <= x_max)
        boxes = boxes[mask]; cx = cx[mask]; cy = cy[mask]

    # ================================================================
    # NHÓM HÀNG bằng CC:
    #   y_tol = 0.5 × median_h  → không gộp 2 hàng liền kề
    #   x_tol = 4.0 × median_w  → bridge gap giữa 4 nhóm câu
    # ================================================================
    _y_tol = max(15, int(median_h * 0.5))
    _x_tol = max(50, int(median_w * 4.0))

    cy_arr = boxes[:,[1]] + boxes[:,[3]]/2
    l_arr  = boxes[:,[0]]
    r_arr  = boxes[:,[0]] + boxes[:,[2]]
    ygraph = np.abs(cy_arr - cy_arr.T)
    xgraph = np.minimum(np.abs(l_arr - r_arr.T), np.abs(r_arr - l_arr.T))
    graph  = csr_array((ygraph < _y_tol) & (xgraph < _x_tol))
    n_rows, row_labels = connected_components(graph, directed=False)

    # --- Đếm groups mỗi hàng ---
    gap_thr = max(10, int(median_w * 0.5))

    row_info = []
    for row_idx in range(n_rows):
        idx = np.where(row_labels == row_idx)[0]
        if len(idx) < 5: continue
        rc = boxes[idx].copy(); rc[:,2]+=rc[:,0]; rc[:,3]+=rc[:,1]
        si = np.argsort(rc[:,0]); sc = rc[si]
        grps=[]; cg=[0]
        for i in range(1, len(sc)):
            if sc[i,0]-sc[i-1,2] < gap_thr: cg.append(i)
            else: grps.append(cg); cg=[i]
        grps.append(cg)
        row_info.append({
            'cy': float(np.mean(cy[idx])),
            'n_grps': len(grps),
            'grps': grps,
            'sc': sc,
            'box_idx': idx,
        })

    # --- Merge rows bị split (khoảng cách < 0.6 × row_spacing) ---
    row_info.sort(key=lambda x: x['cy'])
    if len(row_info) >= 10:
        spacings    = np.diff([r['cy'] for r in row_info])
        row_spacing = float(np.median(spacings))
        merge_thr   = row_spacing * 0.6

        merged = []; i = 0
        while i < len(row_info):
            r = row_info[i]
            if i+1 < len(row_info):
                r2 = row_info[i+1]
                if r2['cy'] - r['cy'] < merge_thr:
                    all_idx = np.concatenate([r['box_idx'], r2['box_idx']])
                    rc = boxes[all_idx].copy(); rc[:,2]+=rc[:,0]; rc[:,3]+=rc[:,1]
                    si = np.argsort(rc[:,0]); sc = rc[si]
                    grps=[]; cg=[0]
                    for j in range(1, len(sc)):
                        if sc[j,0]-sc[j-1,2]<gap_thr: cg.append(j)
                        else: grps.append(cg); cg=[j]
                    grps.append(cg)
                    merged.append({
                        'cy': (r['cy']+r2['cy'])/2,
                        'n_grps': len(grps),
                        'grps': grps, 'sc': sc,
                        'box_idx': all_idx,
                    })
                    i += 2; continue
            merged.append(r); i += 1
        row_info = merged

    # --- Lấy 30 hàng tốt nhất, sort by Y ---
    TARGET_ROWS = 30
    row_info = sorted(row_info, key=lambda x: -x['n_grps'])[:TARGET_ROWS]
    row_info = sorted(row_info, key=lambda x: x['cy'])

    # ================================================================
    # CROP – từng group, nguồn là img_gray (grayscale)
    # để khớp với định dạng mô hình đã train
    # ================================================================
    print("   ✂️  Đang crop các ô...")
    all_boxes_with_coords = []

    for r in row_info:
        row_y_avg = r['cy']
        sc = r['sc']
        for grp in r['grps']:
            gc    = sc[grp]
            l     = max(0, gc[:,0].min() - 3)
            t     = max(0, gc[:,1].min() - 3)
            rr    = min(img_w, gc[:,2].max() + 3)
            b     = min(img_h, gc[:,3].max() + 3)
            col_x = (gc[:,0].min() + gc[:,2].max()) / 2

            crop = img_bin_display[t:b, l:rr]   # binary – ô tô đen xì, khớp model mới
            if crop.size == 0: continue
            crop = cv2.resize(crop, (50, 50), interpolation=cv2.INTER_NEAREST)
            all_boxes_with_coords.append((row_y_avg, col_x, crop))

    # --- Sắp xếp theo hàng → cột ---
    sorted_boxes = sorted(all_boxes_with_coords, key=lambda x: x[0])
    row_merge_tol = max(20, int(median_h * 0.6))
    rows = []; cur = [sorted_boxes[0]]
    for i in range(1, len(sorted_boxes)):
        if abs(sorted_boxes[i][0] - cur[-1][0]) < row_merge_tol: cur.append(sorted_boxes[i])
        else: rows.append(cur); cur=[sorted_boxes[i]]
    rows.append(cur)

    final_sorted = []
    for row in rows:
        final_sorted.extend(sorted(row, key=lambda x: x[1]))

    # --- Giới hạn 600 ô ---
    MAX_BOXES = 600
    if len(final_sorted) > MAX_BOXES:
        final_sorted = final_sorted[:MAX_BOXES]

    # --- Ghi file ---
    total_cropped = 0
    for i, (_, _, crop) in enumerate(final_sorted):
        filepath = os.path.join(temp_folder, f"o{i+1}.png")
        cv2.imwrite(filepath, crop)
        total_cropped += 1

    diff = total_cropped - 600
    if diff == 0:
        print(f"   ✅ Đã crop đúng {total_cropped} ô ✓")
    elif diff < 0:
        print(f"   ✅ Đã crop {total_cropped} ô (thiếu {-diff} do ảnh mờ)")
    else:
        print(f"   ⚠️  Đã crop {total_cropped} ô (đã giới hạn còn 600)")
    return total_cropped


# ==================== PHẦN 2: LOAD MODEL & CLASSIFY ====================

def load_pytorch_model(model_path='best_model.pth'):
    """Load PyTorch MobileNetV2 model đã train"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint['classes']

    model = models.mobilenet_v2(weights=None)
    model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, classes, device


def get_transform():
    """Transform giống hệt lúc train"""
    return transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])


def classify_box_pytorch(model, img, classes, device, transform):
    """Phân loại 1 ô bằng PyTorch model"""
    pil_img = Image.fromarray(img)
    img_tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    pred_class = classes[predicted.item()]
    conf = confidence.item()
    return pred_class, conf


def box_index_to_question_info(box_idx):
    """Chuyển đổi từ số thứ tự ô (0-599) sang thông tin câu hỏi"""
    row              = box_idx // 20
    col_in_row       = box_idx % 20
    question_group   = col_in_row // 5
    position_in_group= col_in_row % 5
    question_number  = question_group * 30 + row + 1
    position_map     = {0: 'number', 1: 'A', 2: 'B', 3: 'C', 4: 'D'}
    position_type    = position_map[position_in_group]
    return row, col_in_row, question_number, position_type


def parse_and_classify_boxes(temp_folder, model, classes, device, transform):
    """Đọc các ô đã crop và phân loại"""
    folder = Path(temp_folder)
    image_files = []
    for ext in ['png', 'jpg', 'jpeg']:
        image_files.extend(folder.glob(f"o*.{ext}"))

    if not image_files:
        return {}

    boxes_data = {}
    for img_path in sorted(image_files, key=lambda x: int(x.stem[1:]) if x.stem[1:].isdigit() else 0):
        filename = img_path.stem
        try:
            box_number = int(filename[1:])
            box_idx    = box_number - 1
        except:
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        box_type, confidence = classify_box_pytorch(model, img, classes, device, transform)
        row, col_in_row, question_num, position_type = box_index_to_question_info(box_idx)

        boxes_data[box_idx] = {
            'type': box_type,
            'confidence': confidence,
            'question': question_num,
            'position': position_type,
            'row': row,
            'col_in_row': col_in_row,
            'filename': img_path.name
        }

    return boxes_data


# ==================== PHẦN 3: EXTRACT ANSWERS ====================

def extract_student_answers_120(boxes_data, confidence_threshold=0.5):
    """Trích xuất câu trả lời theo cấu trúc 120 câu"""
    questions = defaultdict(list)
    for box_idx, data in boxes_data.items():
        q_num = data['question']
        questions[q_num].append(data)

    results = []
    skipped_questions = []

    for q_num in range(1, 121):
        if q_num not in questions:
            skipped_questions.append({'question': q_num, 'reason': 'Không tìm thấy ô nào'})
            continue

        boxes = questions[q_num]
        position_order = {'number': 0, 'A': 1, 'B': 2, 'C': 3, 'D': 4}
        boxes.sort(key=lambda x: position_order.get(x['position'], 99))

        if len(boxes) < 5:
            skipped_questions.append({'question': q_num, 'reason': f'Chỉ có {len(boxes)}/5 ô'})
            continue

        has_number = any(b['position'] == 'number' for b in boxes)
        if not has_number:
            skipped_questions.append({'question': q_num, 'reason': 'Không có ô number'})
            continue

        answer_boxes = [b for b in boxes if b['position'] in ['A', 'B', 'C', 'D']]
        if len(answer_boxes) < 4:
            skipped_questions.append({'question': q_num, 'reason': f'Chỉ có {len(answer_boxes)}/4 đáp án'})
            continue

        checked_answers = []
        confidences = []

        for box in answer_boxes:
            if box['type'] == 'checked':
                checked_answers.append(box['position'])
                confidences.append(box['confidence'])

        if len(checked_answers) == 0:
            results.append((q_num, None, 'EMPTY', 1.0))
        elif len(checked_answers) == 1:
            conf   = confidences[0]
            status = 'LOW_CONFIDENCE' if conf < confidence_threshold else 'OK'
            results.append((q_num, checked_answers[0], status, conf))
        else:
            # Tô nhiều ô: kiểm tra xem có phải 1 ô tô thật + 1 ô nhiễu không
            max_conf  = max(confidences)
            min_conf  = min(confidences)
            gap       = max_conf - min_conf

            if gap >= 0.15:
                # Ô confidence cao rõ ràng hơn → chỉ lấy ô đó
                best_idx    = confidences.index(max_conf)
                best_answer = checked_answers[best_idx]
                status      = 'LOW_CONFIDENCE' if max_conf < confidence_threshold else 'OK'
                results.append((q_num, best_answer, status, max_conf))
            else:
                # Cả 2 ô đều tô đậm tương đương → báo MULTIPLE
                multi_answer = '+'.join(checked_answers)
                avg_conf     = float(np.mean(confidences))
                results.append((q_num, multi_answer, 'MULTIPLE', avg_conf))

    return results, skipped_questions


def format_output_simple(results):
    """Format: 1A 2B 3C"""
    output = []
    for q_num, answer, status, conf in results:
        if status in ['OK', 'LOW_CONFIDENCE']:
            output.append(f"{q_num}{answer}")
        elif status == 'EMPTY':
            output.append(f"{q_num}_")
        elif status == 'MULTIPLE':
            output.append(f"{q_num}{answer}")
    return " ".join(output)


def export_single_result(results, skipped_questions, output_file):
    """Xuất kết quả 1 phiếu ra file"""
    stats = {'OK': 0, 'LOW_CONFIDENCE': 0, 'EMPTY': 0, 'MULTIPLE': 0}

    lines = []
    lines.append("="*80)
    lines.append("📋 KẾT QUẢ CHẤM ĐIỂM")
    lines.append("="*80)
    lines.append("\nCÂU | ĐÁP ÁN | CONFIDENCE | TRẠNG THÁI")
    lines.append("-"*50)

    for q_num, answer, status, conf in results:
        stats[status] += 1
        if status == 'OK':
            lines.append(f"{q_num:3d} |   {answer}    |   {conf:.2%}    | ✅ OK")
        elif status == 'LOW_CONFIDENCE':
            lines.append(f"{q_num:3d} |   {answer}    |   {conf:.2%}    | ⚠️  Không chắc")
        elif status == 'EMPTY':
            lines.append(f"{q_num:3d} |   -    |    -       | ⚪ Không làm")
        elif status == 'MULTIPLE':
            lines.append(f"{q_num:3d} |  {answer:4s}  |   {conf:.2%}    | 🔴 Tô nhiều")

    lines.append("\n" + "="*80)
    lines.append("📊 THỐNG KÊ:")
    lines.append(f"   • Trả lời OK:       {stats['OK']:3d} câu")
    lines.append(f"   • Confidence thấp:  {stats['LOW_CONFIDENCE']:3d} câu")
    lines.append(f"   • Không làm:        {stats['EMPTY']:3d} câu")
    lines.append(f"   • Tô nhiều đáp án:  {stats['MULTIPLE']:3d} câu")
    lines.append(f"   • Bỏ qua (lỗi):     {len(skipped_questions):3d} câu")

    simple = format_output_simple(results)
    lines.append(f"\n📄 KẾT QUẢ DẠNG TEXT:\n{simple}")
    lines.append("="*80 + "\n")

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


# ==================== PHẦN 4: MAIN PIPELINE ====================

def process_single_sheet(img_path, temp_folder, model, classes, device, transform, output_folder, confidence_threshold=0.5):
    """Xử lý 1 phiếu: detect → classify → export"""

    num_boxes = detect_and_crop_boxes(img_path, temp_folder)
    if num_boxes == 0:
        print("   ❌ Không crop được ô nào!")
        return False

    print("   🤖 Đang phân loại các ô...")
    boxes_data = parse_and_classify_boxes(temp_folder, model, classes, device, transform)

    print("   📊 Đang trích xuất câu trả lời...")
    results, skipped = extract_student_answers_120(boxes_data, confidence_threshold)

    sheet_name  = Path(img_path).stem
    output_file = os.path.join(output_folder, f"{sheet_name}_result.txt")
    export_single_result(results, skipped, output_file)
    print(f"   ✅ Đã lưu kết quả: {output_file}")

    for file in Path(temp_folder).glob("o*.png"):
        file.unlink()

    return True


def main():
    print("\n" + "="*80)
    print("🚀 PIPELINE CHẤM HÀNG LOẠT TRẮC NGHIỆM")
    print("="*80 + "\n")

    print("📦 BƯỚC 1: Load PyTorch model")
    print("-"*80)
    Tk().withdraw()
    model_path = askopenfilename(
        title="Chọn file model (.pth)",
        filetypes=[("Model files", "*.pth"), ("All files", "*.*")]
    )
    if not model_path:
        print("❌ Chưa chọn model!")
        return

    try:
        model, classes, device = load_pytorch_model(model_path)
        transform = get_transform()
        print(f"✅ Đã load model: {Path(model_path).name}\n")
    except Exception as e:
        print(f"❌ Lỗi load model: {e}")
        return

    print("📂 BƯỚC 2: Chọn folder chứa các ảnh phiếu cần chấm")
    print("-"*80)
    input_folder = askdirectory(title="Chọn folder chứa ảnh phiếu")
    if not input_folder:
        print("❌ Chưa chọn folder input!")
        return

    print("\n💾 BƯỚC 3: Chọn folder lưu kết quả")
    print("-"*80)
    output_folder = askdirectory(title="Chọn folder lưu kết quả")
    if not output_folder:
        print("❌ Chưa chọn folder output!")
        return

    os.makedirs(output_folder, exist_ok=True)
    temp_folder = os.path.join(output_folder, "_temp_boxes")
    os.makedirs(temp_folder, exist_ok=True)

    all_files         = list(Path(input_folder).glob('*'))
    image_extensions  = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
    image_files = []
    seen = set()
    for file_path in all_files:
        if file_path.is_file() and file_path.suffix.lower() in image_extensions:
            abs_path = str(file_path.resolve())
            if abs_path not in seen:
                seen.add(abs_path)
                image_files.append(file_path)
    image_files = sorted(image_files)

    if not image_files:
        print("❌ Không tìm thấy ảnh nào trong folder!")
        shutil.rmtree(temp_folder)
        return

    print(f"\n📊 Tìm thấy {len(image_files)} phiếu cần chấm")
    print("="*80 + "\n")

    success_count = 0
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] " + "="*60)
        try:
            if process_single_sheet(str(img_path), temp_folder, model, classes, device, transform, output_folder):
                success_count += 1
        except Exception as e:
            print(f"   ❌ Lỗi: {e}")

    shutil.rmtree(temp_folder)

    print("\n" + "="*80)
    print("🎉 HOÀN TẤT!")
    print("="*80)
    print(f"✅ Đã chấm thành công: {success_count}/{len(image_files)} phiếu")
    print(f"📁 Kết quả lưu tại: {output_folder}")
    print("="*80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Đã dừng bởi người dùng!\n")
    except Exception as e:
        print(f"\n❌ Lỗi: {e}\n")
        import traceback
        traceback.print_exc()