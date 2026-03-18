# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from tkinter import Tk
from tkinter.filedialog import askopenfilename, askdirectory
from pathlib import Path


def preprocess_robust(img_gray):
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    enhanced = clahe.apply(blurred)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary_display = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    return binary, binary_display, enhanced


def resize_to_screen(img, max_height=800):
    h, w = img.shape[:2]
    if h > max_height:
        scale = max_height / h
        return cv2.resize(img, (int(w * scale), max_height)), scale
    return img, 1.0


if __name__ == "__main__":
    print("\n" + "="*70)
    print("DETECT & CROP - DUNG 600 O (120 CAU)")
    print("="*70 + "\n")

    Tk().withdraw()
    img_path = askopenfilename(
        title="Chon anh phieu trac nghiem",
        filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.tif"), ("All files", "*.*")]
    )
    if not img_path:
        print("Chua chon anh. Thoat.")
        exit(0)

    print(f"Dang xu ly: {Path(img_path).name}")
    img = cv2.imread(img_path)
    if img is None:
        print("Khong doc duoc anh!")
        exit(0)

    output_folder = askdirectory(title="Chon folder luu cac o da crop")
    if not output_folder:
        print("Chua chon folder. Thoat.")
        exit(0)

    os.makedirs(output_folder, exist_ok=True)
    print(f"Luu tai: {output_folder}\n")

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_h, img_w = img_gray.shape

    print("Tien xu ly...")
    img_bin, img_bin_display, img_enhanced = preprocess_robust(img_gray)

    print("Detect components...")
    cc = cv2.connectedComponentsWithStats(img_bin, 8, cv2.CV_32S)
    num_labels, labels, stats, _ = cc
    print(f"   Tim thay {num_labels-1} components")

    # --- Median từ components sơ bộ ---
    all_areas, all_widths, all_heights = [], [], []
    for lb in range(1, num_labels):
        a = stats[lb, cv2.CC_STAT_AREA]
        w = stats[lb, cv2.CC_STAT_WIDTH]
        h = stats[lb, cv2.CC_STAT_HEIGHT]
        if 50 < a < 5000:
            all_areas.append(a); all_widths.append(w); all_heights.append(h)

    if not all_areas:
        print("Khong tim thay components hop le.")
        exit(0)

    median_area = np.median(all_areas)
    median_w    = np.median(all_widths)
    median_h    = np.median(all_heights)
    print(f"   Median: area={median_area:.0f}, w={median_w:.0f}, h={median_h:.0f}")

    min_area = max(50,  median_area * 0.15)
    min_w    = max(8,   median_w    * 0.30)
    min_h    = max(8,   median_h    * 0.30)

    # --- Lọc component ---
    char_boxes = []
    margin = 10
    for lb in range(1, num_labels):
        lx   = stats[lb, cv2.CC_STAT_LEFT]
        ty   = stats[lb, cv2.CC_STAT_TOP]
        w    = stats[lb, cv2.CC_STAT_WIDTH]
        h    = stats[lb, cv2.CC_STAT_HEIGHT]
        area = stats[lb, cv2.CC_STAT_AREA]
        if area < min_area or w < min_w or h < min_h: continue
        if area > median_area * 8:                    continue
        if w > median_w * 4 or h > median_h * 4:     continue
        ar = w / h if h > 0 else 0
        if ar < 0.2 or ar > 4.0:                     continue
        if area / (w * h) < 0.2:                     continue
        if lx < margin or ty < margin:               continue
        if lx+w > img_w-margin or ty+h > img_h-margin: continue
        char_boxes.append([lx, ty, w, h])

    boxes = np.array(char_boxes)
    print(f"   Sau loc: {len(boxes)} components")
    if len(boxes) == 0:
        print("Khong con box nao sau khi loc.")
        exit(0)

    # --- NMS ---
    bl = boxes.copy(); bl[:,2]+=bl[:,0]; bl[:,3]+=bl[:,1]
    ar2 = (bl[:,2]-bl[:,0])*(bl[:,3]-bl[:,1])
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
    print(f"   Sau NMS: {len(boxes)} components")

    # ================================================================
    # LỌC X – loại nhiễu lề (bỏ Y filter tránh mất hàng đầu/cuối)
    # ================================================================
    cx = boxes[:,0] + boxes[:,2]/2
    cy = boxes[:,1] + boxes[:,3]/2

    hist_x, edges_x = np.histogram(cx, bins=max(20, img_w//30))
    thr_x = np.percentile(hist_x, 30)
    hd_x  = np.where(hist_x >= thr_x)[0]
    if len(hd_x):
        x_min = edges_x[max(0, hd_x[0]-1)]
        x_max = edges_x[min(len(edges_x)-1, hd_x[-1]+2)]
        mask  = (cx >= x_min) & (cx <= x_max)
        boxes = boxes[mask]; cx = cx[mask]; cy = cy[mask]
        print(f"   Sau loc X: {len(boxes)} (x=[{int(x_min)},{int(x_max)}])")

    # ================================================================
    # NHÓM HÀNG bằng CC:
    #   y_tol = 0.5 × median_h  → không gộp 2 hàng liền kề
    #   x_tol = 4.0 × median_w  → bridge gap giữa 4 nhóm câu
    # ================================================================
    y_tol = max(15, int(median_h * 0.5))
    x_tol = max(50, int(median_w * 4.0))
    print(f"   Nhom hang: y_tol={y_tol}, x_tol={x_tol}")

    cy_arr = boxes[:,[1]] + boxes[:,[3]]/2
    l_arr  = boxes[:,[0]]
    r_arr  = boxes[:,[0]] + boxes[:,[2]]
    ygraph = np.abs(cy_arr - cy_arr.T)
    xgraph = np.minimum(np.abs(l_arr - r_arr.T), np.abs(r_arr - l_arr.T))
    graph  = csr_array((ygraph < y_tol) & (xgraph < x_tol))
    n_rows, row_labels = connected_components(graph, directed=False)
    print(f"   Nhan duoc {n_rows} hang")

    # ================================================================
    # ĐẾM GROUPS MỖI HÀNG
    # ================================================================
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

    # ================================================================
    # MERGE ROWS BỊ SPLIT (khoảng cách < 0.6 × row_spacing bình thường)
    # ================================================================
    row_info.sort(key=lambda x: x['cy'])

    if len(row_info) >= 10:
        spacings = np.diff([r['cy'] for r in row_info])
        row_spacing = float(np.median(spacings))
        merge_thr   = row_spacing * 0.6
        print(f"   Row spacing={row_spacing:.1f}px, merge_thr={merge_thr:.1f}px")

        merged = []
        i = 0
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
            merged.append(r)
            i += 1
        row_info = merged
        print(f"   Sau merge: {len(row_info)} hang")

    # ================================================================
    # LẤY 30 HÀNG TỐT NHẤT (nhiều groups nhất), sắp xếp theo Y
    # ================================================================
    TARGET_ROWS = 30
    row_info = sorted(row_info, key=lambda x: -x['n_grps'])[:TARGET_ROWS]
    row_info = sorted(row_info, key=lambda x: x['cy'])

    total_grps = sum(r['n_grps'] for r in row_info)
    print(f"   Chon {len(row_info)} hang, tong groups={total_grps}")

    # ================================================================
    # CROP – mỗi group trong mỗi hàng đã chọn
    # ================================================================
    res_img = img.copy()
    all_boxes_with_coords = []

    for r in row_info:
        row_y_avg = r['cy']
        sc = r['sc']
        for grp in r['grps']:
            gc = sc[grp]
            l  = max(0, gc[:,0].min() - 3)
            t  = max(0, gc[:,1].min() - 3)
            rr = min(img_w, gc[:,2].max() + 3)
            b  = min(img_h, gc[:,3].max() + 3)
            col_x_avg = (gc[:,0].min() + gc[:,2].max()) / 2

            crop = img_bin_display[t:b, l:rr]
            if crop.size == 0: continue

            cv2.rectangle(res_img, (l, t), (rr, b), (0, 255, 0), 2)
            crop = cv2.resize(crop, (50, 50), interpolation=cv2.INTER_NEAREST)
            all_boxes_with_coords.append((row_y_avg, col_x_avg, crop))

    print(f"\nTong o: {len(all_boxes_with_coords)}")

    # ================================================================
    # SẮP XẾP THEO HÀNG → CỘT
    # ================================================================
    sorted_boxes = sorted(all_boxes_with_coords, key=lambda x: x[0])
    row_merge_tol = max(20, int(median_h * 0.6))

    rows = []
    current_row = [sorted_boxes[0]]
    for i in range(1, len(sorted_boxes)):
        if abs(sorted_boxes[i][0] - current_row[-1][0]) < row_merge_tol:
            current_row.append(sorted_boxes[i])
        else:
            rows.append(current_row); current_row = [sorted_boxes[i]]
    rows.append(current_row)

    final_sorted = []
    for row in rows:
        final_sorted.extend(sorted(row, key=lambda x: x[1]))

    print(f"So hang: {len(rows)}")

    # ================================================================
    # GIỚI HẠN 600 Ô
    # ================================================================
    MAX_BOXES = 600
    if len(final_sorted) > MAX_BOXES:
        print(f"CHU Y: Co {len(final_sorted)} o → chi lay {MAX_BOXES} o!")
        final_sorted = final_sorted[:MAX_BOXES]
    elif len(final_sorted) < MAX_BOXES:
        print(f"CHU Y: Thieu {MAX_BOXES - len(final_sorted)} o!")
    else:
        print(f"PERFECT: Dung {MAX_BOXES} o!")

    for i, (_, _, crop) in enumerate(final_sorted):
        cv2.imwrite(os.path.join(output_folder, f"o{i+1}.png"), crop)

    print("\n" + "="*70)
    print(f"HOAN TAT! Crop duoc {len(final_sorted)} o")
    print(f"Luu tai: {output_folder}")
    print("="*70)

    d1, _ = resize_to_screen(res_img, 800)
    d2, _ = resize_to_screen(img_bin_display, 800)
    cv2.imshow("Ket qua detect", d1)
    cv2.imshow("Binary debug", d2)
    print("\nNhan phim bat ky de dong...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()