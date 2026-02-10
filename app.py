import torch
import numpy as np
import pandas as pd
import cv2
import gradio as gr
from PIL import Image
from engine import DetectorEngine

# System optimized for industrial-grade CPU scanning
engine = DetectorEngine()

def calculate_iou(boxA, boxB):
    """Calculates overlap to merge redundant detections."""
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)

def apply_nms(detections, iou_threshold=0.15):
    """Strict filtering for unique component isolation."""
    if not detections: return []
    detections = sorted(detections, key=lambda x: x["score"], reverse=True)
    final = []
    while detections:
        best = detections.pop(0)
        final.append(best)
        detections = [d for d in detections if calculate_iou(best["box"], d["box"]) < iou_threshold]
    return final

def process(input_data, threshold, color_choice):
    # Enterprise stability check
    img = input_data["background"]
    mask = input_data["layers"][0]

    if np.all(mask[:, :, 3] == 0):
        return img, None, "⚠️ UI ALERT: Please define target area on Layer 1."

    try:
        # -------- TEMPLATE EXTRACTION --------
        ys, xs = np.where(mask[:, :, 3] > 0)
        y1, y2, x1, x2 = ys.min(), ys.max(), xs.min(), xs.max()
        template = Image.fromarray(img[y1:y2, x1:x2])
        template_vec = engine.get_embedding(template)

        # -------- AI SCANNING --------
        raw = engine.scan_image(img, template_vec, x2 - x1, y2 - y1, threshold)
        detections = apply_nms(raw)

        # -------- VISUALIZATION PREP --------
        output_img = img.copy()
        if output_img.shape[2] == 4:
            output_img = cv2.cvtColor(output_img, cv2.COLOR_RGBA2RGB)
        
        output_img = output_img.astype(np.uint8)
        output_img = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)

        # Force professional BGR values
        main_color = (0, 255, 0) if color_choice == "Green" else (0, 0, 255)
        report = []

        # -------- DRAW NEAT DETECTIONS --------
        for i, det in enumerate(detections):
            x1_b, y1_b, x2_b, y2_b = det["box"]

            # Dual-Stroke Visibility: Black shadow + Colored core
            cv2.rectangle(output_img, (x1_b, y1_b), (x2_b, y2_b), (0, 0, 0), 3) # Ghosting
            cv2.rectangle(output_img, (x1_b, y1_b), (x2_b, y2_b), main_color, 1) # Thin Core

            # Professional labels
            label = f"ID:{i + 1}"
            cv2.putText(output_img, label, (x1_b, y1_b - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(output_img, label, (x1_b, y1_b - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, main_color, 1)

            report.append({"Component ID": i + 1, "Confidence": f"{int(det['score'] * 100)}%"})

        output_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)
        status = f"✅ Inspection Complete | {len(detections)} Targets Verified"
        return output_img, pd.DataFrame(report), status

    except Exception as e:
        return img, None, f"❌ System Error: {str(e)}"

# ---------------- ENTERPRISE UI LAYOUT ----------------
with gr.Blocks(theme=gr.themes.Soft(), title="VisionPro PCB Inspector") as demo:
    gr.Markdown("# 🔍 **VisionPro** | Enterprise PCB Inspector")
    gr.Markdown("---")

    with gr.Row():
        # Left Sidebar: Configuration & Control
        with gr.Column(scale=2, variant="panel"):
            gr.Markdown("### ⚙️ Control Panel")
            img_input = gr.ImageEditor(label="Define Master Template", type="numpy")
            threshold = gr.Slider(0.7, 0.99, 0.82, label="Strictness (Threshold)")
            color = gr.Radio(["Green", "Red"], value="Green", label="Inspector Mark Color")
            gr.Markdown("---")
            btn = gr.Button("🚀 EXECUTE SYSTEM SCAN", variant="primary", size="lg")

        # Right Section: Results & Analytics Dashboard
        with gr.Column(scale=3):
            gr.Markdown("### 📊 Inspection Dashboard")
            with gr.Tabs():
                with gr.TabItem("Visual Map"):
                    img_out = gr.Image(label="Live Inspection Results", interactive=False)
                with gr.TabItem("Data Analytics"):
                    table = gr.Dataframe(label="Match Quality Report", interactive=False)
            
            status = gr.Textbox(label="System Status Report", placeholder="Ready for scan...")

    btn.click(process, [img_input, threshold, color], [img_out, table, status])

if __name__ == "__main__":
    demo.launch(inbrowser=True)