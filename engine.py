import torch
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoImageProcessor, AutoModel

class DetectorEngine:
    def __init__(self, model_name="facebook/dinov2-small"):
        """Initializes DINOv2 on CPU for Intel systems."""
        self.device = "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)

    def get_embedding(self, pil_image):
        """Extracts the CLS token for deep identity matching."""
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # Token 0 (CLS) captures global identity
        return outputs.last_hidden_state[:, 0, :].numpy()

    def scan_image(self, full_img, template_vec, t_w, t_h, threshold):
        """Precision scan optimized for Intel i7 CPU."""
        h_img, w_img, _ = full_img.shape
        
        # 30% stride: Balance between finding all 7 components and speed
        step = max(8, int(t_w * 0.3)) 
        
        patches, coords = [], []
        for y in range(0, h_img - t_h, step):
            for x in range(0, w_img - t_w, step):
                patch = full_img[y:y+t_h, x:x+t_w]
                patches.append(Image.fromarray(patch))
                coords.append((x, y))
        
        results = []
        batch_size = 32 # Optimized for 16GB RAM stability
        for i in range(0, len(patches), batch_size):
            batch = patches[i:i+batch_size]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            batch_vecs = outputs.last_hidden_state[:, 0, :].numpy()
            sims = cosine_similarity(template_vec, batch_vecs)[0]
            
            for idx, score in enumerate(sims):
                if score > threshold:
                    x, y = coords[i + idx]
                    results.append({'box': [x, y, x + t_w, y + t_h], 'score': float(score)})
        return results