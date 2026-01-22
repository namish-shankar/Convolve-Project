import os
import cv2
import json
import time
import re
import torch
import gc
import sys
from PIL import Image
from rapidfuzz import process, fuzz
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))
try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    # error if running directly where utils is not a package
    from utils.qwen_vl_utils import process_vision_info

# These are the master records we check against for fuzzy matching
MASTER_DEALERS = ["NATIONAL TRACTOR SALES", "DURGA AUTO AGENCIES", "SHREEJI TRACTORS", "MAHINDRA AGRO"]
# Loading the model
model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_name, torch_dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_name)
# helper functions
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

# Improve contrast(helpful for photos taken in bad lighting or old scans)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
 # To grayscale to simplify the input for the model
    gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
 #resize to a standard widthto ensure bounding box coordinates are consistent across different image sizes
    height, width = gray.shape
    standard_width = 1200
    standard_height = int(height * (standard_width / width))
    resized = cv2.resize(gray, (standard_width, standard_height), interpolation=cv2.INTER_AREA)

    return resized

def extract_fields(image_path):
    try:
          #optimize the image to stay within memory limits
        pil_image = Image.open(image_path).convert("RGB")
        pil_image.thumbnail((1024, 1024))
# prompt to the model
        prompt = """Extract these fields from the tractor quotation:
        - dealer_name, model_name, horse_power (int), asset_cost (int)
        - signature ({"present": bool, "bbox": [y1,x1,y2,x2]})
        - stamp ({"present": bool, "bbox": [y1,x1,y2,x2]})

        Return ONLY valid JSON. No preamble, no explanation.
        Example format: {"dealer_name": "...", "model_name": "...", ...}"""

        messages = [{"role": "user", "content": [{"type": "image", "image": pil_image}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = processor(text=[text], images=[pil_image], padding=True, return_tensors="pt").to("cuda")

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=512, temperature=0.1)

        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]

        # regex usedto find the JSON block in case the model adds extra text in response
        json_pattern = r"(\{.*\})"
        match = re.search(json_pattern, output_text, re.DOTALL)

        if match:
            clean_json = match.group(1)
            return json.loads(clean_json)

        return {"error": "No JSON block found", "raw": output_text[:100]}

    except Exception as e:
        return {"error": str(e)}
    finally:
        if 'inputs' in locals(): del inputs
           # memory cleanup to avoid GPU craches
        torch.cuda.empty_cache()
        gc.collect()

def run_pipeline(image_path):
    start_time = time.time()
  # data from model
    raw_data = extract_fields(image_path)

    extracted_dealer = raw_data.get("dealer_name", "Unknown")
 # name logic using fuzzy matching + openvocab
    match = process.extractOne(extracted_dealer, MASTER_DEALERS, scorer=fuzz.WRatio)

    if match and match[1] >= 90:
        final_dealer = match[0]
        match_score = match[1] / 100.0
    else:
        final_dealer = extracted_dealer
        match_score = 0.7

    required_fields = ['model_name', 'horse_power', 'asset_cost']
    fields_found = sum(1 for f in required_fields if raw_data.get(f) not in [None, 0, "Unknown"])

    #calculate confidence score
    dynamic_confidence = round(((fields_found / len(required_fields)) * 0.6) + (match_score * 0.4), 2)
  #calculate performance params and cost
    end_time = time.time()
    processing_time = round(end_time - start_time, 2)

    dynamic_cost = round((0.40 / 3600) * processing_time, 5)
#for final O/P
    submission_entry = {
        "doc_id": os.path.splitext(os.path.basename(image_path))[0],
        "fields": {
            "dealer_name": final_dealer,
            "model_name": raw_data.get("model_name", "Unknown"),
            "horse_power": raw_data.get("horse_power", 0),
            "asset_cost": raw_data.get("asset_cost", 0),
            "signature": raw_data.get("signature", {"present": False, "bbox": []}),
            "stamp": raw_data.get("stamp", {"present": False, "bbox": []})
        },
        "confidence": dynamic_confidence,
        "processing_time_sec": processing_time,
        "cost_estimate_usd": dynamic_cost
    }

    return submission_entry

if __name__ == "__main__":
    # Update this path to the folder containing the images you want to process
    INPUT_DIR = 'preprocessed_images' 
    OUTPUT_FILE = 'result.json'

    if not os.path.exists(INPUT_DIR):
        print(f"Directory {INPUT_DIR} not found. Please create it and add images.")
    else:
        results = []
        all_image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for filename in all_image_files:
            img_path = os.path.join(INPUT_DIR, filename)
            res = run_pipeline(img_path)
            results.append(res)

        with open(OUTPUT_FILE, 'w') as f:
            json.dump(results, f, indent=4)