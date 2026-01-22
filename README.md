# Intelligent Document AI for Invoice & Loan Quote Field Extraction

## Overview

This project implements an **Intelligent Document AI system** designed to automatically extract key fields from **invoices and tractor loan quotes**. The solution is built to handle **diverse document layouts**, **multiple languages**, and **varying image qualities**, including scanned documents and mobile photographs.

The system is optimized for **accuracy, robustness, and cost efficiency**, making it suitable for real-world financial and enterprise document processing workflows.

---

## Problem Statement Alignment

This solution directly addresses the core objectives of the hackathon:

- **Robust Field Extraction**  
  Supports both structured and semi-structured documents with varying formats.

- **Multilingual Support**  
  Processes documents in **English, Hindi, and Gujarati**.

- **Performance-Driven Design**  
  Focuses on high extraction accuracy, low inference latency, and reduced compute costs.

---

## System Architecture & Pipeline

### 1. Document Ingestion

- Accepts invoice and loan quote documents as images
- Standardizes inputs for downstream processing

---

### 2. Visual Preprocessing

To handle inconsistent image quality and the absence of annotated ground truth, the system applies the following techniques:

- **Contrast Enhancement**  
  Uses *CLAHE (Contrast Limited Adaptive Histogram Equalization)* to improve readability in low-light images

- **Grayscale Conversion**  
  Reduces noise and simplifies visual input

- **Image Standardization**  
  Resizes images to a uniform width to ensure consistent bounding box coordinates

---

### 3. Visual & Textual Understanding

The core extraction engine is powered by a **Visual Language Model (VLM)**:

- **Model:** `Qwen2.5-VL-3B-Instruct`

Key capabilities:
- Joint understanding of **text and layout**
- **Zero-shot entity extraction** without task-specific training
- Direct interpretation of **visual elements** such as stamps and signatures

---

### 4. Semantic Reasoning & Data Structuring

Extracted fields are validated and refined through a semantic post-processing layer:

- **Fuzzy Matching for Dealer Names**
  - Uses `RapidFuzz` with the **WRatio** scorer
  - A **90% similarity threshold** links extracted names to a master dataset
  - Names below the threshold are treated as new entities

- **Dynamic Confidence Scoring**
  - **60%** — Presence and completeness of required fields
  - **40%** — Dealer name match quality

---

### 5. Cost & Latency Estimation

- Inference time is measured per document
- Estimated cost is calculated using **NVIDIA T4 GPU pricing**
- Enables tracking of operational efficiency and scalability

---

## Handling the Absence of Ground Truth

Due to limited labeled data, the system adopts a **pseudo-labeling strategy**:

- High-confidence outputs (complete field extraction and strong fuzzy match scores) are treated as **provisional ground truth**
- Enables **self-consistency validation** without manual annotation
- Supports iterative improvement of extraction quality

---

## Tech Stack

- **Model:** Qwen2.5-VL-3B-Instruct
- **Frameworks:** PyTorch, Hugging Face Transformers
- **Image Processing:** OpenCV
- **String Matching:** RapidFuzz (WRatio)

---

## Key Highlights

- Zero-shot document understanding
- Multilingual extraction without custom OCR training
- Robust to real-world image noise and layout variations
- Cost-aware and latency-optimized design
