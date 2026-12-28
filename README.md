# ⚽ Arabic Football Multimodal Analysis

**Project 1 — Specialized Models Pipeline**

Lebanese University — Faculty of Information  
Programming Languages for Data Science | Academic Year 2026–2027

## 📌 Project Overview

This project implements a multimodal artificial intelligence pipeline designed to analyze Arabic football-related content collected from YouTube.

The system combines specialized AI models to process textual, visual, and audio data, transforming unstructured multimedia content into structured and meaningful information.

The project demonstrates practical applications of Natural Language Processing (NLP), Computer Vision, Automatic Speech Recognition (ASR), and Object-Oriented Programming (OOP).

## 🎯 Project Objectives

- Collect and preprocess Arabic YouTube comments using Apify.
- Classify comments into positive, negative, and neutral sentiments.
- Extract named entities from Arabic text.
- Detect objects and their visual attributes using YOLO.
- Convert Arabic speech into written text using Whisper.
- Generate structured CSV and JSON files, charts, and annotated images.
- Implement a modular and reproducible Python architecture.

## 🏗️ System Architecture

```text
Arabic YouTube Football Content
              |
       Data Acquisition
           (Apify)
              |
      Data Preprocessing
              |
   +----------+----------+
   |          |          |
  Text      Images      Audio
   |          |          |
CAMeLBERT   YOLO11    Whisper
   +          |          |
  NER      Attributes  Transcripts
   |          |          |
   +----------+----------+
              |
       Structured Outputs
      CSV / JSON / Charts
```

## 🛠️ Technologies and AI Models

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| Apify | YouTube data acquisition |
| CAMeLBERT | Arabic sentiment classification |
| Arabic NER | Named entity recognition |
| ONNX Runtime | Optimized NER inference |
| YOLO11n | Object detection |
| Faster Whisper | Arabic speech recognition |
| Pandas | Data processing |
| Matplotlib | Data visualization |
| PyAV | Audio processing |
| yt-dlp | Multimedia acquisition |
| Git and GitHub | Version control |
| Notion | Team collaboration and documentation |

## 📊 Pipeline Components

### 1. Data Acquisition — Apify

The pipeline uses the `streamers/youtube-comments-scraper` actor to collect public YouTube comments.

Data preprocessing includes:

- Removing URLs and unnecessary characters.
- Removing Arabic diacritics and tatweel.
- Normalizing Arabic letters.
- Removing empty, duplicate, and emoji-only comments.
- Anonymizing usernames.
- Preserving available comment identifiers, dates, and likes.

**Collected dataset:**

| Data | Quantity |
|---|---:|
| Raw comment records | 1,000 |
| Cleaned comments | 622 |
| Anonymized authors | 568 |
| Images | 10 |
| Audio tracks | 5 |

### 2. Arabic Sentiment Analysis

The sentiment analysis component uses:

`CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment`

Each comment is classified into one of three sentiment categories, with an associated confidence score.

#### Final Results

| Sentiment | Comments | Percentage |
|---|---:|---:|
| Neutral | 254 | 40.84% |
| Positive | 194 | 31.19% |
| Negative | 174 | 27.97% |
| **Total** | **622** | **100%** |

![Sentiment Distribution](outputs/figures/sentiment.png)

Neutral sentiment represents the largest category, followed by positive and negative sentiment.

### 3. Named Entity Recognition — NER

The pipeline uses the `hatmimoha/arabic-ner` model through its quantized ONNX export:

`onnx-community/arabic-ner-ONNX`

The model supports the following entity categories:

| Entity | Description |
|---|---|
| PERSON | People and football players |
| LOCATION | Countries, cities, and locations |
| ORGANIZATION | Organizations and football clubs |
| DATE | Dates and time references |
| EVENT | Events |
| PRODUCT | Products |
| COMPETITION | Football competitions and tournaments |
| PRICE | Prices |
| DISEASE | Medical conditions |

Comments are processed in batches of 16 and truncated to a maximum of 480 tokens.

The extracted entities are stored in JSON format within the text results CSV. A separate CSV summarizes the most frequent entities by category.

### 4. Computer Vision — YOLO

The computer vision component uses `yolo11n.pt` to detect objects in images extracted from football-related
