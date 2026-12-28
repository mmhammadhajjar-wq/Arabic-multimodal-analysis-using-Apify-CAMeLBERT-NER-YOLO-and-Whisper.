# Project 1 — Arabic football specialised models

Lebanese University | Programming Languages for Data Science

Pipeline with one specialised model per modality, run on public Arabic YouTube football content:

1. **Data acquisition (`scrape`)**: Apify actor `streamers/youtube-comments-scraper` collects comments into `data/comments.csv`. Text is cleaned (URLs, diacritics, tatweel, alef normalisation, empty/emoji-only/duplicate rows removed). Authors are anonymised as `user_001`, `user_002`, ...
   Images and audio: direct media URLs from `urls.json` or returned by Apify are downloaded. If more media is needed, public videos in `urls.json` are processed with `yt-dlp`: frames that show at least three distinct YOLO classes are saved to `data/images/`, and 60-second audio tracks (16 kHz mono WAV) are cut to `data/audio/`.
2. **Text (`text`)**: `CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment` labels sentiment (positive / negative / neutral). An Arabic NER model, `hatmimoha/arabic-ner`, is used through its quantized ONNX export `onnx-community/arabic-ner-ONNX` with `onnxruntime`. It returns PERSON, LOCATION, ORGANIZATION, DATE, EVENT, PRICE, PRODUCT, COMPETITION and DISEASE entities. Batches of 16, comments truncated to 480 tokens.
3. **Vision (`vision`)**: `yolo11n.pt` detects three objects per image. Each object is an instance of `DetectedObject` or of a dynamically generated subclass (`Tree`, `Car`, `Person`, ... via `type()`). Three computed attributes: `color` (nearest palette colour), `size` (small/medium/large area) and `position` (left/center/right).
4. **Speech (`speech`)**: `faster-whisper` (CTranslate2 Whisper). Audio is decoded to 16 kHz mono with PyAV (FFmpeg libraries, no `ffmpeg` program needed). Language is forced to Arabic (`ar`) and recorded in the model log. Model size comes from `WHISPER_MODEL` in `.env` (`small` by default; this run used `base`).
5. **Bonus**: sentiment and NER are also applied to the Whisper transcripts when they exist (`outputs/transcript_text_results.csv`).

Model names, revisions and package versions are recorded in `outputs/model_versions.json`. Random seed is fixed to 42.

## Setup (Windows, PowerShell)

Python 3.11 is used for dependency compatibility.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Put your Apify token in `.env` (`APIFY_TOKEN=...`). Never commit `.env`. Edit `urls.json` to add approved public video URLs.

Model folders: on first run the pipeline downloads the models from Hugging Face. With a slow network you can pre-download them into local folders and point `.env` to them:

- `NER_LOCAL_DIR=models/arabic-ner-onnx` with `model_quantized.onnx`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`
- `WHISPER_MODEL_PATH=models/faster-whisper-base` with `model.bin`, `config.json`, `tokenizer.json`, `vocabulary.txt`

`models/` is ignored by Git.

## Run

From the project folder, use the virtual environment Python. For example with the existing `.venv311` environment:

```powershell
.\.venv311\Scripts\python.exe run_pipeline.py scrape
.\.venv311\Scripts\python.exe run_pipeline.py vision
.\.venv311\Scripts\python.exe run_pipeline.py speech
.\.venv311\Scripts\python.exe run_pipeline.py text
```

- `all` runs scrape, vision, speech and text.
- `local` runs vision, speech and text on existing data.
- `python run_pipeline.py text` needs only `data/comments.csv` (no Apify token).

## Outputs

| Path | Content |
| --- | --- |
| `data/comments.csv` | `comment_id, post_id, date, likes, author, text` |
| `data/images/001.jpg ...` | 10 images, each with at least three distinct objects |
| `data/audio/001.wav ...` | 5 Arabic tracks (WAV, 16 kHz mono), 30-300 seconds |
| `outputs/text_results.csv` | `comment_id, text, sentiment, sentiment_score, entities` (JSON list) |
| `outputs/figures/sentiment.png` | Sentiment distribution |
| `outputs/tables/entities.csv` | 10 most frequent entities per type |
| `outputs/image_objects.json` | Objects with `label, confidence, bbox, color, size, position` |
| `outputs/annotated/*.jpg` | Images with bounding boxes |
| `outputs/transcripts/<track_id>.txt` | One UTF-8 transcript per track |
| `outputs/transcripts.csv` | `track_id, duration_s, detected_language, model_size, processing_time_s` |
| `outputs/transcript_text_results.csv` | Bonus: sentiment and NER on transcripts |
| `outputs/model_versions.json` | Model names, revisions and package versions per stage |

## Status of this run (23 December 2026)

- Data: 622 clean comments scraped from `https://youtu.be/J1ybSgSu8bU` (1000 raw records, 568 anonymised authors); 10 frames, each with 3 objects from 3 different YOLO classes; 5 audio tracks of 60 s each.
- Text: 622 comments — neutral 254, positive 194, negative 174. Entity types found: PERSON, ORGANIZATION, LOCATION, DATE, PRODUCT, COMPETITION, EVENT, DISEASE. Bonus: 5 transcripts also analysed.
- Vision: 10 images, 3 objects each, attributes and annotated copies saved.
- Speech: 5 tracks, model `base`, language forced to `ar`, 46.8–101.6 s per track on CPU; one transcript file per track.
- Network note: Hugging Face downloads ran at about 50 KB/s during this run. The model files were downloaded in parallel into `models/` (249 MB, ignored by Git) and `.env` points to them. To use Whisper `small` later, set `WHISPER_MODEL=small`, clear `WHISPER_MODEL_PATH`, and expect a 460 MB download.

## Notes and limitations

- Relative publication dates (`2 days ago`) are kept as supplied by YouTube.
- `detected_language` is the language passed to Whisper (`ar` is forced, not independently detected).
- `color` is the nearest palette colour of the box, not a verified semantic attribute.
- The NER model is an int8 ONNX export of `hatmimoha/arabic-ner`. It covers PERSON, LOCATION and ORGANIZATION (plus other types), but it is not the CAMeL NER model.
- `data/images` are frames of the video in `urls.json`. `data/audio` are five 60-second segments of the same video.
- Public content only. Usernames are anonymised. API keys stay in `.env` (ignored by `.gitignore`).
- Nobody should commit `.env` or paste tokens into tracked files. Revoke any token that was shared in a file.

## AI assistance

The starter scaffold was generated with ChatGPT. This implementation was completed, reviewed and tested with an AI coding assistant (Freebuff). Every team member must read and explain the code.
