"""Task 1.1 - Arabic sentiment and named entity recognition."""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoTokenizer, pipeline

from src.utils import record_run

LOGGER = logging.getLogger(__name__)

SENTIMENT_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment"
# Quantized ONNX export of hatmimoha/arabic-ner (AraBERT-based, 9 entity types
# including PERSON, LOCATION and ORGANIZATION).
NER_MODEL = os.getenv("NER_MODEL", "onnx-community/arabic-ner-ONNX")
NER_BASE_MODEL = "hatmimoha/arabic-ner"
NER_ONNX_FILE = "onnx/model_quantized.onnx"
NER_LOCAL_DIR = os.getenv("NER_LOCAL_DIR", "models/arabic-ner-onnx")
BATCH_SIZE = 16
MAX_TOKENS = 480
TOP_ENTITIES = 10
RESULT_COLUMNS = ["comment_id", "text", "sentiment", "sentiment_score", "entities"]


@contextmanager
def _trusted_legacy_checkpoint_loading() -> Iterator[None]:
    """Allow legacy .bin checkpoints for the trusted CAMeL model repository.

    transformers 5.x loads .bin files with torch.load(weights_only=True), but
    PyTorch 2.6+ rejects legacy pickle checkpoints in that mode. The CAMeL
    sentiment model is published as pytorch_model.bin only, so we pass
    weights_only=False for the short time it loads.
    """
    import transformers.modeling_utils as modeling_utils

    original = modeling_utils.load_state_dict

    def patched(
        checkpoint_file: Any,
        map_location: Any = "cpu",
        weights_only: bool = True,
        **kwargs: Any,
    ) -> Any:
        return original(checkpoint_file, map_location=map_location, weights_only=False, **kwargs)

    modeling_utils.load_state_dict = patched
    try:
        yield
    finally:
        modeling_utils.load_state_dict = original


class OnnxNer:
    """Run the quantized ONNX Arabic NER model with onnxruntime."""

    def __init__(
        self,
        repo_id: str = NER_MODEL,
        onnx_file: str = NER_ONNX_FILE,
        local_dir: str | Path | None = NER_LOCAL_DIR,
        batch_size: int = BATCH_SIZE,
    ) -> None:
        from huggingface_hub import hf_hub_download

        self.repo_id = repo_id
        self.onnx_file = onnx_file
        self.batch_size = batch_size
        local_path = Path(local_dir) if local_dir else None
        if (
            local_path is not None
            and (local_path / "model_quantized.onnx").exists()
            and (local_path / "config.json").exists()
            and (local_path / "tokenizer.json").exists()
        ):
            self.model_path = local_path / "model_quantized.onnx"
            self.tokenizer = AutoTokenizer.from_pretrained(str(local_path))
            config_path = local_path / "config.json"
        else:
            self.model_path = Path(hf_hub_download(repo_id, onnx_file))
            self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
            config_path = Path(hf_hub_download(repo_id, "config.json"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.id2label = {int(key): str(value) for key, value in config["id2label"].items()}
        self.session = self._create_session(self.model_path)
        self.input_names = {item.name for item in self.session.get_inputs()}

    @staticmethod
    def _create_session(model_path: Path) -> Any:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        return ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def info(self) -> dict[str, Any]:
        """Return model details for the model log."""
        types = sorted(
            {
                label.partition("-")[2] or label
                for label in self.id2label.values()
                if label != "O"
            }
        )
        return {
            "model": self.repo_id,
            "base_model": NER_BASE_MODEL,
            "file": self.onnx_file,
            "entity_types": types,
        }

    def __call__(self, texts: list[str]) -> list[list[dict[str, Any]]]:
        """Return entity spans for each text, one list per text."""
        results: list[list[dict[str, Any]]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch,
                truncation=True,
                max_length=MAX_TOKENS,
                padding=True,
                return_tensors="np",
            )
            feeds = {
                name: encoded[name].astype(np.int64)
                for name in self.input_names
                if name in encoded
            }
            logits = self.session.run(None, feeds)[0]
            shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probabilities = shifted / shifted.sum(axis=-1, keepdims=True)
            predictions = probabilities.argmax(axis=-1)
            for input_ids, prediction, probability in zip(
                encoded["input_ids"], predictions, probabilities
            ):
                results.append(self._aggregate(input_ids, prediction, probability))
        return results

    def _join_tokens(self, tokens: list[str]) -> str:
        """Join WordPiece pieces back into words, e.g. ['جوز', '##يه'] -> 'جوزيه'."""
        pieces: list[str] = []
        for token in tokens:
            if token == self.tokenizer.unk_token:
                continue
            if token.startswith("##"):
                if pieces:
                    pieces[-1] += token[2:]
                else:
                    pieces.append(token[2:])
            else:
                pieces.append(token)
        return " ".join(pieces).strip()

    def _aggregate(
        self,
        input_ids: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
    ) -> list[dict[str, Any]]:
        """Merge sub-word predictions into word-level entity spans."""
        tokens = self.tokenizer.convert_ids_to_tokens([int(value) for value in input_ids])
        special = {
            self.tokenizer.cls_token,
            self.tokenizer.sep_token,
            self.tokenizer.pad_token,
        }
        entities: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None

        def close() -> None:
            nonlocal current
            if current is not None:
                word = self._join_tokens(current["tokens"])
                if word:
                    score = sum(current["scores"]) / len(current["scores"])
                    entities.append(
                        {"entity_group": current["type"], "word": word, "score": score}
                    )
                current = None

        for index, (token, prediction_id) in enumerate(zip(tokens, predictions)):
            if token in special:
                close()
                continue
            label = self.id2label.get(int(prediction_id), "O")
            if label == "O":
                close()
                continue
            prefix, _, entity_type = label.partition("-")
            if current is not None and (prefix == "B" or current["type"] != entity_type):
                close()
            if current is None:
                current = {"type": entity_type, "tokens": [], "scores": []}
            current["tokens"].append(token)
            current["scores"].append(float(probabilities[index, int(prediction_id)]))
        close()
        return entities


class TextAnalyzer:
    """Label every comment with sentiment and extract named entities."""

    def __init__(
        self,
        comments_path: str | Path = "data/comments.csv",
        outputs_dir: str | Path = "outputs",
        batch_size: int = BATCH_SIZE,
        ner_local_dir: str | Path | None = NER_LOCAL_DIR,
    ) -> None:
        self.comments_path = Path(comments_path)
        self.outputs_dir = Path(outputs_dir)
        self.batch_size = batch_size
        self.ner_local_dir = ner_local_dir

    @staticmethod
    def _shorten(pipe: Any, text: str) -> str:
        """Truncate one text with the tokenizer that belongs to the model."""
        tokenizer = pipe.tokenizer
        ids = tokenizer(
            text, truncation=True, max_length=MAX_TOKENS, add_special_tokens=False
        )["input_ids"]
        return tokenizer.decode(ids, skip_special_tokens=True)

    @staticmethod
    def _resolve_revision(repo_id: str) -> str:
        """Return the current commit hash of a Hugging Face model repository."""
        try:
            from huggingface_hub import HfApi

            return str(HfApi().model_info(repo_id).sha or "unknown")
        except Exception as exc:  # noqa: BLE001 - keep working offline
            LOGGER.warning("Could not resolve revision for %s: %s", repo_id, exc)
            return "unknown"

    def _model_info(self, pipe: Any) -> dict[str, str]:
        """Return the model name, revision and task of a loaded pipeline."""
        config = pipe.model.config
        return {
            "model": str(getattr(config, "_name_or_path", "")),
            "revision": str(
                getattr(config, "_commit_hash", "") or getattr(self, "_sentiment_revision", "unknown")
            ),
            "task": str(getattr(pipe, "task", "")),
        }

    def _load_pipelines(self) -> tuple[Any, Any]:
        """Download (first run) and load the sentiment and NER models."""
        self._sentiment_revision = self._resolve_revision(SENTIMENT_MODEL)
        with _trusted_legacy_checkpoint_loading():
            LOGGER.info("Loading sentiment model %s", SENTIMENT_MODEL)
            sentiment = pipeline(
                "text-classification", model=SENTIMENT_MODEL, dtype=torch.float32
            )
        LOGGER.info("Loading NER model %s", self.ner_local_dir or NER_MODEL)
        ner = OnnxNer(local_dir=self.ner_local_dir)
        return sentiment, ner

    def _predict(self, texts: list[str], sentiment: Any, ner: Any) -> list[dict[str, Any]]:
        """Run both models in batches and return one prediction record per text."""
        predictions: list[dict[str, Any]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            sent_inputs = [self._shorten(sentiment, text[:2000]) for text in batch]
            labels = sentiment(sent_inputs, batch_size=self.batch_size, truncation=True)
            entity_lists = ner([text[:2000] for text in batch])
            for label, entity_list in zip(labels, entity_lists):
                items = [
                    {
                        "type": str(entity["entity_group"]),
                        "text": str(entity["word"]).strip(),
                        "score": round(float(entity["score"]), 6),
                    }
                    for entity in entity_list
                ]
                predictions.append(
                    {
                        "sentiment": str(label["label"]).lower(),
                        "sentiment_score": float(label["score"]),
                        "entity_items": items,
                        "entities": json.dumps(items, ensure_ascii=False),
                    }
                )
        return predictions

    @staticmethod
    def _write_entity_table(predictions: list[dict[str, Any]], target: Path) -> None:
        """Write the 10 most frequent entities for every entity type."""
        counts: dict[str, Counter[str]] = {}
        for prediction in predictions:
            for item in prediction["entity_items"]:
                counts.setdefault(item["type"], Counter())[item["text"]] += 1
        table = [
            {"type": entity_type, "entity": entity, "count": count}
            for entity_type, counter in sorted(counts.items())
            for entity, count in counter.most_common(TOP_ENTITIES)
        ]
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(table, columns=["type", "entity", "count"]).to_csv(
            target, index=False, encoding="utf-8-sig"
        )
        LOGGER.info("Saved %s", target)

    @staticmethod
    def _plot_sentiment(
        predictions: list[dict[str, Any]],
        target: Path,
        title: str,
        ylabel: str,
    ) -> None:
        """Write a bar chart of the sentiment distribution."""
        target.parent.mkdir(parents=True, exist_ok=True)
        counts = pd.Series(
            [prediction["sentiment"] for prediction in predictions], dtype="object"
        ).value_counts()
        ax = counts.plot.bar(title=title)
        ax.set_xlabel("Sentiment")
        ax.set_ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(target, dpi=150)
        plt.close()
        LOGGER.info("Saved %s", target)

    def analyze_transcripts(self, sentiment: Any, ner: Any) -> None:
        """Bonus: apply sentiment and NER to Whisper transcripts when present."""
        transcript_dir = self.outputs_dir / "transcripts"
        files = sorted(transcript_dir.glob("*.txt")) if transcript_dir.exists() else []
        texts: list[str] = []
        track_ids: list[str] = []
        for path in files:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                track_ids.append(path.stem)
                texts.append(text)
        if not texts:
            LOGGER.info("No transcripts found; skipping transcript analysis")
            return
        LOGGER.info("Analysing %d transcripts", len(texts))
        predictions = self._predict(texts, sentiment, ner)
        out = pd.DataFrame(
            [
                {"track_id": track_id, "text": text, **prediction}
                for track_id, text, prediction in zip(track_ids, texts, predictions)
            ]
        )[["track_id", "text", "sentiment", "sentiment_score", "entities"]]
        target = self.outputs_dir / "transcript_text_results.csv"
        out.to_csv(target, index=False, encoding="utf-8-sig")
        LOGGER.info("Saved %s", target)
        self._plot_sentiment(
            predictions,
            self.outputs_dir / "figures" / "sentiment_transcripts.png",
            "Sentiment distribution (transcripts)",
            "Transcripts",
        )
        self._write_entity_table(
            predictions, self.outputs_dir / "tables" / "entities_transcripts.csv"
        )

    def run(self) -> None:
        """Analyse all comments and write the task outputs."""
        frame = pd.read_csv(self.comments_path).dropna(subset=["text"])
        if frame.empty:
            raise ValueError(f"No comments found in {self.comments_path}.")
        LOGGER.info("Analysing %d comments", len(frame))
        sentiment, ner = self._load_pipelines()
        texts = [str(text) for text in frame["text"]]
        predictions = self._predict(texts, sentiment, ner)
        out = pd.DataFrame(
            [
                {"comment_id": row.comment_id, "text": row.text, **prediction}
                for (_, row), prediction in zip(frame.iterrows(), predictions)
            ]
        )[RESULT_COLUMNS]
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        target = self.outputs_dir / "text_results.csv"
        out.to_csv(target, index=False, encoding="utf-8-sig")
        LOGGER.info("Saved %s", target)
        self._plot_sentiment(
            predictions,
            self.outputs_dir / "figures" / "sentiment.png",
            "Sentiment distribution",
            "Comments",
        )
        self._write_entity_table(predictions, self.outputs_dir / "tables" / "entities.csv")
        record_run(
            "text",
            {"sentiment": self._model_info(sentiment), "ner": ner.info()},
        )
        self.analyze_transcripts(sentiment, ner)
