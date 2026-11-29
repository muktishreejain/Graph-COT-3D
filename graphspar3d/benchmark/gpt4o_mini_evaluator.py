"""
State-of-the-Art Evaluation: GPT-4o mini on CLEVR-CoGenT using GitHub Models API.

Evaluates GPT-4o mini as a pure Vision-Language Model baseline (no scene graphs).
Compares performance with Graph-CoT-3D framework.
"""

import os
import json
import base64
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
from collections import defaultdict
from tqdm import tqdm
from PIL import Image
import io
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from .question_loader import load_questions_by_image

# Import for answer normalization (existing pipeline)
try:
    from .answer_matcher import Answer
except ImportError:
    from .answer_matcher import normalize_answer

    class Answer:
        def __init__(self, value: str):
            self.value = normalize_answer(value)

logger = logging.getLogger(__name__)


class GPT4oMiniEvaluator:
    """Evaluates GPT-4o mini on VQA tasks using GitHub Models API."""

    def __init__(
        self,
        output_dir: str,
        image_dir: str,
        questions_file: str,
        max_images: int = 500,
        batch_size: int = 1,
        checkpoint_interval: int = 100,
        github_token: Optional[str] = None,
        request_delay: float = 2.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
    ):
        """
        Initialize evaluator.

        Args:
            output_dir: Directory to save results
            image_dir: Directory containing CoGenT validation images
            questions_file: Path to spatialquestions.json
            max_images: Maximum number of images to evaluate
            batch_size: Batch size (currently 1 for sequential API calls)
            checkpoint_interval: Save intermediate results every N questions
        """
        self.output_dir = Path(output_dir)
        self.image_dir = Path(image_dir)
        self.questions_file = Path(questions_file)
        self.max_images = max_images
        self.batch_size = batch_size
        self.checkpoint_interval = checkpoint_interval
        self.github_token = github_token
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize API client
        self._init_client()

        # Track results
        self.predictions = []
        self.results_by_category = defaultdict(list)
        self.debug_count = 0

    def _init_client(self):
        """Initialize OpenAI client for GitHub Models."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI library required. Install with: pip install openai"
            )

        token = self.github_token or os.environ.get("GITHUB_TOKEN")
        if not token:
            raise ValueError(
                "GITHUB_TOKEN environment variable not set. "
                "Set it with: $Env:GITHUB_TOKEN='your_token' or pass --github-token"
            )

        # GitHub Models endpoint
        self.client = OpenAI(
            base_url="https://models.github.ai/inference",
            api_key=token,
        )
        self.model_name = "gpt-4o-mini"

        logger.info(f"Initialized OpenAI client for model: {self.model_name}")

    def _load_image_base64(self, image_path: Path) -> str:
        """Load image and encode to base64."""
        try:
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode != "RGB":
                    img = img.convert("RGB")
                # Encode to base64
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=95)
                buffer.seek(0)
                return base64.standard_b64encode(buffer.read()).decode("utf-8")
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            raise

    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer using the benchmark's expected string format."""
        if answer is None:
            return ""

        text = str(answer).strip().lower()
        text = text.replace("’", "'")
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\b(the|a|an)\b", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _extract_final_answer(self, answer: str) -> str:
        """Extract the final answer from a potentially verbose model response."""
        if answer is None:
            return ""

        raw = str(answer).strip()
        if not raw:
            return ""

        # Prefer the last non-empty line if the model emitted multiple lines.
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(lines) > 1:
            return lines[-1]

        # If the response contains multiple sentences, keep the last sentence.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if s.strip()]
        if len(sentences) > 1:
            return sentences[-1]

        # If the model prefaces the answer with an explanation, grab the tail.
        match = re.search(r"(?:answer(?: is|:)?|final answer(?: is|:)?|it is|they are|there are)\s*(.+)$", raw, re.IGNORECASE)
        if match:
            return match.group(1).strip()

        return raw

    def _is_explanation(self, answer: str) -> bool:
        """Heuristic to reject verbose or explanatory responses."""
        if not answer:
            return True
        text = str(answer).strip()
        if "\n" in text or len(re.split(r"(?<=[.!?])\s+", text)) > 1:
            return True
        if re.search(r"\b(because|therefore|the answer is|i think|i believe|it is|there are|this is|since)\b", text, re.IGNORECASE):
            return True
        return False

    def _build_batch_prompt(self, questions: List[Dict]) -> str:
        """Build a prompt for answering multiple questions about one image."""
        question_list = "\n".join(
            f'{i}. {q.get("question", "")}'  
            for i, q in enumerate(questions, start=1)
        )
        return (
            "You are evaluating the CLEVR benchmark.\n\n"
            "Below are MULTIPLE questions about a single image.\n"
            "Answer EACH question with ONLY the final answer.\n\n"
            "Return a JSON object where:  \n"
            "- Keys are question numbers (as strings): '1', '2', '3', etc.\n"
            "- Values are ONLY the final answers (no explanations, no sentences).\n\n"
            "Allowed answer formats:\n"
            "- yes / no\n"
            "- integer (e.g., 3, 5, 0)\n"
            "- object description (e.g., purple cube, cyan sphere)\n"
            "- color, shape, material, or size\n"
            "- multiple objects separated by semicolon (e.g., 'purple cube; red cube; yellow cylinder')\n\n"
            "Example output:\n"
            '{"1": "3", "2": "purple cube", "3": "purple cube; red cube", "4": "yes"}\n\n'
            f"Questions:\n{question_list}\n\n"
            "Return ONLY the JSON object, no other text."
        )

    def query_model_batch(self, image_base64: str, questions: List[Dict], timeout: int = 60) -> Dict[int, str]:
        """
        Query GPT-4o mini with image and multiple questions, returning JSON-parsed answers.

        Args:
            image_base64: Base64-encoded image
            questions: List of question dicts

        Returns:
            Dict mapping question index to answer
        """
        logger.info("Model identifier: %s", self.model_name)
        logger.info("Number of questions in batch: %d", len(questions))

        system_prompt = self._build_batch_prompt(questions)

        def do_request():
            # Perform the API call (runs in worker thread)
            return self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Return only the JSON object with answers."},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}", "detail": "low"},
                            },
                        ],
                    },
                ],
                temperature=0.0,
                top_p=1.0,
                max_tokens=200,
            )

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 2):
            try:
                # Run request with timeout using a ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=1) as ex:
                    future = ex.submit(do_request)
                    try:
                        response = future.result(timeout=timeout)
                    except FuturesTimeoutError:
                        future.cancel()
                        logger.error("API request timed out after %d seconds", timeout)
                        raise TimeoutError(f"API request timed out after {timeout} seconds")

                logger.info("Raw response object: %s", response)

                # Extract message content safely
                try:
                    raw_content = response.choices[0].message.content.strip()
                except Exception as e:
                    logger.error("Malformed response structure: %s", e)
                    raise

                logger.info("Raw message content: %s", raw_content)

                # Parse JSON response
                try:
                    answers_dict = json.loads(raw_content)
                    return {int(k) if k.isdigit() else k: v for k, v in answers_dict.items()}
                except json.JSONDecodeError as parse_error:
                    logger.error("Failed to parse JSON response: %s", raw_content)
                    logger.error("Parse error: %s", parse_error)
                    raise ValueError(f"Model did not return valid JSON: {raw_content}")
            except Exception as exc:
                last_error = exc
                is_rate_limit = (
                    getattr(exc, "status_code", None) == 429
                    or "429" in str(exc)
                    or "too many requests" in str(exc).lower()
                )
                if is_rate_limit and attempt <= self.max_retries:
                    delay = self.retry_base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "Rate-limit hit on attempt %d/%d; retrying in %.1f seconds", attempt, self.max_retries + 1, delay
                    )
                    time.sleep(delay)
                    continue
                logger.error("API request raised an exception")
                logger.error("Exception details: %s", exc)
                raise

        if last_error is not None:
            raise last_error
        raise RuntimeError("Request failed without an error")

    def load_questions(self) -> Dict[str, List[Dict]]:
        """Load questions from spatialquestions.json grouped by image."""
        by_image, has_answers = load_questions_by_image(self.questions_file)

        # Filter to first max_images and preserve question order.
        filtered_questions = {}
        count = 0
        for img_file, questions in by_image.items():
            if count >= self.max_images:
                break
            filtered_questions[img_file] = questions
            count += 1

        logger.info(
            "Loaded questions for %s images (ground-truth answers present: %s)",
            len(filtered_questions),
            has_answers,
        )
        return filtered_questions

    def evaluate(self) -> Dict[str, Any]:
        """
        Main evaluation loop. Batches all questions per image into single API call.

        Returns:
            Summary results
        """
        questions_by_image = self.load_questions()

        # Check for checkpoint
        checkpoint_path = self.output_dir / "checkpoint.json"
        if checkpoint_path.exists():
            with open(checkpoint_path) as f:
                self.predictions = json.load(f)
            logger.info(f"Resumed from checkpoint with {len(self.predictions)} predictions")

        total_images = len(questions_by_image)
        pbar = tqdm(total=total_images, desc="Evaluating images")

        # For each image (ONE API call per image, not per question)
        for image_idx, (image_filename, questions) in enumerate(questions_by_image.items()):
            # Skip if all questions for this image are already evaluated
            evaluated_count = sum(
                1 for p in self.predictions 
                if p["image"] == image_filename
            )
            if evaluated_count == len(questions):
                pbar.update(1)
                continue

            # Construct image path
            image_path = self.image_dir / image_filename
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                pbar.update(1)
                continue

            try:
                image_base64 = self._load_image_base64(image_path)
            except Exception as e:
                logger.error(f"Failed to load {image_filename}: {e}")
                pbar.update(1)
                continue

            logger.info(f"Evaluating image {image_idx + 1}/{total_images}: {image_filename}")

            if image_idx > 0:
                logger.info("Sleeping %.1f seconds before next image request", self.request_delay)
                time.sleep(self.request_delay)

            # Per-image progress logging and timed API call
            start_ts = datetime.now()
            start_ts_str = start_ts.isoformat()
            success = False
            answers_dict = {}

            logger.info("[%d/%d] Sending request for image %s - start: %s", image_idx + 1, total_images, image_filename, start_ts_str)

            try:
                answers_dict = self.query_model_batch(image_base64, questions, timeout=60)
                success = True
            except TimeoutError as te:
                logger.error("[%d/%d] Timeout for image %s: %s", image_idx + 1, total_images, image_filename, te)
                success = False
            except Exception as e:
                logger.error("[%d/%d] Request failed for image %s: %s", image_idx + 1, total_images, image_filename, e)
                success = False

            end_ts = datetime.now()
            end_ts_str = end_ts.isoformat()
            duration = (end_ts - start_ts).total_seconds()

            logger.info(
                "[%d/%d] Finished request for image %s - end: %s duration=%.2fs success=%s",
                image_idx + 1,
                total_images,
                image_filename,
                end_ts_str,
                duration,
                success,
            )

            if not success:
                # Skip this image and continue
                pbar.update(1)
                continue

            # Process each question's answer
            for q_idx, question_obj in enumerate(questions):
                # Skip if already evaluated
                if any(
                    p["image"] == image_filename and p["question_idx"] == q_idx
                    for p in self.predictions
                ):
                    continue

                question_text = question_obj.get("question", "")
                ground_truth = question_obj.get("answer", "")
                question_category = (
                    question_obj.get("category")
                    or question_obj.get("question_type")
                    or "unknown"
                )
                program = question_obj.get("program", [])

                # Get answer from batch response (key is 1-indexed in JSON)
                predicted_answer = answers_dict.get(q_idx + 1, "MISSING")

                final_answer = self._extract_final_answer(predicted_answer)
                pred_norm = self._normalize_answer(final_answer)
                gt_norm = self._normalize_answer(ground_truth)

                # Check correctness
                is_correct = pred_norm == gt_norm

                if self.debug_count < 20:
                    logger.info(
                        "DEBUG[%s] image=%s q_idx=%d question=%s",
                        self.debug_count + 1,
                        image_filename,
                        q_idx,
                        question_text,
                    )
                    logger.info("DEBUG[%s] gt=%s", self.debug_count + 1, ground_truth)
                    logger.info(
                        "DEBUG[%s] gpt_raw=%s",
                        self.debug_count + 1,
                        predicted_answer,
                    )
                    logger.info(
                        "DEBUG[%s] extracted=%s",
                        self.debug_count + 1,
                        final_answer,
                    )
                    logger.info(
                        "DEBUG[%s] normalized=%s",
                        self.debug_count + 1,
                        pred_norm,
                    )
                    logger.info(
                        "DEBUG[%s] correct=%s", self.debug_count + 1, is_correct
                    )
                    logger.info(
                        "DEBUG[%s] category=%s",
                        self.debug_count + 1,
                        question_category,
                    )
                    self.debug_count += 1

                # Store prediction
                prediction = {
                    "image": image_filename,
                    "image_idx": image_idx,
                    "question_idx": q_idx,
                    "question": question_text,
                    "predicted_answer": predicted_answer,
                    "predicted_answer_norm": pred_norm,
                    "extracted_answer": final_answer,
                    "ground_truth": ground_truth,
                    "ground_truth_norm": gt_norm,
                    "is_correct": is_correct,
                    "question_category": question_category,
                    "parsed_category": question_category,
                    "program": program,
                }

                self.predictions.append(prediction)
                self.results_by_category[question_category].append(is_correct)

            pbar.update(1)

            # Checkpoint every N images
            if (image_idx + 1) % self.checkpoint_interval == 0:
                self._save_checkpoint()
                logger.info(
                    f"Saved checkpoint: {len(self.predictions)} predictions after {image_idx + 1} images"
                )

        pbar.close()

        # Compute summary
        summary = self._compute_summary()

        return summary

    def _save_checkpoint(self):
        """Save intermediate results."""
        checkpoint_path = self.output_dir / "checkpoint.json"
        with open(checkpoint_path, "w") as f:
            json.dump(self.predictions, f, indent=2)

    def _compute_summary(self) -> Dict[str, Any]:
        """Compute evaluation metrics."""
        if not self.predictions:
            logger.warning("No predictions to summarize")
            return {}

        # Overall accuracy
        correct = sum(1 for p in self.predictions if p["is_correct"])
        total = len(self.predictions)
        overall_accuracy = correct / total if total > 0 else 0.0

        # Category-wise accuracy
        category_accuracy = {}
        for category, results in self.results_by_category.items():
            cat_correct = sum(results)
            cat_total = len(results)
            category_accuracy[category] = {
                "accuracy": cat_correct / cat_total if cat_total > 0 else 0.0,
                "count": cat_total,
            }

        # Confusion matrix: predicted vs ground truth answers
        confusion_matrix = self._build_confusion_matrix()

        summary = {
            "model": self.model_name,
            "dataset": "cogent",
            "split": "valB",
            "total_questions": total,
            "correct_predictions": correct,
            "overall_accuracy": overall_accuracy,
            "category_accuracy": category_accuracy,
            "confusion_matrix": confusion_matrix,
        }

        return summary

    def _build_confusion_matrix(self) -> Dict[str, Dict[str, int]]:
        """Build confusion matrix of predicted vs ground truth answers."""
        confusion = defaultdict(lambda: defaultdict(int))
        for pred in self.predictions:
            gt = pred["ground_truth_norm"]
            pred_ans = pred["predicted_answer_norm"]
            confusion[gt][pred_ans] += 1

        return {gt: dict(preds) for gt, preds in confusion.items()}

    def save_results(self):
        """Save all results to output directory."""
        # Save predictions
        predictions_path = self.output_dir / "predictions.json"
        with open(predictions_path, "w") as f:
            json.dump(self.predictions, f, indent=2)
        logger.info(f"Saved predictions: {predictions_path}")

        # Compute and save summary
        summary = self._compute_summary()
        summary_path = self.output_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved summary: {summary_path}")

        # Save category accuracy
        category_accuracy_path = self.output_dir / "category_accuracy.json"
        with open(category_accuracy_path, "w") as f:
            json.dump(summary.get("category_accuracy", {}), f, indent=2)
        logger.info(f"Saved category accuracy: {category_accuracy_path}")

        # Save confusion matrix
        confusion_matrix_path = self.output_dir / "confusion_matrix.json"
        with open(confusion_matrix_path, "w") as f:
            json.dump(summary.get("confusion_matrix", {}), f, indent=2)
        logger.info(f"Saved confusion matrix: {confusion_matrix_path}")

        # Clean up checkpoint
        checkpoint_path = self.output_dir / "checkpoint.json"
        if checkpoint_path.exists():
            checkpoint_path.unlink()

        return summary

    def get_category_accuracies(self) -> Dict[str, float]:
        """Extract specific category accuracies for paper table."""
        summary = self._compute_summary()
        category_accuracy = summary.get("category_accuracy", {})

        return {
            "spatial_single_hop": category_accuracy.get("spatial_single_hop", {}).get(
                "accuracy", 0.0
            ),
            "spatial_multi_hop": category_accuracy.get("spatial_multi_hop", {}).get(
                "accuracy", 0.0
            ),
            "occlusion": category_accuracy.get("occlusion", {}).get("accuracy", 0.0),
            "counterfactual": category_accuracy.get("counterfactual", {}).get(
                "accuracy", 0.0
            ),
            "overall": summary.get("overall_accuracy", 0.0),
        }


def run_gpt4o_mini_evaluation(
    output_base: str = "outputs/sota/gpt4o_mini",
    image_dir: str = "data/CLEVR_CoGenT_v1.0/images/valB",
    questions_file: str = "outputs/cogent_spatialocc_10k/spatialquestions.json",
    max_images: int = 500,
    github_token: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run GPT-4o mini evaluation.

    Args:
        output_base: Base output directory
        image_dir: Path to CoGenT validation images
        questions_file: Path to questions file
        max_images: Maximum images to evaluate

    Returns:
        Summary results
    """
    evaluator = GPT4oMiniEvaluator(
        output_dir=output_base,
        image_dir=image_dir,
        questions_file=questions_file,
        max_images=max_images,
        checkpoint_interval=100,
        github_token=github_token,
    )

    logger.info("Starting GPT-4o mini evaluation...")
    summary = evaluator.evaluate()
    evaluator.save_results()

    return summary
