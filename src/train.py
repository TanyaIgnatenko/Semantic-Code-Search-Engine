import random
import numpy as np
import torch
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, losses
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from transformers import TrainerCallback
from datasets import Dataset
from typing import List, Tuple
import os
import json

os.environ["WANDB_DISABLED"] = "true"

class LossTrackingCallback(TrainerCallback):
    def __init__(self):
        self.loss_history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.loss_history.append(logs["loss"])

def train_model(
    model_name: str,
    train_pairs: List[Tuple[str, str]],
    output_path: str,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    seed: int = 32
) -> Tuple[SentenceTransformer, List[float]]:
    """
    Fine-tune a SentenceTransformer model with MultipleNegativesRankingLoss using SentenceTransformerTrainer.
    Returns trained model and list of loss values per training step.
    """
    # Ensure reproducibility across runs
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Prepare dataset for training with MultipleNegativesRankingLoss
    train_dataset = Dataset.from_dict({
        "anchor": [a for a, p in train_pairs],
        "positive": [p for a, p in train_pairs]
    })

    model = SentenceTransformer(model_name)
    loss_fn = losses.MultipleNegativesRankingLoss(model)

    # Create loss tracking callback
    loss_tracker = LossTrackingCallback()

    training_args = SentenceTransformerTrainingArguments(
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        logging_steps=1,
        seed=seed,
        output_dir=output_path
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        train_dataset=train_dataset,
        loss=loss_fn,
        args=training_args,
        callbacks=[loss_tracker],
    )

    trainer.train()

    trainer.save_model(output_path)  # Save model to disk

    with open(f"{output_path}/loss_history.json", "w") as f: # Save loss history to disk
        json.dump({"loss": loss_tracker.loss_history}, f)

    return model, loss_tracker.loss_history
