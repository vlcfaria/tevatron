import logging
import os
import pickle
import sys
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    HfArgumentParser,
)

from tevatron.retriever.arguments import (
    DataArguments,
    ModelArguments,
)
from tevatron.retriever.arguments import TevatronTrainingArguments as TrainingArguments
from tevatron.retriever.collator import EncodeCollator
from tevatron.retriever.dataset import EncodeDataset, LengthSortedBatchSampler
from tevatron.retriever.modeling import DenseModel, EncoderOutput
from tevatron.utils.io import ensure_parent_dir

logger = logging.getLogger(__name__)


def encode(
    model,
    tokenizer,
    data_args: DataArguments,
    training_args: TrainingArguments,
    device=None,
    verbose=True,
):
    """Encode EncodeDataset(data_args) in-memory; returns (reps, lookup_ids)."""
    device = device if device is not None else training_args.device
    encode_dataset = EncodeDataset(
        data_args=data_args,
    )

    encode_collator = EncodeCollator(
        data_args=data_args,
        tokenizer=tokenizer,
    )

    workers = training_args.dataloader_num_workers
    if workers > 0:
        # Fast tokenizers spawn rayon threads internally; one thread pool per
        # DataLoader worker causes oversubscription when 4 GPUs share a node.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    pin_memory = torch.cuda.is_available()
    loader_kwargs = {
        "collate_fn": encode_collator,
        "num_workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    if data_args.length_bucketing:
        batch_sampler = LengthSortedBatchSampler(
            encode_dataset.text_lengths(),
            training_args.per_device_eval_batch_size,
        )
        encode_loader = DataLoader(
            encode_dataset,
            batch_sampler=batch_sampler,
            **loader_kwargs,
        )
    else:
        encode_loader = DataLoader(
            encode_dataset,
            batch_size=training_args.per_device_eval_batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )

    encoded = None
    lookup_indices = []
    cursor = 0
    model = model.to(device)
    model.eval()

    for batch_ids, batch in tqdm(encode_loader) if verbose else encode_loader:
        with (
            torch.amp.autocast("cuda")
            if training_args.fp16 or training_args.bf16
            else nullcontext()
        ):
            with torch.no_grad():
                for k, v in batch.items():
                    batch[k] = v.to(device, non_blocking=pin_memory)
                if data_args.encode_is_query:
                    model_output: EncoderOutput = model(query=batch)
                    reps = model_output.q_reps
                else:
                    model_output: EncoderOutput = model(passage=batch)
                    reps = model_output.p_reps
        if reps.dtype == torch.bfloat16:
            reps = reps.float()
        reps = reps.cpu().detach().numpy()
        if encoded is None:
            encoded = np.empty((len(encode_dataset), reps.shape[1]), dtype=reps.dtype)
        encoded[cursor : cursor + len(batch_ids)] = reps
        cursor += len(batch_ids)
        lookup_indices.extend(batch_ids)

    if encoded is None:
        raise ValueError("No rows were encoded")
    return encoded, lookup_indices


def main(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: TrainingArguments,
    device=None,
):
    if device is None and (training_args.local_rank > 0 or training_args.n_gpu > 1):
        raise NotImplementedError("Multi-GPU encoding is not supported.")

    if data_args.encode_output_path:
        ensure_parent_dir(data_args.encode_output_path)

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )

    if training_args.dataloader_num_workers > 0:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name
        if model_args.tokenizer_name
        else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if data_args.padding_side == "right":
        tokenizer.padding_side = "right"
    else:
        tokenizer.padding_side = "left"

    if training_args.bf16:
        torch_dtype = torch.bfloat16
    elif training_args.fp16:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model = DenseModel.load(
        model_args.model_name_or_path,
        pooling=model_args.pooling,
        normalize=model_args.normalize,
        lora_name_or_path=model_args.lora_name_or_path,
        cache_dir=model_args.cache_dir,
        torch_dtype=torch_dtype,
        attn_implementation=model_args.attn_implementation,
    )

    encoded, lookup_indices = encode(
        model, tokenizer, data_args, training_args, device=device
    )

    if data_args.encode_output_path:
        with open(data_args.encode_output_path, "wb") as f:
            pickle.dump((encoded, lookup_indices), f)

    return encoded, lookup_indices


if __name__ == "__main__":
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        data_args: DataArguments
        training_args: TrainingArguments

    main(model_args, data_args, training_args)
