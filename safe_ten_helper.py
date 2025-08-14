import numpy as np
import re
import json
import paddle
from mpi4py import MPI
import os
import pickle
import itertools
from pathlib import Path
from safetensors.numpy import save_file as safe_save_file

from paddlenlp.transformers.model_utils import shard_checkpoint
from paddlenlp.utils.env import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


pattern = re.compile(r"model-(\d+)-of-(\d+).safetensors")


def find_max_shard(keyname):
    return int(pattern.match(keyname).group(2))


def update_weight_map_key(shard_file, offset, max_num_shard):
    orig_shard_id = int(pattern.match(shard_file).group(1))
    shard_file = f"model-{orig_shard_id+offset:05d}-of-{max_num_shard:05d}.safetensors"
    return shard_file


def shard_state_dict(state_dict, rank, size):
    if state_dict:
        shards, index = shard_checkpoint(
            state_dict,
            max_shard_size="5GB",
            weights_name=SAFE_WEIGHTS_NAME,
            shard_format="naive",
        )
        if index is None:
            sharded_state_dicts = shards[SAFE_WEIGHTS_NAME]
            # Otherwise, let's build the index
            weight_map = {}

            shards = {}
            weights_name_suffix = Path(SAFE_WEIGHTS_NAME).suffix
            shard_file = SAFE_WEIGHTS_NAME.replace(
                weights_name_suffix, f"-{1:05d}-of-{1:05d}{weights_name_suffix}"
            )
            shards[shard_file] = sharded_state_dicts
            for key in sharded_state_dicts.keys():
                weight_map[key] = shard_file
            # Add the metadata
            total_size = sum(
                [int(np.prod(v.shape)) for v in sharded_state_dicts.values()]
            )
            metadata = {"total_size": int(total_size)}
            index = {"metadata": metadata, "weight_map": weight_map}
    else:
        shards = {}
        index = dict(metadata=dict(total_size=0), weight_map=dict())

    all_index = comm.allgather(index)
    shard_offset = list(
        itertools.accumulate(
            [
                (
                    find_max_shard(list(idx["weight_map"].values())[0])
                    if idx["weight_map"]
                    else 0
                )
                for idx in all_index
            ]
        )
    )
    max_num_shard = shard_offset[-1]
    shard_offset = [0] + shard_offset[:-1]
    offset = shard_offset[rank]
    print(f"new shard: {offset} of {max_num_shard}")

    outpath = "testout"
    os.makedirs(outpath, exist_ok=True)
    shards = {
        update_weight_map_key(shard_file, offset, max_num_shard): shard
        for shard_file, shard in shards.items()
    }

    total_size = sum([index["metadata"]["total_size"] for index in all_index])
    merged_weight_map = {
        k: update_weight_map_key(v, shard_offset[this_rank], max_num_shard)
        for this_rank, index in enumerate(all_index)
        for k, v in index["weight_map"].items()
    }

    merged_index = dict(
        weight_map=merged_weight_map, metadata=dict(total_size=total_size)
    )
    return shards, merged_index


def maybe_cast(ten, k):
    if "correction_bias" in k or "mlp.gate" in k:
        return ten
    return (
        paddle.Tensor(ten, zero_copy=True, place=paddle.CPUPlace())
        .astype("bfloat16")
        .numpy()
    )


def cast_torch(ten, k):
    import torch

    ten = torch.from_numpy(ten)
    if k.endswith("weight") and ten.ndim == 2 and "embed_tokens" not in k:
        ten = ten.T.contiguous()
    if "correction_bias" in k or "mlp.gate" in k:
        return ten
    return ten.bfloat16()


def convert_to_vllm_state_dict(sd):
    return {
        k.replace("ernie", "model") if k.startswith("ernie") else k: v
        for k, v in sd.items()
    }


def safe_save_tensor(
    shards, merged_index, save_meta, outpath, cast_bf16=False, use_torch=False
):
    save_index_file = os.path.join(outpath, SAFE_WEIGHTS_INDEX_NAME)
    if save_meta:
        if use_torch:
            merged_index["weight_map"] = convert_to_vllm_state_dict(
                merged_index["weight_map"]
            )
        with open(save_index_file, "w", encoding="utf-8") as f:
            content = json.dumps(merged_index, indent=2) + "\n"
            f.write(content)

    for shard_file, shard in shards.items():
        save_file = os.path.join(outpath, shard_file)
        print(f"Saving {save_file}")
        if use_torch:
            shard = {k: cast_torch(v, k) for k, v in shard.items()}
            shard = convert_to_vllm_state_dict(shard)
            from safetensors.torch import save_file as safe_save_file_torch

            safe_save_file_torch(shard, save_file)
        elif cast_bf16:
            shard = {k: maybe_cast(v, k) for k, v in shard.items()}
            safe_save_file(shard, save_file, metadata={"format": "np"})


if __name__ == "__main__":
    from collections import OrderedDict

    with open(f"debug-save.{rank}", "rb") as of:
        state_dict = pickle.load(of)
        state_dict = {k: v for k, v in state_dict.items()}
        print(f"len={len(state_dict)}")
    state_dict = OrderedDict(sorted(state_dict.items()))
    shards, merged_index = shard_state_dict(state_dict, rank, size)
    safe_save_tensor(shards, merged_index, rank == 0, "testout")
