# -*- coding: utf-8 -*-
# !/usr/bin/env python3
"""
@version: 1.0
@file: supermer.py
@time: 2024/10/23 11:10:23
@Copyright (c) 2024 Baidu.com, Inc. All Rights Reserved

这一行开始写关于本文件的说明与解释


"""
import numpy
import os
import re
import numpy as np
from functools import partial, reduce
import json
import tarfile
import hashlib
from mpi4py import MPI
import pickle
from time import time
import multiprocessing
from typing import Dict
from collections import defaultdict, OrderedDict
from itertools import groupby
import argparse

# import numpy as np

# from safetensors.numpy import save_file as safe_save_file
import h5py
import weight_helper
import paddle
paddle.set_device('cpu')
import safe_ten_helper

# 初始化 MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

tp_pat = re.compile(r".*tp(\d+).*")
pp_pat = re.compile(r".*pp(\d+).*")
sd_pat = re.compile(r".*shard(\d+).*")
moe_pat = re.compile(r".*moe(\d+).*")
expert_pat = re.compile(r"(.*mlp\.experts)\.(\d+)\.(.*)")
filename_pat = re.compile(r".*moe(\d+).*")


def maybe_cast_32(ten):
    if ten.dtype != np.uint16:
        return ten
    return (
        paddle.Tensor(ten, zero_copy=True, place=paddle.CPUPlace())
        .astype("float32")
        .numpy()
    )


pat_expert = re.compile(r".*\.experts\.(\d+).*")


def get_pname_to_sname_mapping(mapping, dp_moe_rank, dp_moe_degree):
    if dp_moe_rank is None:
        return {v: k for k, v in mapping.items()}
    return {
        v: k
        for k, v in mapping.items()
        if not pat_expert.match(k)
        or (int(pat_expert.match(k).group(1)) % 64) // (64//dp_moe_degree) == dp_moe_rank # TODO: Fix HardCode 64!!
    }


def load_all_ckpt(path, is_ema, dp_moe_degree, no_shard):
    """
    load_all_ckpt
    """
    ret = defaultdict(dict)

    if not no_shard:
        with open(os.path.join(path, "model_meta.json"), "r") as inf:
            meta = json.loads(inf.read())
        meta_list = [v["param_meta"] for k, v in meta["sharding_metas"].items()]
        merged_meta = {}
        for m in meta_list:
            merged_meta.update(m)

    for p in os.listdir(path):
        if is_ema:
            if "ema" not in p:
                continue
        else:
            if "ema" in p:
                continue

        if not (p.endswith("pdopt") or p.endswith("pdparams")):
            continue
        if p.endswith("scheduler.pdparams"):
            continue
        # if p.endswith('pdopt'): # hack
        #     continue
        print(f"[INFO] loading:{p}")
        tmat = tp_pat.match(p)
        pmat = pp_pat.match(p)
        smat = sd_pat.match(p)
        mmat = moe_pat.match(p)
        tp = tmat and int(tmat.group(1))
        pp = pmat and int(pmat.group(1))
        sd = smat and int(smat.group(1))
        moe = mmat and int(mmat.group(1))
        with open(os.path.join(path, p), "rb") as inf:
            if p.endswith("pdopt"):
                if no_shard:
                    print('skip optmizer, when `--no-shard`')
                    continue
                loaded_state_dict = pickle.load(inf)
                loaded_state_dict.pop("StructuredToParameterName@@", None)
                state_dict = loaded_state_dict.pop("master_weights")
                if is_ema:
                    state_dict.update(loaded_state_dict)
                mapping = meta["sharding_metas"][f"tp{tp or 0:02d}_pp{pp or 0:02d}"][
                    "structure_name_mapping"
                ]
                mapping = get_pname_to_sname_mapping(mapping, moe, dp_moe_degree)
                state_dict = {mapping[k]: v for k, (_, v) in state_dict.items()}
            else:
                state_dict = pickle.load(inf)
                state_dict.pop("StructuredToParameterName@@")
            state_dict = {
                k: maybe_cast_32(v)
                for k, v in state_dict.items()
                if not k.startswith("vision") or pp == 0
            }
        ret[(pp, sd, tp, moe)].update(state_dict)

    if no_shard:
        merged_meta = {k: (v.shape,) for sd in ret.values() for k, v in sd.items() for sd in ret.values()}
        all_merged_meta = COMM.allgather(merged_meta)
        merged_meta = reduce(lambda x, y: dict(x, **y), all_merged_meta)
    return ret, merged_meta


# 进程 0 发送数据，进程 1 接收数据
def load_one_tar(tarname, fname, meta):
    """load_one_tar"""
    start_time = time()
    print(f"loading {fname}")
    tmat = tp_pat.match(fname)
    pmat = pp_pat.match(fname)
    smat = sd_pat.match(fname)
    mmat = moe_pat.match(fname)
    tp = tmat and int(tmat.group(1))
    pp = pmat and int(pmat.group(1))
    sd = smat and int(smat.group(1))
    moe = mmat and int(mmat.group(1))
    with tarfile.open(tarname) as tf:
        with tf.extractfile(fname) as inf:
            if fname.endswith("pdopt"):
                state_dict = pickle.load(inf)["master_weights"]
                mapping = meta["sharding_metas"][f"tp{tp or 0:02d}_pp{pp or 0:02d}"][
                    "structure_name_mapping"
                ]
                mapping = {v: k for k, v in mapping.items()}
                state_dict = {mapping[k]: v for k, (_, v) in state_dict.items()}
            else:
                state_dict = pickle.load(inf)
                state_dict.pop("StructuredToParameterName@@")

    print(f"loading: {fname}, used: {time()-start_time:.3f} sec")
    return pp, sd, tp, moe, state_dict


def find_loadable(path):
    """find_loadable"""
    to_load = []

    with tarfile.open(path) as tf:
        meta_name = [
            mem.name for mem in tf.getmembers() if mem.name.endswith("model_meta.json")
        ][0]
        with tf.extractfile(meta_name) as inf:
            meta = json.load(inf)
        meta_list = [v["param_meta"] for k, v in meta["sharding_metas"].items()]
        merged_meta = {}
        for m in meta_list:
            merged_meta.update(m)
        for mem in tf.getmembers():
            if mem.isdir():
                continue
            if not (mem.name.endswith("pdopt") or mem.name.endswith("pdparams")):
                continue
            if mem.name.endswith("scheduler.pdparams"):
                continue

            to_load.append((path, mem.name))

    return meta, merged_meta, to_load


def parallel_load(meta, to_loads):
    """load parallel"""
    print(f"[INFO] parallel open {sum([len(to_load) for to_load in to_loads])} files")
    start_time = time()
    with multiprocessing.Pool(processes=128) as pool:
        retuls = pool.starmap(
            load_one_tar, [(p, m, meta) for to_load in to_loads for p, m in to_load]
        )
    ret = defaultdict(dict)
    for pp, sd, tp, moe, state_dict in retuls:
        ret[(pp, sd, tp, moe)].update(state_dict)
    print(f"[INFO] parallel load complete in {time()-start_time:.3f} sec")
    return ret


# done
def get_layer_num(key):
    """return layer id of key"""
    pat = re.compile(r"ernie\.layers\.(\d+)\..*")
    match = pat.match(key)
    if not match:
        return 0
    return int(match.group(1))


def get_rank(key):
    """get_rank"""
    pat = re.compile(r".*rank(\d+)")
    match = pat.match(key)
    assert match is not None, key
    return int(match.group(1))


def myhash(x):
    """myhash"""
    return int(hashlib.sha256(x.encode()).hexdigest(), 16) % 32768


def exchange_mp_group(
    sd_rank_to_state_dict, meta, layer_to_rank: Dict
) -> Dict[str, Dict[str, np.ndarray]]:
    """exhange mp group via MPI"""
    schema = {
        f"{k}_rank{sd_rank:04d}": (v.shape, RANK)
        for sd_rank, state_dict in sd_rank_to_state_dict.items()
        for k, v in state_dict.items()
    }
    all_schema = COMM.allgather(schema)
    merged_schema = {
        k: (shape, r)
        for schema_per_rank in all_schema
        for k, (shape, r) in schema_per_rank.items()
    }
    print(f"#len schema:{len(merged_schema)}")
    requests_send = []
    for sd_rank, state_dict in sd_rank_to_state_dict.items():
        for k, v in state_dict.items():
            k = f"{k}_rank{sd_rank:04d}"
            # shape  = merged_schema[k]
            dst = layer_to_rank[get_layer_num(k)]
            tag = myhash(k)
            print(
                f"send [{RANK}->{dst}],sd={sd_rank},{repr(k)}, shape={v.shape}, tag={tag}"
            )
            assert v.dtype == np.float32, v.dtype
            r = COMM.Isend([v, MPI.FLOAT], dest=dst, tag=tag)
            requests_send.append((r, k))

    # recv
    requests_recv = []
    out = {}
    for k, (vshape, src_rank) in merged_schema.items():
        dst = layer_to_rank[get_layer_num(k)]
        sd_rank = get_rank(k)
        if dst == RANK:
            tag = myhash(k)
            print(
                f"recv [{src_rank}->{RANK}], sd={sd_rank}, {repr(k)}, shape={vshape}, tag={tag}"
            )
            buf = np.empty(vshape, dtype="float32")
            r = COMM.Irecv([buf, MPI.FLOAT], source=src_rank, tag=tag)
            requests_recv.append((r, k))
            out[k] = buf

    for r, k in requests_send:
        print(f"wait send: {k}")
        r.Wait()
    for r, k in requests_recv:
        print(f"wait recv: {k}")
        r.Wait()

    out_merged = defaultdict(list)
    repat = re.compile(r"_rank(\d+)")
    out_sorted = sorted(out.items(), key=lambda i: i[0])
    for k, v in out_sorted:
        newk = repat.sub("", k)
        out_merged[newk].append(v)

    out_reshaped = defaultdict(dict)
    for k, v in out_merged.items():
        v = np.concatenate(v)
        if v.ndim == 1:  # optmizer
            shape, *_ = meta[k]
            shape_prod = np.prod(shape)
            if v[shape_prod:].sum() != 0.0:
                print(
                    "[WARNING] sharding pad 0 assert failed",
                    v.shape,
                    shape,
                    shape_prod,
                    k,
                    v[shape_prod:].sum(),
                )
                for debug, _ in out_sorted:
                    print(f"[WARNING] merge order: {debug}")
            if v[shape_prod:].sum() > 1e-6:
                raise ValueError("sharding pad 0 assert failed")
            assert np.prod(shape) <= len(v), (k, shape, v.shape)
            v = v[:shape_prod].reshape(shape)

        layer_id = get_layer_num(k)
        out_reshaped[layer_id][k] = v

    # print('\n'.join([f'{k}: {v.shape}' for k, v in out_reshaped.items()]))

    return out_reshaped


def load_weight_helper(ckpt_path, dp_moe_degree, mp_degree):
    """
    load weight helper
    """
    config_path = os.path.join(ckpt_path, "config.json")
    with open(config_path, "r") as of:
        config_dict = json.load(of)
    n_kv_heads = config_dict["num_key_value_heads"]
    n_q_heads = config_dict["num_attention_heads"]
    return weight_helper.WeightHelper(
        model_dir=None,
        output_dir=None,
        mp_degree=mp_degree or 1,
        moe_degree=dp_moe_degree or mp_degree,  # if not dp moe, must be mp-moe
        out_mp_degree=1,
        moe_num_experts=config_dict["moe_num_experts"],
        out_moe_degree=1,
        num_key_value_heads=n_kv_heads,
        num_attention_heads=n_q_heads,
        vit_no_mp=True,
        moe_group="mp" if not dp_moe_degree else "dp",
        tie_weight=config_dict.get("tie_word_embeddings", False),
        expert_id_local_to_global=config_dict.get(
            "moe_state_dict_use_global_expert_id", False
        ),
    )


def save(state_dict, tag, outdir):
    """save to dist"""
    print("[INFO] saving...")
    for layer_id, sd in state_dict.items():
        outpath = os.path.join(outdir, f"{tag}.layer.{layer_id}.h5")
        with h5py.File(outpath, "w") as of:
            for k, v in sd.items():
                ds = of.create_dataset(name=k, data=v)
        # safe_save_file(sd, outpath)


def main(
    root,
    output,
    layer,
    mp_degree,
    dp_moe_degree,
    is_ema,
    merge_mp,
    cast_bf16,
    use_torch,
    no_shard,
):
    """main"""
    layers_per_rank = (layer + SIZE + 1) // SIZE
    layer_to_rank = {i: i // layers_per_rank for i in range(layer)}

    local_state_dict, merged_meta = load_all_ckpt(root, is_ema, dp_moe_degree, no_shard)
    # global_step = int(os.environ.get("GLOBAL_STEP"))
    # target_num_trainer = len([l for l in os.listdir(os.path.join(root, f"step_{global_step}")) if l.endswith("tar")])

    # per_rank = (target_num_trainer + SIZE - 1) // SIZE
    # to_loads = []
    # merged_meta = {}
    # meta = None
    # for i, thisrank in enumerate(range(rank * per_rank, (rank + 1) * per_rank)):
    #     print(f"[INFO] find loadable: {i}/{per_rank}, src={root}, #trainer={target_num_trainer}, step={global_step}")
    #     path = f"{root}/step_{global_step}/RANK_{thisrank}_checkpoint-{global_step}.tar"
    #     if not os.path.exists(path):
    #         print(f"skip loading: {path}")
    #         continue
    #     meta, merged, to_load = find_loadable(path)
    #     merged_meta.update(merged)
    #     to_loads.append(to_load)
    # meta_broadcast = comm.allgather(meta)
    # if meta is None:
    #     meta = meta_broadcast[0]
    # assert meta is not None, [m is None for m in meta_broadcast]
    # local_state_dict = parallel_load(meta, to_loads)
    def keyfn(i):
        return -1 if i[0][-1] is None else i[0][-1]

    # keyfn = lambda i: -1 if i[0][-1] is None else i[0][-1]
    mp_range = list(range(mp_degree)) if mp_degree > 0 else [None]
    dp_moe_range = list(range(dp_moe_degree)) if dp_moe_degree > 0 else [None]
    if merge_mp:
        weight_help = load_weight_helper(root, dp_moe_degree, mp_degree)

    all_state_dict = []
    for imoe in dp_moe_range:

        for itp in mp_range:
            mp_group = [
                ((pp, sd, tp, moe), state_dict)
                for (pp, sd, tp, moe), state_dict in local_state_dict.items()
                if tp == itp and moe == imoe
            ]
            print(f"processing tp:{itp}, moe:{imoe}")

            def sharding_order(i):
                return -1 if i[0][1] is None else i[0][1]

            # sharding_order = lambda i: -1 if i[0][1] is None else i[0][1]
            state_dict_per_mp = defaultdict(dict)
            for (pp, sd, tp, moe), state_dict in sorted(
                    mp_group, key=sharding_order
                ):
                state_dict_per_mp[sd or 0].update(state_dict)
            print(f"[INFO] exchanging sd-rank:{state_dict_per_mp.keys()}, tp={itp},moe={imoe}")
            merged_dict = exchange_mp_group(
                state_dict_per_mp, merged_meta, layer_to_rank
            )
            if imoe is None:
                outname = f"mp_{itp}"
            else:
                outname = f"mp_{itp}_moe_{imoe}"
            if not merge_mp:
                # if merge_mp, return safe tensor instead of h5
                save(merged_dict, outname, output)
            else:
                merged_dict = {
                    k: v for ilayer, sd in merged_dict.items() for k, v in sd.items()
                }
                all_state_dict.append(
                    dict(
                        mp_rank=itp or 0,
                        moe_rank=imoe if dp_moe_degree else itp,
                        pp_rank=0,
                        state_dict=merged_dict,
                    )
                )

    if all_state_dict:
        all_state_dict = weight_help.merge_moe_state(all_state_dict)
        (merged_mp_statedict,) = weight_help.reshard_mp_state(all_state_dict)
        merged_mp_statedict = merged_mp_statedict["state_dict"]
        # print(f'merged_mp_statedict', '\n'.join(merged_mp_statedict.keys()))
        # with open(f'debug-save.{rank}','wb') as of:
        #   pickle.dump(merged_mp_statedict, of)
        if isinstance(weight_help.num_experts, (list, tuple)):
            if not weight_help.expert_id_local_to_global:
                merged_mp_statedict = weight_help.reorder_multimodal_experts(
                    merged_mp_statedict
                )
        else:
            merged_mp_statedict = {
                k: v[:1] if "correction" in k else v
                for k, v in merged_mp_statedict.items()
            }
        if use_torch:
            merged_mp_statedict = weight_help.unfuse_weights(merged_mp_statedict)
        merged_mp_statedict = OrderedDict(sorted(merged_mp_statedict.items()))
        shards, merged_index = safe_ten_helper.shard_state_dict(
            merged_mp_statedict, RANK, SIZE
        )
        safe_ten_helper.safe_save_tensor(
            shards,
            merged_index,
            RANK == 0,
            output,
            cast_bf16=cast_bf16,
            use_torch=use_torch,
        )
        # merge DP-moe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supermer weight conversion utility.")
    parser.add_argument("--input", type=str, required=True, help="Input model path")
    parser.add_argument(
        "--output", type=str, required=True, help="Output directory path"
    )
    parser.add_argument(
        "--layer", type=int, required=True, help="Total number of layers"
    )
    parser.add_argument(
        "--mp-degree",
        type=int,
        default=0,
        help="Model parallel degree, if no mp, set to 0",
    )
    parser.add_argument(
        "--dp-moe-degree",
        type=int,
        default=0,
        help="Data parallel MOE degree, if no dp-moe, set to 0",
    )
    parser.add_argument(
        "--ema", action="store_true", help="load ema params instead of optimizer params"
    )
    parser.add_argument("--safe-tensors", action="store_true")
    parser.add_argument("--torch", action="store_true")
    parser.add_argument('--no-shard', action='store_true')

    args = parser.parse_args()
    print(f"[INFO] args: {args}")
    os.makedirs(args.output, exist_ok=True)

    main(
        root=args.input,
        output=args.output,
        layer=args.layer,
        mp_degree=args.mp_degree,
        dp_moe_degree=args.dp_moe_degree,
        is_ema=args.ema,
        merge_mp=args.safe_tensors,
        cast_bf16=args.safe_tensors,
        use_torch=args.torch,
        no_shard=args.no_shard,
    )
