# -*- coding: utf-8 -*-
# !/usr/bin/env python3
"""
@author: kebo
@contact: kebo01@baidu.com

@version: 1.0
@file: weight_helper.py
@time: 2023/10/13 14:15:42
@Copyright (c) 2023 Baidu.com, Inc. All Rights Reserved

这一行开始写关于本文件的说明与解释


"""
import re
import itertools
from typing import List, Dict, Union
import os
import argparse
import numpy as np
from tqdm import tqdm
from functools import partial

tqdm = partial(tqdm, leave=True, dynamic_ncols=False)


def concat(ls, axis=0):
    if isinstance(ls[0], np.ndarray):
        return np.concatenate(ls, axis)
    return paddle.concat(ls, axis)


def stack(ls, axis=0):
    if isinstance(ls[0], np.ndarray):
        return np.stack(ls, axis)
    return paddle.stack(ls, axis)


def split(ten, sizes, axis=0):
    if isinstance(ten, np.ndarray):
        indices = np.cumsum(sizes)[:-1]
        return np.split(ten, indices, axis)
    return paddle.split(ten, sizes, axis)


def mean(ten, axis=0):
    if isinstance(ten, np.ndarray):
        return np.mean(ten, axis)
    return paddle.mean(ten, axis)


def chunk(ten, size, axis=0):
    if isinstance(ten, np.ndarray):
        return np.split(ten, size, axis)
    return paddle.chunk(ten, size, axis)


class WeightHelper:
    """Weight Helper"""

    def __init__(
        self,
        model_dir: str,
        output_dir: str,
        vit_no_mp: bool = True,
        pp_degree: int = 1,
        mp_degree: int = 1,
        num_key_value_heads: int = None,
        num_attention_heads: int = None,
        moe_num_experts: int = 0,
        moe_group: str = "dp",
        moe_degree: int = 1,
        out_moe_degree: int = 1,
        out_pp_degree: int = 1,
        out_mp_degree: int = 1,
        tie_weight: bool = False,
        expert_id_local_to_global: bool = False,
    ) -> None:
        """init

        Args:
            model_dir (str): _description_
            output_dir (str): _description_
            pp_degree (int, optional): _description_. Defaults to 1.
            mp_degree (int, optional): _description_. Defaults to 1.
            moe_num_experts (int, optional): _description_. Defaults to 0.
            moe_degree (int, optional): _description_. Defaults to 1.
        """

        self.model_dir = model_dir
        self.output_dir = output_dir

        self.pp_degree = pp_degree
        self.mp_degree = mp_degree
        self.moe_degree = moe_degree
        self.vit_no_mp = vit_no_mp
        self.moe_group = moe_group
        self.num_experts = moe_num_experts
        self.expert_id_local_to_global = expert_id_local_to_global
        if isinstance(moe_num_experts, (list, tuple)):
            moe_num_experts = sum(moe_num_experts)

        if moe_degree:
            self.experts_per_device = moe_num_experts // moe_degree
            if moe_group == "mpdp":
                self.experts_per_device = self.experts_per_device // self.mp_degree
        else:
            self.experts_per_device = 0
        self.out_pp_degree = out_pp_degree
        self.out_mp_degree = out_mp_degree
        self.out_moe_degree = out_moe_degree

        self.pp_pattern = re.compile(r".*pp(\d+)")
        self.mp_pattern = re.compile(r".*tp(\d+)")
        self.moe_pattern = re.compile(r".*moe(\d+)")
        self.num_key_value_heads = num_key_value_heads
        self.num_attention_heads = num_attention_heads
        self.is_gqa = (
            num_attention_heads is not None
            and num_key_value_heads != num_attention_heads
        )
        self.tie_weight = tie_weight

        self.column_ln = [
            r"self_attn\.qkv_proj",
            r"self_attn\.q_proj",
            r"self_attn\.k_proj",
            r"self_attn\.v_proj",
            r"mlp\.gate_proj",
            r"mlp\.up_proj",
            r"mlp\.up_gate_proj",
            r"mlp\.experts\.\d+\.up_proj",
            r"mlp\.experts\.\d+\.gate_proj",
            r"mlp\.experts\.\d+\.up_gate_proj",
            r"mlp.shared_experts.up_gate_proj",
        ]

        self.fuse_column_ln = [
            r"mlp\.up_gate_proj",
            r"mlp.shared_experts.up_gate_proj",
            r"mlp\.experts\.\d+\.up_gate_proj",
        ]
        self.row_ln = [
            r"embed_tokens",
            r"self_attn\.o_proj\.weight",
            r"mlp\.down_proj\.weight",
            r"mlp.shared_experts.down_proj",
            r"mlp\.experts\.\d+\.down_proj\.weight",
            r"spatial_linear\.0\.weight",
        ]
        if self.tie_weight:
            self.row_ln.append(r"lm_head")
        else:
            self.column_ln.append(r"lm_head")

    def process(self):
        saved = False
        state_dict = self.load_state()
        if self.moe_degree != self.out_moe_degree:
            state_dict = self.reshard_moe_state(state_dict)
        if self.pp_degree != self.out_pp_degree:
            state_dict = self.reshard_pp_state(state_dict)
        if self.mp_degree != self.out_mp_degree:
            saved = True
            state_dict = self.reshard_mp_state(state_dict, should_save=True)
        if not saved:
            self.save_model(state_dict)

    def save_model(self, state_dict):
        """save model

        Args:
            state_dict (_type_): _description_
        """
        # for rank_key in ['pp_rank', 'mp_rank']:
        #     if list(set([i[rank_key] for i in state_dict])) == [0]:
        #         for i in state_dict:
        #             i.pop(rank_key)

        for item in state_dict:
            item["path"] = "model_state."
            prefix = []

            if item.get("mp_rank") is not None and self.out_mp_degree > 1:
                prefix.append(f"tp{item['mp_rank']:02}")
            if item.get("pp_rank") is not None and self.out_pp_degree > 1:
                prefix.append(f"pp{item['pp_rank']:02}")
            if item.get("moe_rank") is not None and self.out_moe_degree > 1:
                prefix.append(f"moe{item['moe_rank']:02}")
            if prefix:
                item["path"] += "_".join(prefix) + ".pdparams"
            else:
                item["path"] += "pdparams"
            print(f"Save model {item['path']}")
            paddle.save(
                item["state_dict"],
                os.path.join(self.output_dir, item["path"]),
                protocol=4,
            )

            print(f"Save model {item['path']} done !")

    def reorder_multimodal_experts(self, state_dict):
        new_sd = {}
        old_key = []
        # only work for mm
        assert isinstance(self.num_experts, (tuple, list)), self.num_experts
        lm_expert_per_rank = self.num_experts[0] // self.moe_degree
        mm_expert_per_rank = self.num_experts[1] // self.moe_degree
        num_experts = self.num_experts[0]
        order = np.arange(sum(self.num_experts))
        lm_order, mm_order = np.split(order, 2)
        interleave_order = np.concatenate(
            [
                lm_order.reshape([self.moe_degree, -1]),
                mm_order.reshape([self.moe_degree, -1]),
            ],
            -1,
        ).reshape([-1])
        for k, tensor in state_dict.items():
            newk = k
            if "mlp.experts" in k:
                expert_id = int(re.search(r"mlp\.experts\.(\d+)", k).group(1))
                real_id = interleave_order[expert_id]
                print(
                    f"reorder: {expert_id} --> {real_id}, moe_degree:{self.moe_degree}"
                )
                newk = k.replace(f"mlp.experts.{expert_id}", f"mlp.experts.{real_id}")
            # if "ernie.resampler_model" in k:
            #     newk = k.replace("ernie.resampler_model", "resampler_model")

            if newk != k:
                print(f"reorder epxerts: {k} -> {newk}")
                old_key.append(k)
                new_sd[newk] = tensor
        for k in old_key:
            state_dict.pop(k)
        state_dict.update(new_sd)
        return state_dict

    def check_layer_is_column(self, layer):
        """check layer is column

        Args:
            layer (_type_): _description_

        Returns:
            _type_: _description_
        """
        for k in self.column_ln:
            if re.search(k, layer):
                return -1
        for k in self.row_ln:
            if re.search(k, layer):
                return 0
        return None

    def check_fuse_gate_up(self, layer):
        """check fuse gate up

        Args:
            layer (_type_): _description_

        Returns:
            _type_: _description_
        """
        for k in self.fuse_column_ln:
            if re.search(k, layer):
                return True
        return False

    def check_fuse_qkv(self, k):
        return k.endswith("qkv_proj.weight")

    def load_state(self, pattern="model_state"):
        """load model state

        Args:
            pattern (str, optional): _description_. Defaults to "model_state".

        Returns:
            _type_: _description_
        """
        state_dict = []
        model_files = [
            p for p in os.listdir(self.model_dir) if re.search(rf"{pattern}", p)
        ]

        if not model_files:
            for subdir in os.listdir(self.model_dir):
                subdir_name = os.path.join(self.model_dir, subdir)
                model_files.extend(
                    [
                        os.path.join(subdir_name, p)
                        for p in os.listdir(subdir_name)
                        if re.search(rf"{pattern}", p)
                    ]
                )

        print(f"model_file list- {model_files}")

        for file in tqdm(model_files, desc="load model state"):
            path = os.path.join(self.model_dir, file)

            print(f"-- load model from {path}")

            pp_rank_obj = self.pp_pattern.match(path)
            mp_rank_obj = self.mp_pattern.match(path)
            moe_rank_obj = self.moe_pattern.match(path)

            state_dict.append(
                {
                    "path": path,
                    "state_dict": paddle.load(path),
                    # "state_dict": {},
                    "pp_rank": int(pp_rank_obj.group(1)) if pp_rank_obj else 0,
                    "mp_rank": int(mp_rank_obj.group(1)) if mp_rank_obj else 0,
                    "moe_rank": int(moe_rank_obj.group(1)) if moe_rank_obj else 0,
                }
            )
        return state_dict

    def reshard_moe_state(self, state_dict: list):
        """reshard moe state

        Args:
            state_dict (list): _description_
            group_size_out (_type_): _description_

        Returns:
            _type_: _description_

        Yields:
            _type_: _description_
        """
        res = []
        group_size_out = self.out_moe_degree
        # assert group_size_out == 1, "当前仅支持moe 多合1"

        def make_group(weight_list):
            pp_ranks = sorted(list(set(i["pp_rank"] for i in weight_list)))
            mp_ranks = sorted(list(set(i["mp_rank"] for i in weight_list)))
            for ipp in pp_ranks:
                for imp in mp_ranks:
                    yield [
                        s
                        for s in weight_list
                        if s["pp_rank"] == ipp and s["mp_rank"] == imp
                    ]
                    # yield [s for s in weight_list if s['pp_rank'] == ipp]

        for state_group in tqdm(make_group(state_dict), desc="merge moe weights"):

            state_group.sort(key=lambda x: x["moe_rank"])
            # __import__("pdb").set_trace()
            assert len(state_group) % group_size_out == 0

            for imoe, part_group in enumerate(
                [
                    state_group[i : i + len(state_group) // group_size_out]
                    for i in range(
                        0, len(state_group), len(state_group) // group_size_out
                    )
                ]
            ):
                new_sd_list = []
                for idx, state in enumerate(part_group):
                    # print(f"MOE-GROUP-{state['moe_rank']}")
                    new_sd = {}
                    for k, v in state["state_dict"].items():
                        if idx > 0:
                            re_obj = re.search(r"experts.(\d+)", k)
                            if re_obj:
                                # print(k)
                                k = k.replace(
                                    re_obj.group(0),
                                    f"experts.{idx * self.experts_per_device + int(re_obj.group(1))}",
                                )
                                print(f"reshard moe ===> {k}")
                        new_sd[k] = v
                    state["state_dict"] = new_sd
                    new_sd_list.append(state)

                if len({s["mp_rank"] for s in new_sd_list}) == 1:
                    merged_sd = new_sd_list[0]
                    for s in new_sd_list[1:]:
                        merged_sd["state_dict"].update(s.pop("state_dict"))
                    res.append(merged_sd)
                else:
                    res.extend(new_sd_list)
        return res

    def merge_moe_state(
        self,
        state_dict: List[Dict[str, Union[int, Dict[str, np.ndarray]]]],
        convert_local_expert_id_to_global: bool = False,
    ) -> List[Dict[str, Union[int, Dict[str, np.ndarray]]]]:
        pattern = re.compile(r"experts\.(\d+)")

        def _update_expert_id(sd_group):
            moe_id = sd_group["moe_rank"]
            new_sd = {
                pattern.sub(
                    lambda m: f"experts.{int(m.group(1)) + moe_id * self.experts_per_device}",
                    k,
                ): v
                for k, v in sd_group["state_dict"].items()
            }
            sd_group["state_dict"] = new_sd
            return sd_group

        # dpmoe 下，model-meta.json 只输出 dp0 的，导致 optimizer 的 expert 编号依旧不完成（只包含 dp0）
        if not self.expert_id_local_to_global:
            state_dict = [_update_expert_id(sd_group) for sd_group in state_dict]

        def keyfn(i):
            return (i["mp_rank"], i["pp_rank"])

        ret = []
        for (mp_rank, pp_rank), state_dict_per_rank in itertools.groupby(
            sorted(state_dict, key=keyfn), key=keyfn
        ):
            out_sd_group = dict(mp_rank=mp_rank, pp_rank=pp_rank, moe_rank=0)
            new_sd = {
                k: v for sd in state_dict_per_rank for k, v in sd["state_dict"].items()
            }
            out_sd_group["state_dict"] = new_sd
            # print(f'merged sd: {out_sd_group}, {new_sd.keys()}')
            ret.append(out_sd_group)
        return ret

    def reshard_pp_state(self, state_dict: list):
        """reshard pp weights

        Args:
            state_dict (list): _description_
            group_size_out (int): _description_

        Returns:
            _type_: _description_
        """
        group_size_out = self.out_pp_degree
        assert group_size_out == 1, "当前仅支持pp全合并"
        # assert "moe_rank" not in state_dict[0], "当前仅支持，合并pp之前需要先做moe合并"
        res = []

        def make_group(weight_list):
            moe_ranks = sorted(list(set(i["moe_rank"] for i in weight_list)))
            mp_ranks = sorted(list(set(i["mp_rank"] for i in weight_list)))
            # __import__("pdb").set_trace()

            for imoe in moe_ranks:
                for imp in mp_ranks:
                    yield [
                        s
                        for s in weight_list
                        if s["moe_rank"] == imoe and s["mp_rank"] == imp
                    ]

        for state_group in tqdm(make_group(state_dict), desc="merge pp weights"):
            state_group.sort(key=lambda x: x["pp_rank"])
            item = {k: v for k, v in state_group[0].items() if "rank" in k}
            new_sd = {}
            for state in state_group:
                new_sd.update(state["state_dict"])
            item["state_dict"] = new_sd
            res.append(item)
        return res

    def reshard_mp_state(self, state_dict: list, should_save: bool = False):
        """reshard mp model weights

        Args:
            state_dict (list): _description_
            group_size_out (int): _description_
            should_save (bool, optional): _description_. Defaults to False.

        Raises:
            ValueError: _description_

        Returns:
            _type_: _description_
        """
        group_size_out = self.out_mp_degree
        # __import__("pdb").set_trace()

        group_size = len(set([i["mp_rank"] for i in state_dict]))
        assert group_size == self.mp_degree

        def make_group(weight_list):
            moe_ranks = sorted(list(set(i["moe_rank"] for i in weight_list)))
            pp_ranks = sorted(list(set(i["pp_rank"] for i in weight_list)))
            # __import__("pdb").set_trace()

            for imoe in moe_ranks:
                for ipp in pp_ranks:
                    yield [
                        s
                        for s in weight_list
                        if s["moe_rank"] == imoe and s["pp_rank"] == ipp
                    ]

        res = []
        if group_size_out < self.mp_degree:
            assert group_size_out == 1, "当前仅支持mp全合并"
            for mp_state_group in tqdm(make_group(state_dict), desc="merge mp state"):
                mp_state_group.sort(key=lambda x: x["mp_rank"])
                item = {k: v for k, v in mp_state_group[0].items() if "rank" in k}
                new_sd = {}
                all_keys = {k for m in mp_state_group for k in m["state_dict"]}
                for k in tqdm(all_keys):
                    v_list = [
                        m["state_dict"][k]
                        for m in mp_state_group
                        if k in m["state_dict"]
                    ]
                    axis = self.check_layer_is_column(k)
                    re_obj = re.search(r"experts.(\d+)", k)
                    assert v_list, k
                    if len(v_list) == 1:
                        new_sd[k] = v_list[0]
                    elif (
                        re_obj
                        and self.moe_group == "mpdp"
                        and self.experts_per_device > 0
                    ):
                        # mp expert 合并
                        _dp_degree = int(re_obj.group(1)) // self.experts_per_device
                        _mp_offset = int(re_obj.group(1)) % self.experts_per_device
                        _mp_degree = len(v_list)
                        print(f"merge mpdp expert - {k}")
                        for _v_idx, _v in enumerate(v_list):
                            # 2n + 1
                            if re_obj:
                                _k = k.replace(
                                    re_obj.group(0),
                                    f"experts.{_dp_degree * _mp_degree * self.experts_per_device + _v_idx * self.experts_per_device + _mp_offset}",
                                )
                                print(f"===> {_k}")
                                new_sd[_k] = _v

                    elif axis is None:
                        # mp 间全参数 比如moe gate
                        new_sd[k] = v_list[0]
                    elif "vision_model.transformer" in k and self.vit_no_mp:
                        print(f"vit no mp - {k}")
                        new_sd[k] = v_list[0]
                    elif self.check_fuse_gate_up(k):
                        # fuse gate/up 参数 比如fuse q、k、v 先分别进行qkv切开 再单独合并q、k、v 再拼接
                        tmp_v = [chunk(v, 2, axis=axis) for v in v_list]
                        tmp_v = concat(
                            [
                                concat([i[0] for i in tmp_v], axis=axis),
                                concat([i[1] for i in tmp_v], axis=axis),
                            ],
                            axis=axis,
                        )
                        new_sd[k] = tmp_v
                    elif self.is_gqa and "qkv" in k:
                        print(f"gqa-{k}")
                        _q, _k, _v = [], [], []
                        for _qkv in v_list:
                            pi = _qkv.shape[axis] // (
                                self.num_attention_heads + self.num_key_value_heads * 2
                            )
                            piece_q, piece_k, piece_v = split(
                                _qkv,
                                [
                                    self.num_attention_heads * pi,
                                    self.num_key_value_heads * pi,
                                    self.num_key_value_heads * pi,
                                ],
                                axis=axis,
                            )
                            _q.append(piece_q)
                            _k.append(piece_k)
                            _v.append(piece_v)
                        new_sd[k] = concat(sum([_q, _k, _v], []), axis=axis)
                    else:
                        new_sd[k] = concat(v_list, axis=axis)
                    print(
                        f"merging: {k}, #={[v.shape for v in v_list]}, axis={axis} => {new_sd[k].shape}"
                    )

                item["state_dict"] = new_sd
                item["mp_rank"] = 0
                if should_save:
                    self.save_model([item])
                else:
                    res.append(item)

        else:
            assert (
                self.experts_per_device == 0 or self.moe_group != "mpdp"
            ), "当前仅支持dp"
            for pp_state_group in tqdm(make_group(state_dict), desc="split mp state"):

                for i in range(group_size):
                    state_group = [
                        state for state in pp_state_group if state["mp_rank"] == i
                    ]

                    state_group.sort(key=lambda x: x["mp_rank"])
                    size_out_per_group = group_size_out // group_size
                    for j in range(size_out_per_group):

                        item = {k: v for k, v in state_group[0].items() if "rank" in k}

                        new_sd = {}

                        for k in tqdm(state_group[0]["state_dict"]):
                            # 非moe0 不需要experts之外的参数
                            # if item.get("moe_rank") != 0 and ("experts" not in k):
                            #     continue
                            axis = self.check_layer_is_column(k)
                            if axis is None:
                                # if axis is None or "mlp." in k:
                                # print(f"share-weight-{k}")
                                new_sd[k] = state_group[0]["state_dict"][k]
                            elif self.check_fuse_gate_up(k):
                                # gate\up 一拆2
                                pieces = chunk(
                                    state_group[0]["state_dict"][k],
                                    size_out_per_group * 2,
                                    axis=axis,
                                )
                                new_sd[k] = concat(
                                    [pieces[j], pieces[size_out_per_group + j]],
                                    axis=axis,
                                )
                            elif self.is_gqa and "qkv" in k:
                                print(f"gqa-{k}")
                                # pieces = state_group[0]['state_dict'][k].chunk(self.num_attention_heads + self.num_key_value_heads, axis=axis)
                                pi = state_group[0]["state_dict"][k].shape[axis] // (
                                    self.num_attention_heads
                                    + self.num_key_value_heads * 2
                                )
                                pieces = split(
                                    state_group[0]["state_dict"][k],
                                    [
                                        self.num_attention_heads * pi,
                                        self.num_key_value_heads * pi,
                                        self.num_key_value_heads * pi,
                                    ],
                                    axis=axis,
                                )
                                q, _k, v = pieces[0], pieces[1], pieces[2]
                                new_sd[k] = concat(
                                    [
                                        chunk(q, size_out_per_group, axis=axis)[j],
                                        chunk(_k, size_out_per_group, axis=axis)[j],
                                        chunk(v, size_out_per_group, axis=axis)[j],
                                    ],
                                    axis=axis,
                                )
                                print(new_sd[k].shape)
                            else:
                                # print(f"chunk-{k}")
                                new_sd[k] = chunk(
                                    state_group[0]["state_dict"][k],
                                    size_out_per_group,
                                    axis=axis,
                                )[j]
                                # print(f"chunk-{k}-{state_group[0]['state_dict'][k].shape}-[{new_sd[k].shape}]")

                        item["state_dict"] = new_sd
                        item["mp_rank"] = i * size_out_per_group + j
                        if should_save:
                            self.save_model([item])
                        else:
                            res.append(item)
        return res

    def unfuse_weights(self, state_dict):
        to_remove = []
        to_update = {}
        for k, ten in state_dict.items():
            if self.check_fuse_gate_up(k):
                gate, up = split(ten, [ten.shape[-1] // 2, ten.shape[-1] // 2], -1)
                to_remove.append(k)
                to_update[k.replace("up_gate_proj", "up_proj")] = up
                to_update[k.replace("up_gate_proj", "gate_proj")] = gate
            elif self.check_fuse_qkv(k):
                pi = ten.shape[-1] // (
                    self.num_attention_heads + self.num_key_value_heads * 2
                )
                piece_q, piece_k, piece_v = split(
                    ten,
                    [
                        self.num_attention_heads * pi,
                        self.num_key_value_heads * pi,
                        self.num_key_value_heads * pi,
                    ],
                    -1,
                )
                to_remove.append(k)
                to_update[k.replace("qkv_proj", "q_proj")] = piece_q
                to_update[k.replace("qkv_proj", "k_proj")] = piece_k
                to_update[k.replace("qkv_proj", "v_proj")] = piece_v

        for k in to_remove:
            state_dict.pop(k)

        for k, v in to_update.items():
            print("unfused weight:", k, v.shape)

        state_dict.update(to_update)
        return state_dict

    @staticmethod
    def make_gqa(state_dict, kv_heads: int = 1, num_heads=4):
        """make gqa model"""
        # 1. filter kv proj
        # 2. avg pool kv
        for key in state_dict:
            # 这里只处理fuse_qkv
            if "self_attn.qkv_proj" in key:
                ori_dtype = state_dict[key].dtype
                pieces = chunk(state_dict[key].cast("float32"), num_heads * 3, axis=-1)
                q = pieces[0 : len(pieces) : 3]  # 每个head的前1/3
                k = pieces[1 : len(pieces) : 3]  # 每个head的前2/3
                v = pieces[2 : len(pieces) : 3]

                q = concat(q, axis=-1).cast(ori_dtype)

                group = num_heads // kv_heads
                k_list = []
                v_list = []
                for i in range(kv_heads):
                    k_list.append(mean(stack(k[i * group : (i + 1) * group]), axis=0))
                    v_list.append(mean(stack(v[i * group : (i + 1) * group]), axis=0))
                # __import__("pdb").set_trace()

                k = concat(k_list, axis=-1).cast(ori_dtype)
                v = concat(v_list, axis=-1).cast(ori_dtype)

                mix = concat([q, k, v], axis=-1)
                # __import__("pdb").set_trace()
                state_dict[key] = mix
        return state_dict

    @staticmethod
    def convertgqa2mha(self, sd):
        for key in list(sd.keys()):
            if "qkv_proj" in key:
                if "weight" in key:
                    d0 = sd[key].shape[0]
                    _v = sd[key].reshape([d0, -1, 128])
                else:
                    _v = sd[key].reshape([-1, 128])
                q, k, v = split(_v, [32, 8, 8], axis=-2)
                k = k.cast("float32").repeat_interleave(4, axis=-2).cast("bfloat16")
                v = v.cast("float32").repeat_interleave(4, axis=-2).cast("bfloat16")
                q_pieces = chunk(q, 32, axis=-2)
                k_pieces = chunk(k, 32, axis=-2)
                v_pieces = chunk(v, 32, axis=-2)
                out = []
                for i in range(len(q_pieces)):
                    out.extend([q_pieces[i], k_pieces[i], v_pieces[i]])
                if "weight" in key:
                    sd[key] = concat(out, axis=-2).reshape([d0, -1])
                else:
                    sd[key] = concat(out, axis=-2).reshape([-1])

        return sd


if __name__ == "__main__":
    import paddle
    import paddle.nn.functional as F

    paddle.set_device("CPU")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-i", "--model_dir", help="输入模型目录", required=True, type=str
    )
    parser.add_argument(
        "-o", "--output_dir", help="输出模型目录", required=True, type=str
    )
    parser.add_argument(
        "--input_mp_degree", help="输入模型mp切分数", default=1, type=int
    )
    parser.add_argument(
        "--input_pp_degree", help="输入模型pp切分数", default=1, type=int
    )
    parser.add_argument(
        "--input_moe_degree",
        help="输入模型moe切分数，非moe模型给0",
        default=0,
        type=int,
    )

    parser.add_argument("--moe_group", help="moe group", default="dp", type=str)
    parser.add_argument(
        "--num_experts", help="moe experts 数量，非moe模型给0", default=0, type=int
    )
    parser.add_argument("--out_mp_degree", help="输出mp切分数量", default=1, type=int)
    parser.add_argument("--out_pp_degree", help="输出pp切分数量", default=1, type=int)
    parser.add_argument(
        "--out_moe_degree", help="输出moe切分数量，非moe模型给0", default=0, type=int
    )
    parser.add_argument(
        "--num_key_value_heads", help="num_key_value_heads", default=None, type=int
    )
    parser.add_argument(
        "--num_attention_heads", help="num_attention_heads", default=None, type=int
    )
    parser.add_argument(
        "--vit_no_mp", help="vision_model_no_mp", default=False, type=bool
    )

    args = parser.parse_args()
    helper = WeightHelper(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        mp_degree=args.input_mp_degree,
        pp_degree=args.input_pp_degree,
        moe_degree=args.input_moe_degree,
        moe_num_experts=args.num_experts,
        out_mp_degree=args.out_mp_degree,
        out_pp_degree=args.out_pp_degree,
        out_moe_degree=args.out_moe_degree,
        num_key_value_heads=args.num_key_value_heads,
        num_attention_heads=args.num_attention_heads,
        vit_no_mp=args.vit_no_mp,
        moe_group=args.moe_group,
    )
    helper.process()
