# !/usr/bin/env python3
"""
dummy
"""
from safetensors import safe_open
import json
import sys
import os
import glob
import re
import shutil
import numpy as np
from collections import OrderedDict


def inject_vit(st_path, vit_st_path, rank):
    """dummy"""
    rank = int(rank)
    filelist = [os.path.basename(i) for i in glob.glob(f"{st_path}/model*.safetensors")]
    new_file_names = []
    for name in filelist:
        match = re.match(r"model-(\d+)-of-(\d+)\.safetensors", name)

        first_num = int(match.group(1)) + 1
        total_num = int(match.group(2)) + 1
        # 保持原始数字长度格式
        width1 = len(match.group(1))
        width2 = len(match.group(2))
        new_name = f"model-{first_num:0{width1}}-of-{total_num:0{width2}}.safetensors"
        new_file_names.append(new_name)

    for old, new in zip(filelist, new_file_names):
        old_path = os.path.join(st_path, old)
        new_path = os.path.join(st_path, new)
        os.rename(f"{old_path}", f"{new_path}")
        print(f"move {old_path} -> {new_path}")

    if rank == 0:
        vit_new_path = os.path.join(st_path, f"model-{1:0{width1}}-of-{total_num:0{width2}}.safetensors")
        shutil.copy(vit_st_path, vit_new_path)
        index_json = json.load(open(f"{st_path}/model.safetensors.index.json"))
        size = index_json["metadata"]["total_size"]
        weight_map = index_json["weight_map"]
        for k, v in weight_map.items():
            match = re.match(r"model-(\d+)-of-(\d+)\.safetensors", v)

            first_num = int(match.group(1)) + 1
            total_num = int(match.group(2)) + 1
            # 保持原始数字长度格式
            width1 = len(match.group(1))
            width2 = len(match.group(2))
            new_name = f"model-{first_num:0{width1}}-of-{total_num:0{width2}}.safetensors"
            weight_map[k] = new_name

        with safe_open(vit_st_path, framework="np") as sf:
            for k in sf.keys():
                ten = sf.get_tensor(k)
                size += int(np.prod(ten.shape))
                weight_map[k] = f"model-{1:0{width1}}-of-{total_num:0{width2}}.safetensors"
        weight_map = OrderedDict(sorted(weight_map.items()))

        with open(os.path.join(st_path, "model.safetensors.index.json"), "w") as of:
            meta = {"metadata": {"total_size": size}, "weight_map": weight_map}
            json.dump(meta, of, indent=2)


if __name__ == "__main__":
    st_path = sys.argv[1]
    vit_st_path = sys.argv[2]
    rank = int(sys.argv[3])

    inject_vit(st_path, vit_st_path, rank)
