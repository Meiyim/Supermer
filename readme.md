# 🧩 Supermer Weight Converter

Supermer 是一个用于将分布式 Paddle 参数checkpoint (由 `sharding.io` 产出) 转换为分层合并格式的工具，支持：

- 多进程 (MPI) 并行加载与重排
- Model Parallel（MP）与 Mixture of Experts（MoE）结构
- 支持保存为 HDF5 或 safetensors 格式
- 支持 Zero Cost Checkpoint (ZCC) 产出的 EMA 权重。
- 支持权重转为 BF16 类型

---

## 📦 安装依赖 (任何 fleety 镜像中都已经包含了这些依赖)

```bash
pip install numpy paddlepaddle mpi4py h5py
```

## 🚀 使用方法

执行下面代码，启动分布式 ckpt 转换。注意：

1. 即便只有单机，也需要执行 mpirun
2. 运行依赖 `sharding.io` 产出的 meta 信息, 如果训练时 `sharding-degree=1`, 需要从别处拷贝一个`model_meta.json` 文件，放在输入目录中。

```bash
mpirun -np 8 python supermer.py \
  --input /path/to/checkpoint_dir \
  --output /path/to/output_dir \
  --layer 108 \
  --mp 8 \
  --dp_moe 4 \
  --ema \
  --safe-tensors \
  --cast_bf16
```

参数解释：

* `--input`: 指定 erniebot 的输出路径，路径下需要包含一个 `model_meta.json` 以及 `config.json` 文件。
* `--output`: 输出目录（会自动创建）。
* `--layer`: 模型总层数。
* `--mp`: TP。
* `--dp-moe`: MoE 的数据并行度（默认为 0）。
* `--ema`: 加载ZCC 产出的 EMA 权重。
* `--safe-tensors` 将 MP shard 合并为 safetensors（1 是，0 否，默认输出 HDF5）。
* `--cast_bf16` 转出 safetensors的时候必须指定。


📁 输出格式（safetensors）:

每台机会在`--output`中输出如下内容 （只有在rank0 会产出`model.safetensors.index.json`）
```bash
output/
├── model.safetensors.rank0
├── model.safetensors.rank1
├── model.safetensors.index.json
└── ...
```
每台机的输出文件不重复，可以通过 hadoop 或者 bos 将所有结果文件汇聚到一起（参考 `script/supermer/run.sh`）。

## TODO:

* output torch tensor (😄)


## FQA

* pass