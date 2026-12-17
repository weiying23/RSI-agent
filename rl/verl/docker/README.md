# verl容器环境

## 当前GB10验证环境

- 基础镜像：`nvcr.io/nvidia/vllm:26.10-py3`（本机已有NGC镜像）。
- verl commit：`bb7ae42ac4a935d43973ac60b1470db97e08dc49`。
- 通过挂载`/home/shanhaizhibian/yw/learning`到`/workspace/learning`共享源码、数据和适配层。
- Python环境位于`verl/.venv-gb10`，由`../scripts/bootstrap_gb10_venv.sh`创建。
- verl、独立Megatron-LM和Megatron-Bridge以`.pth`注册固定源码；加载优先级为Bridge、Core、verl，再回退NGC系统包。
- 使用`--system-site-packages`保留NGC的CUDA/torch/vLLM/TransformerEngine，禁止未经验证的全量依赖同步和第二套torch/CUDA wheel。

该环境用于接口、数据、奖励和小规模smoke test。当前transformers/torch/vLLM组合不属于verl官方锁定组合，必须经过GPU验证才能标记为可用。

## 当前27B对照环境

当前优先任务不是70B+，而是现有`Qwen3.8-27B-FP8`在三台GB10上以PP=3、TP=1运行C1算法参数的verl/ms-swift对照。节点路径均为`/workspace/learning`，venv和源码已同步；实际GPU smoke在Filter公共评测释放node1后运行。冻结协议见`../experiments/q38-27b-c1-pp3-parity-protocol.json`。

## 70B+正式训练镜像

正式镜像需在目标模型和集群确定后单独固定：

- verl、Megatron-Core、Megatron-Bridge、vLLM/SGLang的commit或版本；
- CUDA、torch、TransformerEngine、flash-attention和NCCL版本；
- GPU架构（包括GB10 sm_121或正式训练GPU架构）；
- Ray版本及head/worker启动方式；
- 模型权重哈希和并行拓扑；
- 自定义内核构建产物及测试。

不得把当前GB10兼容验证环境直接宣称为70B+生产训练镜像。
