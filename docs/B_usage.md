# LeafGuard 使用说明（给 B）

面向"使用/演示模型"的同学（B 侧）：如何在本机跑预测、批量预测和网页 Demo。
本说明不涉及训练（训练需要完整数据集，B 侧通常没有）。

## 0. 需要什么 / 不需要什么

需要：
- 本仓库代码（B 是协作者，直接拉 `main` 或 `develop`）。
- Python 环境 + 依赖（见第 1 节）。
- **模型权重 `.pt`**（唯一不在 Git 里的东西）：由 A 私下传给你。

不需要：
- 训练集/验证集（`data/`）——演示与预测只用单图或图片目录。
- GPU——CPU 也能跑，只是慢些。

> 权重不入库：`.gitignore` 忽略 `*.pt/*.pth`、`results/*`。请勿把权重或数据提交到 Git。

## 1. 环境安装（Windows PowerShell）

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# 按 https://pytorch.org/get-started/locally/ 选 CUDA 或 CPU 版 torch/torchvision 安装
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

## 2. 放置权重

A 会给你 `resnet18_best.pt`（约 43 MB，来自 132 类方案 B、seed42、E3 微调）。
放到任意路径即可，下面命令用 `--checkpoint <路径>` 指定。例如放在项目根：`resnet18_best.pt`。

- **推荐用 E3 的权重**：它旁边有 `metrics/ood_thresholds.json`，Demo 会自动加载，OOD 拒识才生效。
- 若只看分类、不关心 OOD：任何 132 类权重都可。

## 3. 关键：类别表必须是 132 类

所有脚本的 `--classes` 默认是 `splits/class_to_idx.json`（**38 类，会报错/错位**）。
**务必显式传**：`--classes splits_combined/class_to_idx.json`。

仓库内已含（无需额外准备）：
- `splits_combined/class_to_idx.json`（132 类映射）
- `splits/class_to_zh.json`（中文名）
- `assets/disease_advice_zh.json`（防治建议）

## 4. 单图预测

```powershell
python scripts/predict.py --image 你的图.jpg --checkpoint resnet18_best.pt --classes splits_combined/class_to_idx.json --device auto --top-k 5
```
输出：预测类别（英文/中文）、Top-K、置信度，以及 `advice`（防治建议）。

## 5. 批量预测（整目录）

```powershell
python scripts/batch_predict.py --input 某个图片目录 --checkpoint resnet18_best.pt --classes splits_combined/class_to_idx.json --device auto --num-workers 0
```
- Windows 上建议 `--num-workers 0`，避免多进程卡住。
- 结果 CSV 列：`path,pred_class,pred_label,confidence,top_k_classes,top_k_scores,error`。

## 6. 网页 Demo

```powershell
python scripts/serve_demo.py --checkpoint resnet18_best.pt --classes splits_combined/class_to_idx.json --device auto --port 8011
```
- 浏览器打开 `http://127.0.0.1:8011`，拖图即预测。
- 页面功能：Top-5、中文病害名、OOD 拒识（低置信/离群时提示"无法可靠识别"）、"查看防治建议"按钮。
- 端口被占用会自动回退到下一个端口，按终端提示的地址访问。

## 7. （可选）对外部集评估

若你已有带 `path,label,class_name` 的清单（label 用 132 类 `class_to_idx`）：

```powershell
python scripts/evaluate_external.py --checkpoint resnet18_best.pt `
  --manifest 你的清单.csv --classes splits_combined/class_to_idx.json `
  --device auto --num-workers 0 --metrics-out results/metrics/external_metrics.json
```
- 指标口径：`labels = 实际出现的真实类`，报 Accuracy / Macro-F1 / Macro-Recall。
- 注意：评估前务必确认清单图片**未参与训练**（精确 SHA-256 + 近重复 dHash 去重）。

## 8. 快速自检

1. `python scripts/check_environment.py` → 显示 Python/torch/设备正常。
2. 用一张已知病害图跑第 4 节命令 → 能出类别 + 置信度 + advice。
3. 启动 Demo（第 6 节）→ 页面能打开、拖图能出 Top-5。

## 9. 常见问题

- 报"Missing ... class_to_idx.json"或类别数对不上：没传 `--classes splits_combined/class_to_idx.json`。
- 结果全是某个固定类/置信度异常：确认权重是 132 类（checkpoint 里 `num_classes=132`）。
- torch 装不上/版本不匹配：按官网生成命令，Python 3.11/3.12 更稳。
- CPU 很慢：正常，单图可接受；批量可加 `--batch-size`，但 `--num-workers` 保持 0。
- Demo 打不开：看终端打印的实际端口；必要时换 `--port`。

## 10. 纪律

- 不提交数据、权重、`.venv`、`results/` 大文件。
- 外部评估/汇报只用真实运行结果，不编造指标。
