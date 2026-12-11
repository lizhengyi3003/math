# 数学建模实验

围绕数据清洗、统计关系分析和分组决策开展的 Python 建模实验。仓库包含输入表格、分析脚本、结果说明和图表；现有结果用于课程与建模研究，不作为临床诊断依据。

## 从哪里开始

- [问题一结果](problem1/问题一结果.md)：统计建模、相关性与诊断图表。
- [问题二结果](problem2/问题二结果.md)：分组与时机优化分析。
- `problem1/result/`、`problem2/result/`：已保存的分析图表。

## 目录与数据流

| 路径 | 用途 |
| --- | --- |
| `data.xlsx` | 原始输入表格 |
| `preteratment.py` | 根目录数据预处理入口（保留原文件名） |
| `data_processed.xlsx` | 已保存的预处理数据 |
| `data_modeling.xlsx` | 问题一使用的建模数据 |
| `problem1/`、`problem2/` | 各问题的预处理、分析与结果 |
| `requirements.txt` | 数据处理、统计与绘图库依赖 |

## 本地运行

建议使用 Python 3.11，并在仓库根目录创建独立虚拟环境：

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python problem1/data_analysis.py
```

问题二脚本读取根目录 `data_modeling_p2.xlsx`，该文件未随当前仓库提供；请先检查 `problem2/preteratment.py` 的输入与输出，再生成所需数据并运行 `python problem2/data_analysis.py`。运行预处理可能更新输出表格，修改前保留原始输入。

## 维护约定

新增实验按问题放入对应目录，结果说明记录输入文件、参数与生成方法。保留已有路径，避免移动数据后让脚本中的相对路径失效。自动检查验证 Python 语法与文档入口；完整分析需要本地依赖与数据，检查通过不代表统计结论已复核。
