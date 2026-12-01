# 呼吸道疾病推理实验

知识表达与推理课程实验。对 DDXPlus 五分类教学子集从零实现离散贝叶斯网络、拉普拉斯平滑与变量消元。使用 Python 3.9+ 标准库。

## 运行

在项目根目录执行：

```bash
python3 serve.py --open
```

浏览器打开 <http://127.0.0.1:8765/>。默认载入测试病例 `test-156`。可以输入其他测试集行号，逐项编辑证据，或点击「隐藏 COPD 史」查看因子如何从 10 行变为 5 行。点击「全部设为未知」可观察模型回到训练先验。留出集评估区列出两种观测条件的准确率和完整证据的混淆矩阵。终端按 Ctrl+C 关闭服务。若端口已被占用，可加入 `--port 8766`。

## 复现实验

```bash
python3 experiment.py --case 156 --evaluate
python3 experiment.py --case 156 --hide E_123 --evaluate
python3 experiment.py --case 156 --hide E_123 --hide E_201 --reverse
```

`--hide` 可重复使用。命令加上 `--evaluate` 时，同一组隐藏项应用于测试集全部病例。默认平滑系数 `α = 1`，可用 `--alpha` 修改。输出包含后验、归一化分母、消元记录，以及所选观测条件下的评估结果。

| 测试条件 | 正确数 | 准确率 |
| --- | ---: | ---: |
| 完整证据 | 978 / 1,000 | 97.8% |
| 每例隐藏 COPD 史 | 973 / 1,000 | 97.3% |

## 用原始 CSV 评估

如果有含 `train.csv` 和 `test.csv` 的 DDXPlus 原始数据目录，可运行：

```bash
python3 evaluate_raw.py /path/to/ddxplus-raw
```

推导报告所用的原始测试病例，记录号从 1 开始，表头除外：

```bash
python3 evaluate_raw.py /path/to/ddxplus-raw --case-row 5663
```

脚本扫描两个 CSV，保留相同五类疾病的全部记录，读取同样的 16 项二值证据，并按原训练与测试划分重新估计模型和评估。相同类别与证据组合按出现次数计权。原始 CSV 由运行者提供，[raw-results.json](raw-results.json) 记录本次运行的汇总结果。

| 测试条件 | 正确数 | 准确率 |
| --- | ---: | ---: |
| 完整证据 | 21,543 / 21,844 | 98.62% |
| 每例隐藏 COPD 史 | 21,412 / 21,844 | 98.02% |

## 源码与报告

- `data.py` 解析课程数据并拆解位掩码。
- `bayes.py` 估计条件概率表，实现证据限制、因子相乘、求和消元与归一化。
- `experiment.py` 提供命令行入口，统计准确率和混淆矩阵。
- `serve.py` 和 `web/` 提供本地交互界面。
- [实验报告 PDF](output/pdf/实验报告.pdf) · [报告 Markdown](实验报告.md)

## 数据来源

课程网页提供的文件名为 [`ddxplus.js`](https://relumeow.top/AIIntroduceCourse/ch4-kr/data/ddxplus.js)，项目保留该文件原样。课程子集来自 Tchango 等人的 [DDXPlus](https://github.com/mila-iqia/ddxplus) 合成病例数据集，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。课堂数据给出的本地行号仅表示文件中的位置。用用户提供的原始 CSV 和随附抽样脚本的规则可以逐行重建课堂子集。数据和结果仅用于课程实验。

方法参考课程的 [Python 教程](https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html) 与 [Playground](https://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html)。
