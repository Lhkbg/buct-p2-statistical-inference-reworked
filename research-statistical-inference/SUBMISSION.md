# 好任务

面向科研 CSV 和只读 SQLite 的描述统计、独立/配对/完整区组比较、效应量、置信区间、多重性与结果解释。赛题的关键风险并非缺少检验函数，而是独立单位误判、缺失与重复记录改变样本量、假设未检查、只看 p 值、反复换方法以及结果无法复跑。本作品将研究设计和估计目标置于检验之前，使计算结果、诊断、解释和证据链能够逐项核对。

# 好作品

`scripts/infer.py` v2 保留 Welch/Student t、Mann–Whitney、配对 t、Wilcoxon、ANOVA、Welch ANOVA、Kruskal–Wallis 和 Friedman 九种方法，并新增四层决策约束：

1. **计划门**：在执行前冻结 estimand、H0/H1、独立单位或逐行独立依据、claim_context、primary/fallback 和多重性 family。独立单位重复或不兼容 fallback 会在检验前阻止错误设计。
2. **诊断与稳健性**：实际计算残差 Shapiro–Wilk、Brown–Forsythe、ties、小样本、缺失比例和 leave-one-independent-unit-out 影响摘要，可生成真实 Q-Q/箱线 PNG。fallback 在 primary 前声明，即使 primary 失败也执行，但不替代失败、不进入 primary family，诊断 p 不驱动自动换检验。
3. **解释门**：按分配方式、分析意图和功效声明限制结论强度；非显著使用 CI 兼容语言。Holm/BH 因计划成员失败而无法调整时，显著性决策标记为不可用，原始 p 仅描述，不作替代决策。`claim_lint.json` 检查生成解释中的因果、证明、等效和决策措辞。
4. **复核证据**：除原有结果、报告、分析样本、排除行和审计外，新增冻结计划、有序分析日志、诊断表、解释 lint、执行 spec/代码逐字节副本及数值复跑哈希。任务级动态 output_contract 与 helper 状态分开映射。

样本量设计、预测建模、因果识别、复杂聚类/加权/生存模型和 TOST 不在内置 CLI 范围内；这些设计不会被简化为独立样本检验。

# 好效果

本地离线 `python -m unittest discover -s tests -p test_infer.py -v` 实测 **21 项测试全部通过**。覆盖九种方法已知答案、Shapiro/Brown–Forsythe 与 SciPy 一致性、诊断先于检验执行、primary/fallback 和 family 隔离、primary 失败时 sensitivity 执行、调整 p 不可用的解释门、伪重复、零方差、缺失区组、影响诊断、SQLite、严格 JSON、真实 PNG 和复跑一致性。

独立 synthetic 样例实际完成两次运行：每次得到两个 primary 和一个 sensitivity，24 个源行及 1 个声明缺失的排除谱系均可核对；两次 `numeric_result_sha256` 均为 `03b7e44fb281fa75065cd0c0cfd86a8056d0acb244e97e0e6f506adc75beaceb`。Q-Q 与分组箱线 PNG 已生成并检查，claim lint 为 pass。

上述结果仅证明本地功能与数值复跑，不是官方固定案例成绩，也未比较基础 Agent 增益。复杂模型、自动事后 contrasts 和等效检验仍未实现。
