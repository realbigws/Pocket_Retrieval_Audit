# 基准卡（benchmark card）

- 数据：`data10k_geo2`（14662 个口袋 / 6000 个 case）
- 切分：`domain_split/split_v3.json`（md5 `b4d1cf80aa96f25cbf761ed38f3c2125`）
- 命中表：`/tmp/all02.tsv`；域注释：`domain_split/pocket_domain_units.json`

## A. 规模与组成

| split | cases | pockets | 配体类（前 4） | 最常见 CCD |
|---|---:|---:|---|---|
| train | 4317 | 10727 | druglike×6846, cofactor×2598, metal_cluster×756, glycan×301 | FAD×542, HEM×484, ADP×412 |
| val | 822 | 2067 | druglike×1481, cofactor×324, glycan×104, metal_cluster×98 | GSH×142, ATP×74, CAP×70 |
| test | 861 | 1868 | druglike×1122, cofactor×372, metal_cluster×279, glycan×51 | HEM×214, FAD×75, ADP×62 |

- test 的域单元覆盖 71.8%；折叠（CATH topology / SCOP fold）覆盖 55.2%

## B. 泄漏审计（test → 非 test）

每个 test 口袋到"非 test"库的**最大序列同一性**：

| 统计量 | 值 |
|---|---:|
| p50 | 0.263 |
| p90 | 1.000 |
| p99 | 1.000 |
| max | 1.000 |

> 注：命中表只含 ≥20% 同一性的命中；"0.000" 表示**没有 ≥20% 的同源**，
> 不代表完全没有微弱相似。更灵敏的独立复核（`-s 9.5`）：v5 上 2/2,061（0.1%）。

| 阈值 | test 口袋中"存在 ≥ 该同一性同源"的比例 |
|---|---:|
| ≥20% | 54.12% |
| ≥30% | 47.86% |
| ≥40% | 40.63% |
| ≥50% | 34.90% |

## B2. 结构通道（Foldseek TM，test → train/val）

| 阈值 | 蛋白层面 | 且同 CCD |
|---|---:|---:|
| TM ≥ 0.5 | 89.3% | 40.1% |
| TM ≥ 0.7 | 82.4% | 35.9% |
| TM ≥ 0.9 | 51.8% | 21.5% |

- 命中表：`tmp_chains_tm_v3.m8`（TMalign，TM≥0.4 起收）；口径为**单链** TM。

## C. 复现

- split md5：`b4d1cf80aa96f25cbf761ed38f3c2125`
- 命中表：`/tmp/all02.tsv`（mmseqs easy-search，min-seq-id 0.2，-c 0.8，cov-mode 0）
- 生成：`make_splits_v5.py`（Pfam ∪ 两两命中边 → 并查集 → 80/10/10）
- 体检：`bench/benchmark_card.py`（本文件）
