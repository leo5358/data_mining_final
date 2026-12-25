# CLINC150 的 MiniLM 未降維基準

在同一批共同評估句子上，MiniLM 的 P@15 在 A 和 B1–B4 均高於 TF-IDF。Setting A 從 **53.62%** 提升到 **78.76%**。B1–B4 的 MiniLM P@15 介於 **80.90% 至 91.89%**。

## 模型與評估

使用固定版本 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` 的 `sentence-transformers/all-MiniLM-L6-v2`，在 CPU 上執行官方 FP32 ONNX 模型。句子最多保留 256 個 token，對非 padding 位置的輸出取平均，再做 L2 正規化。CLINC150 的 22,500 筆句子各編碼一次，得到共享的 384 維快取。[固定版本的模型與設定](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

共同評估集沿用各切分的 TF-IDF 非零 Test ID。用 MiniLM 另評估完整的 6,750 筆 Test，量測將排除的句子放回近鄰候選庫後，整體分數的改變。P@15 是每筆查詢排除自身後，在最近 15 筆中具有相同意圖的平均比例。[切分與距離規則](../PLAN.md)

## 正式結果

| 切分 | 共同評估筆數 | TF-IDF P@15 共同集 | MiniLM P@15 共同集 | MiniLM P@15 完整 Test | 完整 Test − 共同集（百分點） |
|---|---:|---:|---:|---:|---:|
| A | 6,741 | 53.62% | 78.76% | 78.73% | −0.036 |
| B1 | 6,747 | 67.44% | 91.78% | 91.79% | +0.004 |
| B2 | 6,703 | 63.08% | 80.90% | 80.87% | −0.034 |
| B3 | 6,708 | 64.90% | 91.89% | 91.76% | −0.126 |
| B4 | 6,748 | 70.49% | 89.83% | 89.83% | −0.001 |

以未四捨五入的數值計算，共同集與完整 Test 的 MiniLM P@15 最大相差約 0.13 個百分點。MiniLM 共同集的領域 NMI 變化因切分而異，例如 A 由 TF-IDF 的 0.1051 升到 0.2213，B2 則由 0.1401 降到 0.1127。[TF-IDF 的 Setting A 結果](PROGRESS_AND_PRESENTATION.md) · [TF-IDF 的 B1–B4 結果](TFIDF_CROSS_DOMAIN.md)

| 切分 | MiniLM NMI 共同集 | MiniLM ARI 共同集 | MiniLM NMI 完整 Test | MiniLM ARI 完整 Test |
|---|---:|---:|---:|---:|
| A | 0.2213 | 0.0176 | 0.2213 | 0.0176 |
| B1 | 0.6822 | 0.4999 | 0.6822 | 0.4999 |
| B2 | 0.1127 | 0.0087 | 0.1127 | 0.0087 |
| B3 | 0.0777 | 0.0021 | 0.0777 | 0.0021 |
| B4 | 0.1367 | 0.0047 | 0.1367 | 0.0047 |

以上共同集原始分數用於計算 [MiniLM 的 PCA 與隨機投影保留率](MINILM_REDUCTION.md)。

## 重現

```sh
python -m pip install -r requirements-minilm.txt
python scripts/01_prepare_data.py --download
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/06_run_minilm.py
```

結果 JSON 位於 `outputs/clinc150/minilm/original.json`，保存兩個評估集的 P@5、P@15、NMI、ARI、筆數、切分雜湊、向量快取鍵及套件版本。本次執行環境為 Python 3.12.16、ONNX Runtime 1.24.3、Tokenizers 0.22.2、scikit-learn 1.10.0、Linux x86_64。
