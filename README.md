# Data Mining Final Project

本專案使用 CLINC150，研究高維語意向量降維後，句子的近鄰是否仍有相同意圖（Intent），以及意圖之間能否保留領域（Domain）結構。完整實驗設計見 [PLAN.md](PLAN.md)。

目前提供一條可執行的 **TF-IDF 基準流程**，涵蓋資料切分、TruncatedSVD 或 Gaussian Random Projection、語意評估、KMeans 與繪圖。

## 快速開始

在專案根目錄使用 Python 3.12 建立環境。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make demo
make test
```

`make demo` 使用 360 筆合成句子，安裝相依套件後可完全離線執行。它會準備五組切分，再以 A、SVD、種子 11 完成示範。打開 `outputs/demo/A/svd-11/structure.png` 即可查看結果。圖上的虛線代表原始 TF-IDF 分數。**示範數值只用來檢查流程，請勿引用為 CLINC150 的研究結果。**

沒有 Make 時可逐步執行下列指令。

```sh
python scripts/01_prepare_data.py --demo
python scripts/02_run_reduction.py --demo
python scripts/03_run_downstream.py --demo
python scripts/04_plot_figures.py --demo
python -m unittest discover -s tests -v
```

## 使用 CLINC150

第一步會核對 [CLINC150 官方快照](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de/data) 的 SHA-256。加上 `--download` 才會下載缺少的檔案，既有檔案不會被覆寫。若已有相同版本的 `data_full.json` 與 `domains.json`，請放在 `data/clinc150/` 並省略 `--download`。

```sh
python scripts/01_prepare_data.py --download
python scripts/02_run_reduction.py --split A --method svd --seed 11
python scripts/03_run_downstream.py --split A --method svd --seed 11
python scripts/04_plot_figures.py --split A --method svd --seed 11
```

第 1 步同時產生 A 與 B1–B4，並依各組共同評估集抽出 C 子集。正式資料的筆數應與 [計畫第 2 節](PLAN.md#2-資料切分與品質檢查) 一致。第 2–4 步一次處理一組設定，請在三個指令中使用相同的參數。繪圖只需要第 2 步的結果，可略過分群。

| 參數 | 用途 |
|---|---|
| `--split` | `A` 評估同領域新樣本，`B1` 至 `B4` 各保留三個未見領域 |
| `--method` | `svd` 使用 TruncatedSVD，`rp` 使用 Gaussian Random Projection |
| `--seed` | 預設 11，計畫中的種子為 11、23、42 |
| `--config` | 改用其他 YAML，預設為 [configs/experiment.yaml](configs/experiment.yaml) |
| `--work-dir` | 指定 `data/` 與 `outputs/` 的父目錄，預設為專案根目錄 |

## 程式與輸出

| 模組 | 負責項目 |
|---|---|
| [data_loader.py](src/data_loader.py) | 版本檢查、排除 OOS、同文檢查、分層抽樣與跨領域切分 |
| [embeddings.py](src/embeddings.py) | 僅用 Train 擬合 TF-IDF，記錄 Test 零向量與共同評估 ID |
| [reducers.py](src/reducers.py) | 僅用 Train 擬合降維器，投影共同評估集 |
| [metrics.py](src/metrics.py) | 測試集內排除自身的 P@5、P@15，以及意圖中心對領域的 NMI、ARI |
| [downstream.py](src/downstream.py) | 對單句做 KMeans，輸出 NMI、ARI、Silhouette |

切分索引與重複清單位於 `data/splits/`，稀疏向量位於 `data/embeddings/`。變更切分或 TF-IDF 設定後需重跑第 1 步。各次結果依資料來源、切分、方法及種子區分，例如下列正式資料輸出。

```text
outputs/clinc150/A/svd-11/
├── reduction.json     # 設定、執行狀態、原始與各維度的語意指標
├── d16.npy            # 16 維投影，其他維度各有一個檔案
├── downstream.json    # KMeans 分群結果
└── structure.png      # 近鄰純度與領域對齊度曲線
```

`data/` 與實驗輸出由 Git 忽略。重跑相同組合會更新該目錄。若要隔離不同版本，可指定另一個 `--work-dir`。

## 後續工作

目前保留單次實驗的原始分數。MiniLM、PCA、UMAP、C 子集幾何指標、A 的 k-NN 分類、多種子彙整及 `d₉₅` 判定仍待實作，優先順序見 [研究計畫](PLAN.md)。
