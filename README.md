# 🎵 Music RAG Recommender

以自然語言對話推薦音樂的 RAG 系統：LLM 解析查詢意圖 → 多路向量檢索（ChromaDB）→ 去重與多樣化 → LLM 生成推薦說明，並以**規則式指標 + 獨立 LLM 評審**做離線評估。

資料：Kaggle [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)（114,000 首、114 種曲風、9 項音訊特徵）。

> 本專案最初是 Colab notebook（2025-12），之後重構為可測試的 Python 套件；重構時發現並修正的問題列在 [從 Notebook 到套件](#從-notebook-到套件修了什麼)。

---

## 架構

```mermaid
flowchart LR
    Q[使用者訊息<br/>+ 對話歷史] --> I[LLM 意圖解析<br/>intent / 檢索詞 / 曲風 / 數值範圍]
    I --> R{依意圖路由}
    R -->|artist| A[(artist<br/>embedding)]
    R -->|track| T[(track<br/>embedding)]
    R -->|genre| C[(combined<br/>embedding)]
    R -->|numeric| N[(numeric<br/>10-d 音訊向量 · L2)]
    R -->|mood / activity| H[混合檢索<br/>combined + numeric<br/>Reciprocal Rank Fusion]
    A & T & C & N & H --> F[Chroma where 預先過濾<br/>曲風 + 數值範圍]
    F --> X[放寬條件 / 依曲風階層<br/>擴展相似曲風]
    X --> D[去重 · 每位歌手上限 2 首<br/>排除本對話已推薦]
    D --> G[LLM 生成繁中推薦說明]
    G --> L[(JSONL 查詢日誌<br/>意圖 · 策略 · 各階段延遲)]
```

| 元件 | 實作 |
|---|---|
| Embedding | `sentence-transformers/all-MiniLM-L6-v2`（384 維） |
| 向量庫 | ChromaDB，4 個 collection × 114k：`artist` / `track` / `combined`（cosine）、`numeric`（L2） |
| 曲風階層 | 114 曲風 × 9 特徵平均 → 標準化 → Ward 階層分群，切 5 層（5/10/20/35/50 群） |
| LLM | 任何 OpenAI 相容端點，預設 OpenRouter；生成模型與評審模型分開設定 |
| 介面 | Gradio 多輪對話（每個 session 記憶已推薦曲目） |

### 曲風階層分群

![dendrogram](docs/img/dendrogram.png)

用途：當使用者指定的曲風在條件下找不到足夠曲目時，往同一 L3 群內聲學特徵相近的曲風擴展（例如 `jazz` → 同群的 `honky-tonk`、`tango`）。

分群品質如實揭露：cophenetic correlation 0.554，各層 silhouette 0.20–0.26，代表 114 種曲風在 9 維平均特徵上**邊界並不清楚**（許多曲風是靠語言/地區而非聲學特徵區分，例如 `j-pop` vs `k-pop`）。因此階層只用於「擴展候選」，不作為硬性分類。

![clustering evaluation](docs/img/clustering_evaluation.png)

---

## 評估

13 個測試查詢、6 類（歌手、曲風、心情、情境活動、數值條件、模糊查詢），定義在 [`eval_cases.json`](src/music_rag/eval_cases.json)。

- **規則式指標**：top-k 中符合預期條件（曲風、歌手、能量/節奏等範圍）的比例、precision@k、歌手多樣性、重複數
- **LLM 評審**：7 個面向（相關性、語意理解、曲風、情緒、多樣性、排序、整體滿意）0–10 分

### Baseline（notebook 版，2025-12）

8 個生成模型的結果（原始檔：[`results/baseline_v1`](results/baseline_v1)）。綜合分數 = 規則 30% + LLM 評審 70%。

| 生成模型 | LLM 評審分 | 規則分 | 心情類 | 情境類 | 平均延遲 (s) |
|---|---|---|---|---|---|
| x-ai/grok-4 | **0.770** | 0.713 | 0.706 | 0.617 | 62.1 |
| x-ai/grok-4.1-fast | 0.745 | 0.701 | 0.657 | 0.578 | 13.0 |
| openai/gpt-4o | 0.740 | **0.731** | 0.598 | **0.774** | **2.9** |
| anthropic/claude-sonnet-4 | 0.699 | 0.677 | 0.547 | 0.692 | 7.1 |
| x-ai/grok-3 | 0.693 | 0.708 | 0.605 | 0.622 | 17.4 |
| openai/gpt-5.1 | 0.691 | 0.673 | 0.445 | 0.458 | 9.5 |
| anthropic/claude-opus-4.5 | 0.667 | 0.666 | 0.507 | 0.661 | 8.9 |
| openai/gpt-5.2 | 0.636 | 0.690 | 0.500 | 0.604 | 7.1 |

**這組數字的限制（也是重構的動機）：**
1. **自評偏誤**：每個模型都由自己擔任評審，跨模型比較並不公平。
2. **靜默失敗**：另有 3 組結果（gemini-3-pro、gemini-3-pro-preview、grok-4.1）三者分數完全相同（0.342）、推薦時間 0.08 秒——API 呼叫失敗後程式默默使用預設值，實際評的是 fallback 路徑。已移至 [`results/baseline_v1/invalid`](results/baseline_v1/invalid) 並排除。
3. **規則指標漏算**：`acousticness`、`instrumentalness`、`speechiness` 的預期條件沒有被檢查。
4. **弱項集中在心情/情境類**：這兩類查詢需要把「運動」「專注」轉成數值特徵，但 notebook 版從未使用 `numeric` collection。

### v2（本 repo）

修正後以**固定的獨立評審模型**重跑：

```bash
python -m music_rag.evaluate run --models openai/gpt-4o x-ai/grok-4.1-fast anthropic/claude-sonnet-4 --judge anthropic/claude-sonnet-4.5
python -m music_rag.evaluate summarize results/baseline_v1 results/v2
```

> v2 結果待補（需重建索引並使用新的 API key 執行）。

---

## 從 Notebook 到套件：修了什麼

| 問題 | 影響 | 修正 |
|---|---|---|
| API key 明碼寫在 3 個 cell（另 1 處在輸出） | 金鑰外洩 | 全部改讀環境變數；不提交 notebook 輸出；CI 加 secret scan |
| `numeric` collection 建了但從未查詢 | 心情/情境查詢只靠文字相似度 | `numeric` 意圖走音訊向量檢索；`mood`/`activity` 用 RRF 融合文字＋數值兩路 |
| 數值條件是「先取 30 筆再後過濾」，不足 5 筆就默默退回未過濾結果 | 條件常常被忽略 | 改為 Chroma `where` 預先過濾；條件真的太嚴時才放寬，並在結果中標記 `relaxed_filters` |
| `if filters.get(k)` 判斷條件 | 上下限為 0 時被忽略 | 改為 `is not None`，有回歸測試 |
| `numeric` collection 用 cosine | 非負特徵向量的 cosine 只比較比例、忽略大小 | 改用 L2 距離 |
| 每首歌都對曲風字串做 embedding | 114k 個向量只有 114 種內容 | 移除 `genre` collection，曲風改用 metadata 精確過濾＋名稱模糊比對 |
| API 錯誤被 `except: return 預設值` 吞掉 | 3 組 benchmark 無效卻看不出來 | 失敗一律拋 `LLMError`；評估器記錄為 error，不計分 |
| 評審＝生成模型 | 自評偏誤 | `JUDGE_MODEL` 獨立設定，相同時發出警告 |
| 規則指標除以固定 10、無條件案例給 0.7 | 指標失真 | 依實際筆數計算；無條件案例不計入 |
| 推薦結果常集中在同一歌手 | 多樣性 0.53 | 每位歌手上限 2 首（歌手查詢除外） |
| 曲風分群只是獨立分析 | 沒用到 | 曲風候選不足時用 L3 階層擴展到相似曲風 |

---

## 快速開始

```bash
git clone https://github.com/cc9202150-cmd/rag-music-recommender.git
cd rag-music-recommender
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[embed,app,viz,dev]"
cp .env.example .env                                  # 填入 OPENROUTER_API_KEY
```

1. 下載資料集，放到 `data/dataset.csv`（[Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)）
2. 建立向量索引（CPU 全量約數十分鐘；`--limit 5000` 可先做分層抽樣的小索引）
   ```bash
   python -m music_rag.index            # -> data/chroma_db
   ```
3. （選用）重算曲風階層與圖表
   ```bash
   python -m music_rag.clustering --plots docs/img
   ```
4. 啟動介面
   ```bash
   python -m music_rag.app              # http://127.0.0.1:7860
   ```

### 測試

```bash
pytest -q        # 32 tests, 全離線：假 embedding + 腳本化 LLM + 記憶體內 ChromaDB
ruff check src tests
```

## 專案結構

```
src/music_rag/
  config.py      環境變數設定（無任何硬編碼金鑰）
  features.py    音訊特徵縮放、numeric 向量、由數值條件產生查詢向量
  llm.py         OpenAI 相容客戶端、JSON 容錯解析、token/延遲統計
  intent.py      LLM 意圖解析（含對話歷史）
  index.py       建立 4 個 ChromaDB collection
  retriever.py   where 預先過濾、曲風名稱解析、RRF 混合檢索
  clustering.py  Ward 階層分群、分群評估、相似曲風查詢
  pipeline.py    推薦流程：路由 → 檢索 → 放寬/擴展 → 去重/多樣化 → 生成 → 日誌
  evaluate.py    規則指標 + 獨立 LLM 評審、多模型 benchmark、結果彙整
  app.py         Gradio 介面
tests/           單元測試與整合測試
results/         評估結果 JSON
assets/          曲風階層表
```
