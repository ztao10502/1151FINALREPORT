# 115-1 人工智慧期末報告

# 成員:11224106謝佩錡

# 使用 Google Colab 與機器學習實現人臉識別

本專案依據 Toolify 文章〈使用 Google Colab 和機器學習實現人臉識別〉整理，並以 Google Colab、OpenCV、NumPy 與 Scikit-learn 建立一個以人工神經網路（ANN / MLPClassifier）進行人臉影像分類的教學流程。

> **重要說明**：本專案是教學用途的人臉影像分類示範，不應直接用於門禁、監控、金融驗證或其他會影響個人權益的實際身份判定。人臉資料屬於高度敏感的個人資料，使用前必須取得資料主體的明確同意，並遵守所在地法律及資料集授權。

## 專案目標

- 認識人臉識別的基本流程：人臉檢測、特徵提取、人臉比對與身份驗證。
- 使用 Google Colab 建立雲端 Python 開發環境。
- 讀取人臉影像，轉換灰階並統一影像尺寸。
- 使用 ANN（Scikit-learn `MLPClassifier`）訓練人臉分類模型。
- 使用訓練／測試資料分割、交叉驗證、分類報告與混淆矩陣評估模型。
- 產生資料概覽、影像範例、訓練損失、混淆矩陣、預測範例及模型架構 SVG。

## 專案結構

```text
Face-Recognition/
├── images/
│   ├── step1-data-overview.svg
│   ├── step2-sample-faces.svg
│   ├── step6-training-loss.svg
│   ├── step7-confusion-matrix.svg
│   ├── step7-prediction-examples.svg
│   └── step8-model-architecture.svg
├── Face_Recognition.ipynb
└── README.md
```

## 技術與工具

| 工具 | 用途 |
|---|---|
| Google Colab | 雲端 Notebook 執行環境 |
| Python | 程式開發語言 |
| OpenCV | 讀取、灰階轉換及調整影像大小 |
| NumPy | 影像陣列處理 |
| Scikit-learn | 資料切分、ANN 訓練與模型評估 |
| Matplotlib / Seaborn | 繪製分析圖表並輸出 SVG |

## 一、人臉識別技術概念

人臉識別是一種生物特徵辨識技術，透過分析與比對人臉影像中的特徵，進行個體分類或身份驗證。一般流程可分為：

1. **人臉檢測（Face Detection）**：在圖片或影片中定位人臉。
2. **特徵提取（Feature Extraction）**：將人臉轉換成可供模型分析的特徵表示。
3. **人臉比對（Face Matching）**：將輸入特徵與已知資料進行比較。
4. **身份驗證（Identity Verification）**：依比對結果判斷是否符合指定身份。

本專案依文章範例直接處理已整理好的人臉影像，並以影像分類方式預測人物標籤；它**沒有另外實作人臉框偵測或真正的 1:1 身份驗證**。因此更精確地說，是「已裁切人臉影像的多類別分類實驗」。

## 二、Google Colab 開發環境

Google Colab 是以 Jupyter Notebook 為基礎的雲端 Python 環境，可透過瀏覽器撰寫與執行程式，並能掛載 Google Drive 保存資料。文章介紹的優點包括：

- 可使用雲端運算資源，降低本機硬體需求。
- 常見 Python 套件可直接使用或透過 pip 安裝。
- Notebook 可整合程式碼、文字說明及執行結果。
- 可搭配 Google Drive 管理資料。
- 支援協作及 Shell 指令。

GPU/TPU 是否可用、執行時間及資源額度會依 Google Colab 當下政策與帳戶狀態而變動，請以實際介面為準。此專案使用 Scikit-learn 的 MLPClassifier，主要依賴 CPU 即可執行，並非必須使用 GPU。

## 三、資料集準備與前處理

文章提及 Yale Face Database、Labeled Faces in the Wild（LFW）及 CelebA 等人臉資料集，並以 Yale Face Database 作為入門資料集範例。使用前請確認資料集官方授權、研究用途限制及資料使用條款。

### 資料夾格式

Notebook 預期資料放置於 Google Drive 的 `Images/Tr0` 目錄，範例如下：

```text
MyDrive/
└── Images/
    └── Tr0/
        ├── subject01.image1.jpg
        ├── subject01.image2.jpg
        ├── subject02.image1.jpg
        └── subject02.image2.jpg
```

檔名第一個 `.` 之前的字串會被當作人物類別，例如 `subject01.image1.jpg` 的標籤為 `subject01`。若你的資料集檔名規則不同，請修改 Notebook 的 `label_from_filename()` 函式。

### 影像前處理

1. 讀取影像檔案。
2. 將彩色影像轉換為灰階。
3. 將影像統一調整為寬 77、高 68 像素。
4. 將像素值正規化至 0 到 1。
5. 將每張影像攤平成一維特徵向量，供 MLPClassifier 使用。

每張 77 × 68 的灰階影像會轉成 5,236 維特徵向量。

## 四、ANN 模型建立與訓練

本專案依文章採用 Scikit-learn 的 `MLPClassifier`，設定如下：

| 參數 | 設定 |
|---|---|
| 隱藏層 | 1 層 |
| 隱藏層神經元 | 200 |
| Solver | `adam` |
| Activation | `logistic` |
| Batch size | 1 |
| Early stopping | `True` |
| Random state | 42 |

資料使用 `train_test_split()` 分成訓練集與測試集，測試集比例為 20%。模型透過反向傳播與 Adam 最佳化方式調整權重，學習影像像素特徵與人物標籤之間的關係。

## 五、模型評估

訓練完成後，使用以下方式觀察模型表現：

- **Accuracy（準確率）**：整體預測正確的比例。
- **Precision（精確率）**：被預測為某類別的樣本中，實際屬於該類別的比例。
- **Recall（召回率）**：實際屬於某類別的樣本中，被正確找出的比例。
- **F1-score**：Precision 與 Recall 的調和平均。
- **Confusion Matrix（混淆矩陣）**：呈現真實類別與預測類別的交叉統計。

Notebook 會產生分類報告、混淆矩陣及預測影像範例。另可使用 10 折交叉驗證觀察模型在不同資料切分下的表現；若每個類別樣本數不足 10，程式會依最少類別樣本數調整折數。

## 六、效能優化方向

文章提出的改善方向包括：

- 增加訓練資料，讓模型學習更多樣的影像變化。
- 調整隱藏層數量與神經元數量。
- 嘗試不同 activation function，例如 ReLU、Tanh。
- 調整學習率、批次大小等訓練參數。
- 使用旋轉、縮放、平移等資料增強方式提升魯棒性。

此外，應避免同一人物高度相似或連拍影像同時落入訓練集與測試集，否則測試結果可能過度樂觀。若資料量足夠，建議採用以人物或拍攝批次為單位的分組切分。

## 七、ANN 優缺點

**優點**
- 能學習較複雜的資料模式。
- 可由訓練資料學習影像特徵與類別之間的關係。
- 不必完全依賴人工設計特徵。

**限制**
- 需要足夠且具代表性的訓練資料。
- 模型訓練與推論可能需要較多運算資源。
- 模型可能過度擬合訓練資料。
- 直接使用攤平像素的 MLP 不會保留卷積網路的空間結構先驗，對姿勢、光線及背景變化的泛化能力可能有限。

## 八、隱私與倫理

人臉影像具有高度識別性。實作時應：

- 僅使用已取得合法授權及明確同意的資料。
- 只蒐集完成研究所需的最少資料。
- 限制 Google Drive、Notebook 與 GitHub 的存取權限。
- 不要將未經同意的人臉照片、標籤或模型輸出上傳到公開 Repository。
- 不以本教學模型作為唯一依據，進行門禁、雇用、金融、醫療或其他重大決策。

## 九、結論

本專案展示如何使用 Google Colab 建立機器學習環境，透過 OpenCV 進行人臉影像前處理，再以 Scikit-learn 的 MLPClassifier 建立 ANN 分類模型，最後使用分類報告、交叉驗證及混淆矩陣評估結果。

此流程適合用於理解影像資料處理與傳統 ANN 分類器的基本概念。若要提升真實場景的辨識效能，仍需考慮資料品質、樣本分布、模型架構、測試方式，以及個資與倫理規範。

## 執行方式

1. 將 `Face_Recognition.ipynb` 上傳至 GitHub。
2. 在 Google Colab 開啟 Notebook。
3. 掛載 Google Drive，將授權資料放入 `MyDrive/Images/Tr0`。
4. 確認檔名可正確解析人物標籤。
5. 依序執行 Notebook 儲存格。
6. 圖表會輸出至專案 `images/` 目錄；將輸出的 SVG 一併提交至 GitHub。

## 參考資料

1. Toolify，〈使用 Google Colab 和機器學習實現人臉識別〉（更新日期：2025-05-14）。  
   https://www.toolify.ai/tw/ai-news-tw/使用-google-colab-和機器學習實現人臉識別-3430881
2. Google Colab：https://colab.research.google.com/
3. Scikit-learn MLPClassifier：https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
4. OpenCV 文件：https://docs.opencv.org/
5. Yale Face Database：https://vision.ucsd.edu/content/yale-face-database

> 本專案為依據參考文章整理的教學實作。原文所列 Colab 價格僅作文章內容摘要，不視為目前有效報價；最新方案請以 Google Colab 官方頁面為準。
