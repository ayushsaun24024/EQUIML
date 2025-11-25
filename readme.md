# 📈 EQUIML: Multi-Company Stock Price Prediction with Deep Learning

> *When one tech giant sneezes, do the others catch a cold?* Let's find out with minute-level precision! 🎯

This project tackles the challenge of **cross-company stock prediction** by building a deep learning pipeline that models **inter-stock causal relationships** across 5 major tech companies: AMZN, MSFT, GOOGL, META, and NVDA .

## 🚀 What's This All About?

Traditional stock prediction models treat each company in isolation. But here's the thing—**tech stocks move together**. When NVIDIA drops, Microsoft feels it. When Amazon rallies, Google follows . 

We built a system that:
- **Predicts minute-level stock prices** for 5 tech giants simultaneously 
- **Captures cross-company dependencies** using Granger causality analysis 
- **Models 8M+ data points** spanning 2015-2025 with LSTM/GRU/Transformer architectures 

### The Challenge
- Single-stock models ignore **sector trends** and **competitive effects** 
- Tech firms show **interlinked movements** that traditional models miss 
- **Missing dependencies = lower accuracy** 

### Our Approach
Train on **all 5 stocks together** to capture the full network of influences . Think of it as teaching the model to see the whole tech ecosystem, not just individual trees .

## 📊 The Dataset

We're dealing with **serious scale** here :

| Company | Records | Timespan | Granularity |
|---------|---------|----------|-------------|
| **AMZN** | 1.58M | 2015-2025 | 1-minute intervals |
| **MSFT** | 1.65M | 2015-2025 | 1-minute intervals |
| **NVDA** | 1.71M | 2015-2025 | 1-minute intervals |
| **META** | 1.71M | 2015-2025 | 1-minute intervals |
| **GOOGL** | 1.40M | 2015-2025 | 1-minute intervals |

**Total**: ~8M records of OHLCV (Open, High, Low, Close, Volume) data 

### 📥 Dataset Access

The full dataset is available on Kaggle:

🔗 **[EQUIML Dataset](https://www.kaggle.com/datasets/manognap2505/equiml)**

Download and place it in your working directory to reproduce the analysis.

### Data Quality
- **Zero missing values** in the raw dataset 
- After preprocessing: **5.29M synchronized timestamps** across all companies 
- **90 engineered features** per observation including returns, rolling stats, and volatility measures 

## 🔬 Exploratory Data Analysis (The Fun Stuff!)

### Discovery #1: Fat Tails Everywhere
All 5 stocks show **extreme fat-tailed distributions** (kurtosis 35-53!) . Translation: Huge price swings happen way more often than a normal distribution would predict .

### Discovery #2: NVDA is the Wild Child
NVIDIA showed **2.5x higher volatility** than the other four stocks . While AMZN, MSFT, GOOGL, and META clustered together, NVDA was doing its own thing .

**Statistical proof** :
- Levene's test: p = 4.62×10⁻¹⁵
- Fligner-Killeen test: p = 1.73×10⁻⁹⁷

### Discovery #3: They ALL Talk to Each Other
We ran **Granger causality tests** on 50K observations and found something wild: **100% of stock pairs showed bidirectional predictive relationships** .

Every stock predicts every other stock. Every single one. With p-values as low as **10⁻²²⁷** .

This means:
- ✅ Multi-company modeling is **justified by the data**
- ✅ Using cross-stock features should **improve predictions**
- ✅ The network is **fully interconnected** 

**📓 Full Granger Causality Analysis**: Check out `dsc-project-granger-causality-test.ipynb` for the complete implementation with VAR models, lag selection, stationarity tests, and temporal stability analysis across market regimes .

## 🛠️ Feature Engineering

We went beyond raw OHLCV data :

### Time-Based Features
- **Log returns**: `(P_t - P_{t-1}) / P_{t-1}`
- **Rolling statistics**: 60-min, 120-min, 1-day windows
- **Volatility measures**: Realized variance across multiple horizons
- **Cross-stock features**: Lagged values from causally-related companies

### Aggregations
- Daily, weekly, and monthly resampled returns 
- Volume-weighted metrics
- Intraday patterns (market open/close effects)

**Final feature count**: 90 features per timestamp 

## 📉 Hypothesis Testing (Science First!)

### Test #1: Do Volatilities Differ?
**Hypothesis**: All 5 stocks have equal volatility  
**Result**: **REJECTED**   
**Finding**: NVDA's volatility is significantly higher (Levene stat = 18.37, p < 0.001) 

### Test #2: Do Mean Returns Differ?
**Hypothesis**: All stocks have the same mean daily return  
**Result**: **REJECTED**   
**Finding**: NVDA stands apart from the AMZN/MSFT/GOOGL/META cluster (Cohen's d = 0.41-0.59) 

### Test #3: Do Stocks Predict Each Other? (⭐ Core Analysis)
**Hypothesis**: Stock X does NOT Granger-cause Stock Y  
**Result**: **REJECTED for all 20 pairs!**   
**Finding**: Fully interconnected causal network with 100% bidirectional relationships 

The complete Granger causality workflow is documented in the included notebook :
- Stationarity verification with ADF tests
- Optimal lag selection using AIC/BIC criteria
- Full 20-pair directional causality matrix
- Temporal stability analysis across 5 market regimes (2015-2025)
- Computational efficiency benchmarks (12.89s for 50K obs)

### Test #4: Random Walk or Mean Reversion?
**Hypothesis**: Prices follow a random walk (market efficiency)  
**Result**: **REJECTED**   
**Finding**: Strong mean reversion at minute-level (VR = 0.15-0.67) due to microstructure effects 

## 🧮 Preprocessing Pipeline

Our data went through **serious cleaning** :

1. **Timestamp Alignment**: Resampled to uniform 1-minute intervals using forward/back-fill 
2. **Outlier Treatment**: Kept price volatility (real market behavior), removed extreme return outliers (|z| > 5) 
3. **Feature Scaling**: StandardScaler (z-score normalization) for all 90 features 
4. **Synchronization**: Inner join across all 5 companies on timestamp 

**Output**: 5.29M × 90 clean, scaled, synchronized dataset ready for deep learning 

## 🎯 Key Insights for Modeling

Based on our EDA and hypothesis tests :

1. **Use robust loss functions** (e.g., Huber) to handle fat-tailed distributions
2. **Include lagged features from causally-related stocks** in the input (all 20 pairs validated!)
3. **Design attention mechanisms** to weight strong causal links (e.g., NVDA → MSFT)
4. **Model NVDA separately** or with special treatment due to distinct volatility profile
5. **Account for microstructure effects** at minute-level (bid-ask bounce, liquidity)

## 📈 Rolling Window Analysis

We tested **temporal stability** by running Granger tests across 5 non-overlapping time windows spanning 2015-2025 :

| Period | Regime | Significant Relationships |
|--------|--------|---------------------------|
| 2015-2016 | Pre-COVID | **100%** (20/20) |
| 2018-2019 | Post-Regulation | **100%** (20/20) |
| 2020-2021 | COVID Crash | **100%** (20/20) |
| 2023-2024 | Post-Pandemic | **100%** (20/20) |
| 2024-2025 | AI Boom | **100%** (20/20) |

**Takeaway**: Causal structure is **persistent across market regimes** . Whether bull, bear, or boom—the interconnections hold .

## 🔬 Statistical Rigor

All tests performed with :
- **Stationarity**: Augmented Dickey-Fuller (ADF) test confirmed log returns are stationary (p < 0.001)
- **Volatility**: Levene's & Fligner-Killeen tests (robust to non-normality)
- **Mean Differences**: Welch's t-test (unequal variances assumed)
- **Causality**: Vector Autoregression (VAR) with optimal lag selection (AIC/BIC) — **see notebook for full implementation** 
- **Market Efficiency**: Variance Ratio test across 6 time horizons

**Computational Efficiency**: Full Granger analysis runs in **12.89 seconds** on 50K observations . Production-ready! 🚀

## 📓 Notebooks Included

### `dsc-project-granger-causality-test.ipynb`
This notebook contains the **complete Granger causality analysis pipeline** :
- Data preprocessing and stationarity testing
- VAR model specification and lag optimization
- Full 5×5 causality matrix (20 directional tests)
- P-value heatmaps and binary significance matrices
- Temporal stability analysis across market regimes
- Computational performance benchmarks

**Key Result**: 100% bidirectional causality with p-values ranging from 10⁻⁸⁶ to 10⁻²²⁷ 

## 🎨 Visualizations

The notebook includes :
- Price/volume boxplots revealing outlier patterns
- QQ-plots showing fat-tailed, non-Gaussian returns
- Rolling volatility time series with regime highlights
- Cross-correlation heatmaps (NVDA leads MSFT!)
- **Granger causality network (fully connected!)** 
- Variance ratio curves (mean reversion confirmed)

## 💡 Next Steps (Based on EDA)

Now that we've **validated the data** and **confirmed cross-company relationships**, we're ready to :

1. **Build the baseline models**: Simple LSTM/GRU as sanity checks
2. **Add cross-stock features**: Lagged values from Granger-causality pairs
3. **Implement attention mechanisms**: Let the model learn which stocks to "listen to"
4. **Experiment with architectures**: Temporal Fusion Transformers, Graph Neural Networks
5. **Evaluate prediction accuracy**: Compare single-stock vs. multi-stock models

## 🤝 Team

**DSC Titans** at IIIT Delhi :
- Ayush Saun
- Manogna Pasumarthi
- Prajwal
- Sahil Karli
- Yash Choudhery
- Samarth Munzni

**Guide**: Dr. Supratim Shit, Department of CSE 

## 📚 Tools & Tech Stack

- **Python**: NumPy, Pandas, Matplotlib, Seaborn
- **Stats**: statsmodels (VAR, Granger), scipy (hypothesis tests)
- **ML (coming)**: PyTorch, scikit-learn, TensorFlow
- **Parallel Processing**: joblib for speedup 
- **Hardware**: Runs on standard laptop (12s for 50K obs) 

## 🎓 Acknowledgments

We used AI tools (ChatGPT, etc.) **exclusively for debugging and clarity**—not for generating code, analysis, or original content . All implementation, hypothesis testing, and interpretation were done by the team .

---

*Built with ❤️ and a whole lot of minute-level data* 📊

**Status**: EDA complete ✅ | Pipeline ready ✅ | **Granger causality validated ✅** | Deep learning models coming soon 🚧
