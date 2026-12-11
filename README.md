# Steam Commercial-Success Prediction

This midterm data-science project analyzes Steam game data and predicts whether a game will be commercially successful. Success is defined as a positive review rate of at least 80%.

The project compares a logistic-regression baseline and a random-forest candidate, and also includes exploratory analysis, a Kruskal-Wallis test across genres, model cross-validation, held-out test evaluation, and error analysis.

## Project Files

- `Midterm_Steam_ML_Notebook.ipynb` - end-to-end Python notebook
- `games.csv` - source Steam games dataset (71,716 rows; download using the link below)
- `Steam_Midterm_Code_and_Results.docx` / `.pdf` - code and results report
- `IDS_K44_Group1_PredictingCommercialSuccess_ProjectProposal1.docx` / `.pdf` - project proposal
- `Midterm Project Presentation.mp4` - final project presentation
- `Code Walkthrough.mp4` - code walkthrough

## Dataset

Download [`games.csv` from Google Drive](https://drive.google.com/file/d/1Z-_tG3NLRs4UAgo4IIR5FcFJmaeiH-v6/view?usp=sharing). Make sure the file is named `games.csv` after downloading. The dataset is hosted externally because of its file size.

The source dataset contains 71,716 Steam games and fields including:

- Name and release date
- Price and peak concurrent users
- Supported languages
- Positive and negative review counts
- Metacritic score and user score
- Genres, categories, tags, platforms, developers, and publishers

The notebook automatically maps these fields and also derives:

- `user_rating_percent` from positive and negative review counts
- `language_count` from supported languages
- `release_year` from the release date
- `platform` from Windows, Mac, and Linux flags
- `log_peak_players` using `log1p` to reduce the effect of extreme peak-player counts

## Methodology

### Target variable

`is_high_success = 1` when `user_rating_percent >= 80`, and `0` otherwise.

`user_rating_percent` is not used as a model input because it directly determines the target.

### Data preparation

- Remove duplicate game titles
- Remove rows with missing price, player, language, year, genre, platform, or rating data
- Clean and convert price values
- Derive a log-scaled peak-player feature
- Separate numeric and categorical features
- Scale numeric features
- One-hot encode genre and platform

### Exploratory and statistical analysis

- Summary statistics
- Class balance
- Correlation heatmap
- Price-versus-rating scatter plot
- Rating-by-genre box plot
- Kruskal-Wallis tests for rating and player-count differences across genres

### Models

1. Majority-class dummy classifier (sanity baseline)
2. Logistic regression (baseline)
3. Random forest classifier with 300 trees (candidate)

The 80/20 train-test split is stratified and reproducible using random seed `42`. Model selection uses stratified 5-fold cross-validation on the training set.

### Evaluation

The notebook reports:

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrices
- False positives and false negatives
- Error rate by genre
- Random-forest feature importances

## Running the Notebook

### Google Colab

1. Upload `Midterm_Steam_ML_Notebook.ipynb`.
2. Upload `games.csv` when prompted.
3. Select **Runtime > Run all**.

The notebook detects the CSV columns automatically.

### Local Jupyter

Install the required packages:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn jupyter
```

Place `games.csv` in the same directory as the notebook, then set this configuration value in the notebook:

```python
FILE = "games.csv"
```

Start Jupyter and run the notebook:

```bash
jupyter notebook Midterm_Steam_ML_Notebook.ipynb
```

To run all cells, use **Run > Run All Cells**.
