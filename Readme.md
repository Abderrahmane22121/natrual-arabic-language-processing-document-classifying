# Arabic Book Classification

This project focuses on the thematic classification of Arabic books using Natural Language Processing (NLP). It explores different text representation methods and machine learning classifiers to categorize books by topic.

## Project Structure

```text
arabic-book-classification/
│
├── data/
│   ├── raw/              # Original collected books and data
│   ├── processed/        # Cleaned and preprocessed data
│   └── corpuses          # Structured book dataset
│
├── notebooks/
│   ├── exploration.ipynb # Data exploration and analysis
│   └── experiments.ipynb # Experiments with different techniques and approaches
│
├── src/
│   ├── collection/       # Scripts for collecting Arabic books
│   ├── preprocessing/    # Text cleaning and preprocessing
│   ├── representations/  # Text representation methods (BoW, TF-IDF, Word2Vec, etc.)
│   ├── classifiers/      # Machine learning classification models
│   ├── evaluation/       # Model evaluation and comparison
│   └── visualization/    # Result visualization
│
└── app/
    └── streamlit_app.py  # Streamlit application
```

## Directory Description

- **data/**: Contains the collected book data, including raw and processed versions as well as the final datasets of different document representation methods.
- **notebooks/**: Used for exploring different techniques, testing approaches, experimenting with code, and analyzing results before final implementation.
- **src/**: Contains the finalized and reusable Python implementations of the project. Code developed and validated in the notebooks is organized here as the final project components.
- **app/**: Contains the Streamlit application used to interact with the corpus and display results.
