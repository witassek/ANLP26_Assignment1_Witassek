# ANLP Assignment 1

**Author:** Yvo Witassek  
**Task:** Twitter text classification using Naive Bayes and Logistic Regression.

## Requirements

Note: the complete data is to large for the upload. 

- Python 3.10+
- External Python packages: `numpy`, `pandas`, `matplotlib`, `nltk`, `spacy`
- spaCy English pipeline: `en_core_web_sm`

Install the dependencies in the Python environment used to run the project:

```bash
python -m pip install numpy pandas matplotlib nltk spacy
python -m spacy download en_core_web_sm
```

## Project files

| Path | Purpose |
|---|---|
| `assignment1.py` | Command-line entry point |
| `utils.py` | Dataset loading, tokenization and predefined training/test split |
| `evaluation.py` | Accuracy and class-specific F1 scores |
| `helper.py` | Preprocessing, feature preparation and smoothing |
| `model/naivebayes.py` | Multinomial Naive Bayes: training and prediction, including two feature variants |
| `model/logreg.py` | Softmax logistic regression: training and prediction |
| `data/NAACL_SRW_2016.csv` | Reference annotations |
| `data/NAACL_SRW_2016_tweets.json` | Tweet records |
| `DiscussionReport_Witassek.pdf` | Results, Interpretation and Answers |

## Execution

Run the following commands from the project root directory containing `assignment1.py`, `data/` and `model/`.

### Naive Bayes: complete evaluation

Run the basic Naive Bayes model, its smoothing sweep, and both feature variants across the same smoothing values:

```bash
python assignment1.py --model naive-bayes --test_smooth --feature_eng
```

The smoothing sweeps evaluate 19 logarithmically spaced values from `0.001` to `1000`, including `k = 1`.

#### Individual Naive Bayes experiments

Basic model with default smoothing `k = 1`:

```bash
python assignment1.py --model naive-bayes
```

Basic model and its smoothing sweep:

```bash
python assignment1.py --model naive-bayes --test_smooth
```

Basic model and both feature variants at `k = 1`:

```bash
python assignment1.py --model naive-bayes --feature_eng
```

### Logistic regression

Train and evaluate logistic regression using 10 epochs, the default learning rate `0.01`, L2 regularization coefficient `0.1` and mini-batches of at most 100 documents:

```bash
python assignment1.py --model logreg
```

## Output files

| File | Contents |
|---|---|
| `naive_bayes_smoothing.png` | Accuracy and class-specific F1 curves for the basic NB model |
| `naive_bayes_smoothing.csv` | Results for basic NB across smoothing values |
| `naive_bayes_features.csv` | Results for both NB feature variants across smoothing values |
| `logistic_regression_results.csv` | Logistic regression evaluation results |

## Model configurations

### Basic Naive Bayes 

Implementation of a Naive Bayes classifier supporting arbitrary class labels, a training-derived vocabulary, additive smoothing and prediction using log probabilities.

The implementation uses a multinomial model over the original NLTK TweetTokenizer tokens. Its features are individual surface-form tokens without the additional normalization used in the two engineered variants. Class-specific feature counts include every token occurrence, so repeated tokens contribute repeatedly during both training and prediction.

- Class priors are estimated from training-document frequencies.
- Conditional token probabilities use additive smoothing.
- Prediction adds conditional token log probabilities to each class log prior.
- Tokens absent from the training vocabulary are ignored.

The following variants change its input features while retaining the same Naive Bayes training and prediction implementation.

### Feature 1: lemma/marker unigrams 

This variant replaces the basic models surface-form occurrence counts with presence-based normalized lemma/marker unigrams. Normalization combines selected spelling and grammatical variants, while presence-based counting limits each selected feature to one contribution per document.

The preprocessing pipeline normalizes Unicode and apostrophe variants, expands contractions, and derives lowercase contextual lemmas.

- URLs, emails, mentions and number-like forms receive shared markers.
- Possessive endings share a key.
- Punctuation and articles are retained.
- Unsupported forms are excluded.
- Each selected feature contributes at most once per document.

### Feature 2: lemma/marker bigrams with unigram fallback 

This variant uses the same prepared representation and presence-based counting as Feature 1, but changes feature selection: supported adjacent pairs replace the individual unigram contributions at their covered positions. Unigrams remain only where no selected pair covers the position.

- Adjacent pairs require support from at least two different training documents.
- All supported adjacent pairs are retained, including overlapping pairs.
- Individual unigram keys are retained only at positions not covered by a selected pair.
- Punctuation remains a unigram feature and prevents pairs across its position.
- Excluded positions also prevent pairs across them.
- Each selected feature contributes at most once per document.
- Bigrams and the selected unigram fallbacks share one smoothed multinomial vocabulary.

The same training-derived bigram selection is applied to test documents.
