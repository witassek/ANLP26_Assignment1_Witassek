# basic python libraries / functions for automated counting operations and log computation
from collections import Counter
from math import log


class NaiveBayes(object):
    ######################### STUDENT SOLUTION #########################
    def __init__(self, classes, vocabulary, log_prior, log_likelihood):
        """Initialises a new classifier."""
        self.classes = classes
        self.vocabulary = vocabulary
        self.log_prior = log_prior
        self.log_likelihood = log_likelihood
        pass
    ####################################################################

    def predict(self, x):
        """Predicts the class for a document.

        Args:
            x: A document, represented as a list of words.

        Returns:
            The predicted class, represented as a string.
        """
        ################## STUDENT SOLUTION ########################
        # x is one document as list[str];
        # dict maps class labels to class log prior and conditional token log probabilities (document log likelihood)
        scores = {}
        for label in self.classes:
            # initialize the class score with class prior log P(c)
            scores[label] = self.log_prior[label]
            # consider conditional token log probabilities in current document
            for word in x:
                # include only training-vocabulary tokens;
                # unknown words are ignored;
                # repeated tokens contribute per occurrence
                if word in self.vocabulary:
                    # add the conditional token probability log P(word | c) from the class-specific token dictionary;
                    # accumulate log token evidence through summation to attain the document log likelihood
                    scores[label] += self.log_likelihood[label][word]

        # select and return document class label from maximum combined log score (equal scores -> first key in dict)
        # in case of empty documents or only unknown tokens priors decide
        return max(scores, key=scores.get)
        ############################################################

    @classmethod
    def train(cls, data, k=1):
        """Train a new classifier on training data using maximum
        likelihood estimation and additive smoothing.

        Args:
            cls: The Python class representing the classifier.
            data: Training data.
            k: The smoothing constant.

        Returns:
            A trained classifier, an instance of `cls`.
        """
        ##################### STUDENT SOLUTION #####################
        # intercept errors for data and smoothing specification
        if len(data) == 0:
            raise ValueError("Cannot train on an empty dataset.")
        if k < 0:
            raise ValueError("The smoothing parameter k must be non-negative.")

        # k is the amount added to every class-specific token count;
        # counts label occurrences over documents (tuples) in data as Counter({"offensive": x, "non-offensive": y})
        document_counts = Counter(label for tokens, label in data)
        # extract the unique label list from counter keys as model classes
        classes = list(document_counts.keys())
        # set for global unique token occurrences
        vocabulary = set()
        # empty counter object which maps word occurrences to counts per model class
        word_counts = {label: Counter() for label in classes}

        # data is a list of training documents / tuples (token-list[str], reference-label: str);
        for tokens, label in data:
            # observed tokens per document are added to the overall vocabulary (unique tokens only) and
            # the corresponding class-specific token counters (absolute occurrence frequencies)
            vocabulary.update(tokens)
            word_counts[label].update(tokens)

        # dictionary of class labels mapped to log P(c) (relative document frequencies), where P(c) is the
        # class probability before considering document tokens (initial prediction score)
        log_prior = {}
        # nested dictionary of class labels mapped to tokens and their log P(w | c), where the conditional probability
        # P(w | c) is the token probability given a class (estimated from smooothed class-specific token-frequencies)
        log_likelihood = {}

        # calculate class log probabilities and conditional token log probabilities for each model class
        for label in classes:
            # divide the class document count by the total document count to estimate P(c)
            # its logarithm is stored under the class label as the initial score for predicting new documents
            log_prior[label] = log(document_counts[label] / len(data))
            # select the class-specific token counter as Counter({token: occurrence count})
            counts = word_counts[label]
            # sum class-specific token counts and add k per global vocabulary-token (smoothing);
            # the denominator normalizes the smoothed counts for calculating P(w | c)
            denominator = sum(counts.values()) + k * len(vocabulary)
            # intercept division by zero for a class without tokens and smoothing
            if vocabulary and denominator == 0:
                raise ValueError("A class without tokens requires positive smoothing.")

            # dictionary of tokens mapped to log P(w | c) for the current class
            log_likelihood[label] = {}
            for word in vocabulary:
                # compute smoothed conditional token probability P(w | c) for the current class / label
                probability = (counts[word] + k) / denominator
                # store conditional probability log P(w |c) under token and class label
                # missing values are written as '-inf'
                log_likelihood[label][word] = (log(probability) if probability > 0 else float("-inf"))

        # return a classifier initialized with the classes, vocabulary and learned log probabilities;
        # log_prior stores each classes log probability before considering document tokens;
        # log_likelihood stores each vocabulary tokens log probability given each class;
        # prediction later adds the relevant token log probabilities to each classes log prior
        # and selects the class with the highest resulting score
        return cls(classes, vocabulary, log_prior, log_likelihood)
        ############################################################


def features1(data, k=1):
    """
    Your feature of choice for Naive Bayes classifier.

    Args:
        data: Training data.
        k: The smoothing constant.

    Returns:
        Parameters for Naive Bayes classifier, which can
        then be used to initialize `NaiveBayes()` class
    """
    ###################### STUDENT SOLUTION ##########################
    # prevents circular imports
    from helper import prepare_features
    # data is list[tuple(dict, str)] produced by normalize_unigrams();
    # each dictionary contains:
    # {"tokens": list[str], "lemmas": list[str | None], "pos": list[str], "tags": list[str],
    # "dependencies": list[tuple(str, int)] | None};
    # these lists refer to the same expanded token positions;
    # document["lemmas"] contains lowercase lemmas, shared markers, punctuation or None;
    # select its non-None keys and retain each key once per document;
    # list[tuple(list[str], str)]
    unigram_data = prepare_features(data)
    # estimate class log priors and add-k-smoothed conditional unigram log probabilities;
    # unique keys per document make the unigram counts measure supporting documents
    classifier = NaiveBayes.train(unigram_data, k=k)
    # return the learned parameters in the order expected by classifier;
    # log_prior supplies the initial class scores, while log_likelihood supplies the
    # class-specific evidence added once per known unigram during presence-based prediction
    return classifier.classes, classifier.vocabulary, classifier.log_prior, classifier.log_likelihood
    ##################################################################


def features2(data, k=1):
    """
    Your feature of choice for Naive Bayes classifier.

    Args:
        data: Training data.
        k: The smoothing constant.

    Returns:
        Parameters for Naive Bayes classifier, which can
        then be used to initialize `NaiveBayes()` class
    """
    ###################### STUDENT SOLUTION ##########################
    # prevents circular imports
    from helper import prepare_features
    # list[tuple(list[str | tuple(str, str)], str)];
    # each list contains unique supported bigram keys and unigram fallback keys;
    # prepare_features selects pairs supported by at least two training documents;
    # each candidate pair contributes at most one support count per training document;
    # positions covered by any selected bigram are not additionally retained as individual unigrams;
    # reference labels remain paired with their corresponding document feature lists
    bigram_data = prepare_features(data, bigrams=True)
    # train one multinomial NB model directly on the selected features;
    # each selected feature contributes once per document to its class-specific count;
    # estimate conditional feature probabilities with additive smoothing k
    classifier = NaiveBayes.train(bigram_data, k=k)
    # return the learned parameters in expected classifier order;
    # log_prior supplies the initial class scores, while log_likelihood supplies the
    # class-specific evidence added once per known selected unigram or bigram during prediction
    return classifier.classes, classifier.vocabulary, classifier.log_prior, classifier.log_likelihood
    ##################################################################
