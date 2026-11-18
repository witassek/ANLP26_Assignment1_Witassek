# import basic python library pandas for dataframe usage
# spacy for NLP tasks and feature engineering preparation (lemmatization, tagging, stemming, ...)
# counter for automated counting operations
# unicode for data recognition
import pandas as pd
import re
import unicodedata
import spacy
from spacy.tokens import Doc
from collections import Counter

import matplotlib.pyplot as plt
from model.naivebayes import NaiveBayes, features1, features2
from model.logreg import LogReg, featurize
from evaluation import accuracy, f_1


def train_smooth(train_data, test_data, feature_function=None, output_name: str | None = "naive_bayes_smoothing"):
    ######################### STUDENT SOLUTION #########################
    # train_data contains (token list, reference label) tuples for the basic model,
    # or (document dictionary, reference label) tuples for a feature variant;
    # test_data contains the corresponding test-feature lists and reference labels;
    # feature_function returns model parameters for a feature variant, or is None for basic training;
    # generate 19 logarithmically spaced smoothing values from 0.001 to 1000
    smoothing_values = [10 ** (-3 + 6 * step / 18) for step in range(19)]
    # list for accuracy scores per model evaluation, entry position encodes order of k values
    accuracy_scores = []
    # dictionary mapping each reference label to its list of F1 scores;
    # entry positions in each list encode the same order of k values
    f1_scores = {label: [] for tokens, label in test_data}
    # model evaluation for each smoothing value k
    for k in smoothing_values:
        # train the basic classifier directly, or retrieve the feature variants learned parameters;
        # both paths use the current k and training data only
        if feature_function is None:
            classifier = NaiveBayes.train(train_data, k=k)
        else:
            classifier = NaiveBayes(*feature_function(train_data, k=k))
        # evaluate on test data and retain the results in the lists
        accuracy_scores.append(accuracy(classifier, test_data))
        # retrieve all class-specific F1 values and append each to the corresponding class-specific score list
        class_scores = f_1(classifier, test_data)
        for label, score in class_scores.items():
            f1_scores[label].append(score)

    # plot evaluation scores with a logarithmic k-axis
    #  create figure object
    plt.figure(figsize=(8, 4.5))
    # plot accuracy against smoothing values on log axis
    plt.semilogx(smoothing_values, accuracy_scores, "o-", color="#2563A6", linewidth=1.5, markersize=3, label="Accuracy")
    # plot one F1 curve per reference class against smoothing values on log axis
    for label, scores in f1_scores.items():
        plt.semilogx(smoothing_values, scores, "o-", linewidth=1.5, markersize=3, label=f"F1 ({label})")

    plt.xlabel("Smoothing parameter k")                     # create x-axis label
    plt.ylabel("Score")                                     # create y-axis label
    plt.title("Naive Bayes: Effect of Additive Smoothing")  # create title
    plt.ylim(0, 1)                                          # show the full score range
    plt.grid(axis="y", alpha=0.3)                           # add horizontal reference lines
    plt.legend(frameon=False)                               # create legend without border
    plt.tight_layout()                                      # adjust spacing to fit figure contents
    if output_name is not None:
        plt.savefig(f"{output_name}.png", dpi=300)          # save current models evaluation plot
    plt.close()                                             # close figure object

    # pack data in pandas dataframe;
    # each row contains one k value, its corresponding accuracy and one F1 value per reference class
    results = pd.DataFrame({
        "k": smoothing_values,
        "accuracy": accuracy_scores,
        **{f"f1_{label}": scores for label, scores in f1_scores.items()}
    })
    # save current models evaluation table
    # feature-variant tables are returned and combined in naive_bayes_features.csv
    if output_name is not None:
        results.to_csv(f"{output_name}.csv", index=False)
    # return the dataframe
    return results
    ####################################################################


def normalize_unigrams(data, nlp):
    """
    Converts labelled documents into normalized text and unigram representations.

    Args:
        data: A list of (token list, reference label) tuples.
        nlp: The loaded English spaCy pipeline for tagging and lemmatization,
            optionally including dependency parsing.

    Returns:
        A list of (document dictionary, reference label) tuples.
        Each dictionary contains aligned tokens, selected lemma keys,
        general / fine-grained tags and available dependency relations.
        Selected lemma keys include shared markers and None for filtered positions.
    """
    ######################### STUDENT SOLUTION #########################
    # data is list[tuple[list[str], str]]; each tuple contains one tweet tokenized
    # by NLTKs TweetTokenizer with default settings and its reference label;
    # ordinary sentence punctuation is separated from adjacent words ("Hello, world!" -> ["Hello", ",", "world", "!"]);
    # whitespace is not returned; punctuation and symbols within recognized units remain attached ("don't", "@BMX");
    # typographic apostrophes can be separated tokens ("don’t" -> ["don", "’", "t"]);

    # 1. define recognition rules and model selections
    # an @ followed by one or more ASCII letters, digits or underscores;
    # later used in mention pattern (account references) identification and classification
    mention_pattern = re.compile(r"@[A-Za-z0-9_]+")
    # a # followed by one or more Unicode word characters, including letters, digits and underscores;
    # hashtags can express topical stance and are therefore retained;
    # later used for identification and classification of hashtag patterns
    hashtag_pattern = re.compile(r"#\w+")
    # one or more digits or selected numeric signs and separators with at least one digit required;
    # different number-like forms share one marker because exact formats / values are not retained as features;
    # later used for identification and classification of complete number-like tokens
    number_pattern = re.compile(r"(?=.*\d)[\d.,:/+%‰-]+")
    # Unicode word characters, apostrophes, hyphens and periods;
    # later combined with a letter check to select ordinary words, contractions,
    # compounds, abbreviations and specific alphanumeric forms;
    # underscores are accepted, so a form such as "hate_speech" remains one candidate;
    # the same pattern is used before tokenization and during final feature selection
    lexical_pattern = re.compile(r"[\w'.-]+")

    # 2. define character mappings and token selections for normalization and filtering
    # map the apostrophe variants to the straight apostrophe "'";
    # later used to give words and contractions with these variants the same spelling
    apostrophe_map = str.maketrans({"’": "'", "ʼ": "'", "＇": "'"})
    # endings that can follow a separately tokenized apostrophe:
    # 't in negation (n't), 's in possessives or contractions of is / has,
    # and 're, 've, 'll, 'd and 'm in contractions of auxiliary verbs;
    # later used to recognize separated apostrophe forms for reconstruction
    endings = {"t", "s", "re", "ve", "ll", "d", "m"}

    # 3. prepare one spaCy Doc per document / tweet and retain its reference label
    # documents is list[tuple[Doc, str]];
    # each entry is (doc, label), where label is the reference class;
    # doc contains the processed tweet as an ordered sequence of spaCy Token objects;
    # apostrophe forms are reconstructed and recognized contractions split into several tokens,
    # while punctuation, URLs and other tokens remain available as context;
    # part-of-speech tags are assigned afterwards to support contextual expansion
    documents = []

    # tokens: list[str] per document; label: reference class (str)
    for tokens, label in data:
        # spelling normalisation of canonically equivalent representations through Unicode NFC;
        # apostrophe_map additionally standardizes the selected apostrophe characters;
        # capitalization is retained for contextual analysis
        tokens = [unicodedata.normalize("NFC", token).translate(apostrophe_map) for token in tokens]

        # list[Doc] containing one Doc per processed token or reconstructed word;
        # ordinary words contain one token, while contractions can contain several tokens
        parts = []
        i = 0
        # iterate over all tokens per document / tweet
        while i < len(tokens):
            # currently processed token
            word = tokens[i]
            # update pointer to the next token
            i += 1
            # a) omit empty tokens
            if not word or word.isspace():
                continue
            # b) reconstruct separated apostrophe forms before English tokenization ["don", "'", "t"] -> "don't"
            while (
                # require word to begin with a letter before attaching an apostrophe ending
                word[:1].isalpha()
                # require both following positions to exist before accessing their contents
                and i + 1 < len(tokens)
                # require the next token to be the standardized apostrophe
                and tokens[i] == "'"
                # require the following token to match a recognized ending
                and tokens[i + 1].lower() in endings
            ):
                # append the apostrophe and ending to the current word string
                word += "'" + tokens[i + 1]
                # advance past both consumed tokens, so they are not processed again
                i += 2

            # c) apply English tokenization (spaCy) to apostrophe forms and tokenizer exceptions;
            # spaCy splits the current apostrophic string "don't" into ["do", "n't"]
            if (
                # select strings containing an apostrophe or listed in spaCy tokenizer exceptions
                # ("cannot" -> ["can", "not"])
                ("'" in word or word in nlp.tokenizer.rules)
                # require the entire string to match the permitted lexical characters
                and lexical_pattern.fullmatch(word)
                # require at least one letter (excluding standalone punctuation)
                and any(char.isalpha() for char in word)
            ):
                # returns the resulting tokens / parts as Doc
                part = nlp.make_doc(word)
            else:
                # create a corresponding one-token Doc preserving the supplied text and boundary
                part = Doc(nlp.vocab, words=[word])
            # append the one-token or multi-token Doc to the list[Doc] for the current document
            parts.append(part)

        # d) combine the list[Doc] for the current document into one complete Doc;
        # preserve token order and boundaries ["I"], ["do", "n't"], ["agree"] -> Doc["I", "do", "n't", "agree"];
        # attrs=["NORM"] preserves tokenizer expansions while retaining the original surface text;
        # create an empty Doc when no input tokens remains
        doc = (Doc.from_docs(parts, attrs=["NORM"], ensure_whitespace=True) if parts else Doc(nlp.vocab))
        # append the (Doc, str) tuple to documents
        documents.append((doc, label))

    # 4. identify contextual contraction readings and construct the expanded documents from them
    # disable parsing, entity recognition and lemmatization for this preliminary analysis;
    # retain tagging and its associated components to distinguish possession and verb forms
    preliminary_disabled = [name for name in ("parser", "ner", "lemmatizer") if name in nlp.pipe_names]
    # list[tuple[Doc, str]] containing the expanded token texts and original labels;
    # these documents will receive their final tags, lemmas and available dependency relations after expansion!
    expanded_documents = []

    # apply preliminary tagging with the complete original document available as context
    for doc, label in nlp.pipe(documents, disable=preliminary_disabled, as_tuples=True):
        # list[str] collecting the actual spellings for the expanded document;
        # punctuation, resource references and token order remain available for final analysis
        words = []
        # iterate over the contextually tagged tokens of the current document
        for token in doc:
            # select the current token spelling, which is retained unless an expansion applies
            word = token.text
            # token.norm_ contains a separate normalized spelling, while token.text still
            # contains the surface form; available expansions are selected in d);
            # the following branch handles "'s" / "'d" as their NORM spellings remain unresolved by spacy

            # a) identify ambiguous contraction parts without a tokenizer-provided expansion;
            if token.lower_ in {"'s", "'d"} and token.norm_.lower() == token.lower_:
                # token object containing the next relevant grammatical form for case distinction, or None if absent;
                # the selection serves as local heuristic for disambiguation of contractions
                next_token = None
                # inspect the following positions in the current document
                for candidate in doc[token.i + 1:]:
                    # stop the search at the first punctuation token;
                    # expansion selection continues below
                    if candidate.is_punct:
                        break
                    # skip whitespace, adverbs and particles, which can occur between
                    # the contraction and the following grammatical form;
                    # continue moves to the next candidate without selecting the current one
                    if candidate.is_space or candidate.pos_ in {"ADV", "PART"}:
                        continue
                    # select the first token remaining after these exclusions;
                    # its word class can identify a verb, adjective or noun following the contraction;
                    # the checks below use this information to distinguish auxiliary / possessive readings
                    next_token = candidate
                    # stop after selecting this nearest candidate
                    break

                # identify a following verbal participle from its contextual tags;
                # VBG marks an -ing participle, VBN a past participle;
                # VERB / AUX excludes a participle-shaped adjective or nominal gerund
                verbal_participle = (next_token is not None and next_token.pos_ in {"VERB", "AUX"}
                                     and next_token.tag_ in {"VBG", "VBN"})
                # identify the past-participle subset for perfect auxiliary constructions
                past_participle = (verbal_participle and next_token.tag_ == "VBN")

                # b) distinguish possessive "'s", "has" and "is"
                if token.lower_ == "'s":
                    # retain a possessive analysis unless a following
                    # verbal participle supplies evidence for an auxiliary reading
                    if token.tag_ == "POS" and not verbal_participle:
                        # preserve the possessive ending for final annotation and feature selection
                        word = token.text
                    # select perfect "has" before a verbal past participle
                    elif past_participle:
                        # replace the contraction part with the actual word "has";
                        # passive constructions can be misclassified by this heuristic
                        word = "has"
                    else:
                        # use "is" for progressive, adjectival and other remaining readings;
                        # default when contextual evidence is insufficient
                        word = "is"

                # c) distinguish perfect "'d" as "had" from modal "'d" as "would"
                else:
                    # a following verbal past participle supports perfect "had"
                    if past_participle:
                        # replace the contraction part with the actual word "had"
                        word = "had"
                    else:
                        # use "would" before other forms, including base-form verbs;
                        # default when contextual evidence is insufficient
                        word = "would"

            # d) apply available tokenizer expansions to the remaining lexical forms
            elif (
                # require the current token to match the permitted lexical characters
                lexical_pattern.fullmatch(word)
                # require at least one letter
                and any(char.isalpha() for char in word)
                # require a spelling change beyond capitalization
                and token.norm_.lower() != token.lower_
            ):
                # the selected spelling becomes actual token text when the new Doc is constructed
                # exmaples: "n't" -> "not", "ca" -> "can", "'re" -> "are", "'ve" -> "have", "'s" in "let's" -> "us"
                word = token.norm_
            # append the selected spelling for the current token position;
            # tokens without an applicable expansion retain their current spelling
            words.append(word)

        # create a new Doc with the selected words as actual token texts;
        # this is the normalized text representation, with preliminary tags discarded;
        # final analysis will therefore process the normalized and expanded words / documents
        expanded_documents.append((Doc(nlp.vocab, words=words), label))

    # 5. annotate expanded documents and retain their compact parallel representations
    # each document dictionary contains normalized tokens, selected lemma keys, tags and parser relations;
    # all lists refer to the same expanded token positions;
    # shared markers replace unsuitable lexical identities in the lemma-key list;
    # normalized_data is list[tuple[dict, str]];
    # each tuple contains one document dictionary and its reference label:
    # {"tokens": list[str], "lemmas": list[str | None], "pos": list[str],
    # "tags": list[str], "dependencies": list[tuple[str, int]]}
    normalized_data = []
    # check whether the parser is present in the enabled pipeline components
    parser_available = "parser" in nlp.pipe_names
    # retain capitalization as a cue for contextual analysis;
    # final feature selection lowercases lemma keys without changing the stored token text
    # disable entity recognition while retaining the other enabled analysis components
    final_disabled = [name for name in ("ner",) if name in nlp.pipe_names]

    # apply spaCy analysis to each complete expanded document;
    # tags, lemmas and available dependency relations refer to the expanded tokens and their positions
    for doc, label in nlp.pipe(expanded_documents, disable=final_disabled, as_tuples=True):
        # list[str | None] containing one selected lemma key per expanded token position;
        # lexical tokens contribute lowercase lemmas, structured forms contribute shared markers or punctuation;
        # None marks positions excluded from the unigram representation;
        lemmas = [None] * len(doc)
        # iterate over all annotated token objects in the current document
        for token in doc:
            # process current token as string
            word = token.text
            # a) identify URL forms through spaCy
            if token.like_url:
                # replace the specific address with a shared URL marker
                unigram = "__url__"
            # b) identify email forms through spaCy
            elif token.like_email:
                # replace the specific address with a shared email marker
                unigram = "__email__"
            # c) require the complete token to match the mention pattern
            elif mention_pattern.fullmatch(word):
                # replace the account name with a shared mention marker
                unigram = "__mention__"
            # d) require the complete token to match the hashtag pattern
            elif hashtag_pattern.fullmatch(word):
                # remove the hashtag and lowercase the retained content
                unigram = word[1:].lower()
            # e) require the complete token to match the number-like pattern
            elif number_pattern.fullmatch(word):
                # replace the specific value / format with a shared number marker
                unigram = "__number__"
            # f) retain tokens analysed as punctuation, excluding possessive endings;
            # possessive "'" must reach f) so it can share the possession key with "'s"
            elif (token.is_punct or token.pos_ == "PUNCT") and token.tag_ != "POS":
                # retain the actual punctuation string as its feature identity;
                # standalone hyphens and dashes remain punctuation tokens, while hyphens
                # within supplied lexical tokens remain part of those tokens;
                # the aligned position remains available for later bigram selection
                unigram = word

            # g) select possessive endings and lexical candidates
            elif (
                # retain possessive endings even without letters;
                # otherwise require a permitted lexical spelling containing at least one letter
                token.tag_ == "POS" or (lexical_pattern.fullmatch(word) and any(char.isalpha() for char in word))
            ):
                # auxiliary "'s" readings are already expanded;
                # possessive endings are deliberately retained;
                # unify possessive "'s" and plural possessive "'" under the same selected key
                if token.tag_ == "POS":
                    unigram = "'s"
                else:
                    # select the lemma assigned to the expanded word in the complete document;
                    # fall back to its text if no lemma was assigned;
                    # lowercase the result to unify capitalization in the model input
                    unigram = (token.lemma_ or word).lower()

            # h) remaining forms include symbols and unsupported mixed strings that failed the preceding selections
            else:
                # retain None at the current lemma-key position;
                # the corresponding token text, tags and parser relation remain available
                continue
            # store the selected lemma / generalized key / punctuation identity at its expanded token position;
            # repeated keys remain separate entries, preserving their occurrence frequencies;
            # every selected key stays aligned with its token, tags and parser relation
            lemmas[token.i] = unigram

        # construct one compact dictionary per document;
        # tokens retains the normalized text as an ordered token list, including punctuation;
        # lemmas contains selected lemmas, generalized keys, punctuation identities or None;
        # generalizations are selected by token form (overruling spacy selections)
        document_data = {
            # normalized / expanded token spellings, retaining capitalization and filtered positions
            "tokens": [token.text for token in doc],
            # aligned model keys; None marks positions excluded from this representation
            "lemmas": lemmas,
            # general word classes and grammatical tags
            "pos": [token.pos_ for token in doc],
            "tags": [token.tag_ for token in doc],
            # dependency relation and head index per token
            # head indices address positions in these same lists, including filtered positions;
            # None means parsing was unavailable
            "dependencies": ([(token.dep_, token.head.i) for token in doc] if parser_available else None)
        }
        # append the document dictionary and unchanged reference label
        normalized_data.append((document_data, label))
    # return list[tuple[dict, str]] in original document order;
    # downstream feature selection uses the non-None keys for unigram counting;
    # aligned positions retain punctuation boundaries and access to tags and parser relations
    return normalized_data
    ####################################################################


def prepare_features(data, bigrams=False, train_data=None):
    """
    Converts prepared documents into presence-based model features.

    Args:
        data: A list of (document dictionary, reference label) tuples.
        bigrams: Whether to prefer supported adjacent pairs over individual keys.
        train_data: Reference training documents for selecting supported bigrams.

    Returns:
        A list of (feature list, reference label) tuples.
    """
    ######################### STUDENT SOLUTION #########################
    # bigrams = True selects supported pairs instead of retaining both constituent unigram positions;
    # bigrams = False retains individual keys only;
    # train_data supplies a bigram sepcific training reference when data contains test documents;
    # train_data = None uses data itself as the reference (used in training);

    # retains one feature list and the original label per document;
    # unigram keys are str; bigram keys are tuple(str, str)
    prepared_data = []
    # set(tuple(str, str)) containing unique supported training bigrams (vocabulary);
    # determines which pairs can replace their individual unigram positions
    bigram_vocabulary = set()
    # determine supported pairs only when preparing the bigram variant
    if bigrams:
        # use data itself for training preparation, or the supplied training reference for test preparation;
        # the same training documents therefore determine eligible pairs in both cases
        # passing test documents without train_data would instead select pairs from test support and must be avoided;
        # list[tuple(dict, str)] containing the documents used to count pair support
        reference_data = data if train_data is None else train_data
        # counter maps each candidate pair to its supporting training-document count
        bigram_counts = Counter()
        # retrieve each training document dictionary and its reference label
        for document, label in reference_data:
            # list[str | None] containing selected keys in expanded token order;
            # strings contain lemmas, shared markers or retained punctuation;
            # None marks a position excluded during normalization, preserving its place in the sequence
            keys = document["lemmas"]
            # set(tuple(str, str)) collects each candidate pair once per document;
            # repeated occurrences in one document cannot increase its document support (presence based)
            document_bigrams = set()
            # retrieve keys at neighbouring positions as candidate pairs;
            # zip pair keys with its one-position-shifted sequence, excluding only the final unpaired position;
            # positions refer to the normalized / expanded sequence, not to the original tweet tokenization
            for left, right in zip(keys, keys[1:]):
                # CHANGED! require both neighbouring positions to contain retained keys;
                # these keys can still represent words, markers or punctuation;
                # a pair containing an excluded None position is not added;
                # because None positions remain in keys, words on their two sides are not paired
                if left is not None and right is not None:
                    # require at least one letter or digit in each key;
                    # words and shared markers qualify, while punctuation-only keys do not;
                    # punctuation positions remain in keys (no false pair creation)
                    if any(char.isalnum() for char in left) and any(char.isalnum() for char in right):
                        # add the ordered pair as a candidate bigram;
                        # the set retains one entry even if the same pair occurs repeatedly in this document
                        document_bigrams.add((left, right))
            # pass the documents unique candidate pairs to counter;
            # increase each pairs count by 1 (counts measure supporting documents rather than token occurrences);
            # support is counted across all reference classes without using labels to select pairs
            bigram_counts.update(document_bigrams)
        # retain pairs supported by at least two different training documents (robustness);
        # support selection depends on training observations, not on smoothing parameter k;
        # construct set(tuple(str, str)) from the counters qualifying keys;
        # candidates below the threshold cannot replace unigram positions during subsequent feature selection
        bigram_vocabulary = {bigram for bigram, count in bigram_counts.items() if count >= 2}

    # data is list[tuple(dict, str)] returned by normalize_unigrams();
    # each document dictionary maps names to their parallel annotation lists:
    # {"tokens": list[str], "lemmas": list[str | None], "pos": list[str],
    # "tags": list[str], "dependencies": list[tuple(str, int)] | None};
    # each dependency tuple contains a relation label and its head position
    # iterate over the documents and their corresponding labels
    for document, label in data:
        # list[str | None] in expanded token order;
        # punctuation is retained, while excluded positions contain None
        keys = document["lemmas"]
        # set(str | tuple(str, str)) collects unique model features for the current document;
        # None is excluded, while punctuation and shared markers remain unigram features
        features = {key for key in keys if key is not None}
        # replace the initial unigram selection with all supported adjacent bigrams;
        # retain individual keys only at positions not covered by any selected bigram;
        # the unigram-only variant retains the existing selection unchanged
        if bigrams:
            # initialize empty set for choosing bigrams and unigram fallback keys
            features = set()
            # set(int) containing positions covered by at least one selected bigram;
            # positions refer to the normalized / expanded key sequence of the current document
            covered_positions = set()
            # retrieve each adjacent pair and its left position i;
            # the right position is i+1, and overlapping pairs are examined separately
            for i, (left, right) in enumerate(zip(keys, keys[1:])):
                # require the pair to belong to the supported training vocabulary;
                # eligible pairs already exclude None and punctuation-only endpoints
                if (left, right) in bigram_vocabulary:
                    # add the ordered pair once, even if it occurs repeatedly in this document
                    features.add((left, right))
                    # mark both positions as covered without preventing their use in another bigram;
                    # this prevents only their additional representation as individual unigrams
                    covered_positions.update((i, i + 1))
            # examine every normalized / expanded position for unigram fallback
            for i, key in enumerate(keys):
                # require a retained key whose position belongs to no selected bigram;
                # excluded None positions do not contribute, while punctuation remains eligible as an unigram
                if key is not None and i not in covered_positions:
                    # add the uncovered key once as an unigram feature
                    features.add(key)
        # convert the set into a reproducibly ordered list for train(), predict() and evaluation;
        # sorting occurs after pair extraction and therefore changes no bigram boundaries, while types are retained
        prepared_data.append((sorted(features, key=repr), label))
    # return list[tuple(list[str | tuple[str, str]], str)];
    # each feature occurs once per document, the original reference label is retained
    return prepared_data
    ####################################################################


def train_feature_eng(train_data, test_data, vary_smoothing=False):
    ########################### STUDENT SOLUTION ########################
    # train_data and test_data are lists of (token-list[str], reference-label: str) tuples;
    # load the english pipeline once for normalization, tagging, lemmatization and parsing
    nlp = spacy.load("en_core_web_sm", exclude=["ner"])
    # transform each training document into (document dictionary, reference label);
    # dictionaries retain aligned tokens, selected lemma keys, tags and parser relations;
    # document["lemmas"] contains lowercase lemmas, generalized markers, punctuation or None
    normalized_train = normalize_unigrams(train_data, nlp)
    # apply the same normalization to the test documents for canonical matching of word forms;
    # applies the existing rules and pretrained spaCy pipeline without fitting either to the test set;
    # test labels remain unchanged and are used only for evaluation;
    # classifier vocabulary and class probabilities are learned from normalized_train only
    normalized_test = normalize_unigrams(test_data, nlp)
    # convert the prepared test dictionaries into (feature list, reference label) tuples;
    # list[tuple(list[str], str)] with each selected key occurring once per document
    unigram_test = prepare_features(normalized_test, bigrams=False, train_data=None)
    # convert the prepared test dictionaries into (feature list, reference label) tuples;
    # list[tuple(list[str | tuple(str, str)], str)];
    # determine eligible adjacent pairs from their support in the normalized training documents;
    # select supported bigrams and retain remaining keys as unigram fallback features;
    # positions consumed by overlapping bigrams are not additionally retained as individual unigrams;
    # each selected feature occurs once per document, while reference labels remain unchanged;
    # predict() later ignores selected features absent from the learned classifier vocabulary
    bigram_test = prepare_features(normalized_test, bigrams=True, train_data=normalized_train)
    # train the two feature variants through the same normalized training documents and k = 1;
    # features1 and features2 return parameter tuples used to initialize NaiveBayes();
    # list[tuple(str, NaiveBayes, list)], pairing each name and trained classifier
    # with the corresponding test representation prepared above
    variants = [("Lemma/marker unigrams", NaiveBayes(*features1(normalized_train, k=1)), unigram_test),
                ("Lemma/marker bigrams with unigram fallback", NaiveBayes(*features2(normalized_train, k=1)), bigram_test)]
    # list[dict{str : str | int | float}] collects the result dictionaries;
    # each dictionary contains one variant name, k, accuracy and class-specific F1 values
    rows = []
    # retrieve each variants name, trained classifier and matching test-feature tuples
    for name, classifier, test_features in variants:
        # evaluate predictions on the selected test features against their reference labels
        accuracy_score = accuracy(classifier, test_features)
        # F1 also predicts labels from the test feature lists and compares them with reference labels;
        # each reference class is evaluated as positive against all remaining classes;
        # dict{str : float} mapping each reference class to its own F1 value;
        # these are separate class-specific scores, without averaging across classes
        f1_scores = f_1(classifier, test_features)
        # dictionary containing the feature variant, smoothing value and overall accuracy
        result = {"feature": name, "k": 1, "accuracy": accuracy_score}
        # add one column entry per class-specific F1 value;
        # column names are derived from the returned labels;
        # each value remains associated with the class treated as positive during its calculation
        result.update({f"f1_{label}": score for label, score in f1_scores.items()})
        # append a variants result dictionary to rows
        rows.append(result)
    # construct a dataframe with one row per feature variant and one column per result entry for k = 1
    results = pd.DataFrame(rows)
    # optionally repeat training and evaluation over the same k values as the basic model
    if vary_smoothing:
        # collects one smoothing table per feature variant
        sweep_tables = []
        # retrieve variant name, training function and matching test data
        for name, feature_function, test_features in \
                [("Lemma/marker unigrams", features1, unigram_test),
                 ("Lemma/marker bigrams with unigram fallback", features2, bigram_test)]:
            # train and evaluate the selected variant for each k;
            # returns a dataframe with k, accuracy and one F1 column per reference class
            table = train_smooth(normalized_train, test_features,
                                 feature_function=feature_function, output_name=None)
            # identify the feature variant in every row before combining its table with the other variant
            table.insert(0, "feature", name)
            # retain a variants complete smoothing table
            sweep_tables.append(table)
        # combine both tables into one dataframe containing |k|=19 rows per feature variant
        results = pd.concat(sweep_tables, ignore_index=True)
    # save the evaluation table to CSV
    results.to_csv("naive_bayes_features.csv", index=False)
    # return the evaluation table
    return results
    #####################################################################


def train_logreg(train_data, test_data):
    ########################### STUDENT SOLUTION ########################
    # train_data and test_data are lists of (token-list[str], reference-label: str) tuples per document;
    # use the original tweet tokens as binary word features without additional normalization

    # derive matrices X and Y with one corresponding row per training document;
    # X has shape (#training documents, #training words) with one column per unique training word;
    # X entries indicate whether the corresponding word occurs in the document (1) or not (0);
    # Y has shape (#training documents, #training classes) with alphabetically ordered class columns;
    # each Y row contains 1 at its reference-class column and 0 at all remaining class columns
    X, Y = featurize(train_data)
    # create one logistic-regression classifier configured for 10 complete training-data traversals;
    # the default learning rate eta=0.01 determines the size of each parameter update;
    # weights and biases are created by train() using the feature and class dimensions of X and Y
    classifier = LogReg(num_iter=10)
    # learn one weight per feature-class combination and one bias per class;
    # train() compares predicted class distributions with Y and updates parameters over shuffled document batches;
    # minimize mean cross-entropy with an L2 weight penalty using C=0.1;
    # the learned weights and biases remain stored in classifier for subsequent prediction
    classifier.train(X, Y)
    # derive test matrices and reassign X and Y after training is complete;
    # rows represent test documents;
    # each X column represents the same training word at the same column index as during training;
    # each Y column represents the same reference class at the same column index as during training;
    # X has shape (#test documents, #training words) ignoring words absent from the training vocabulary;
    # Y has shape (#test documents, #training classes) encoding the corresponding reference labels;
    # evaluation below uses these labels directly from test_data rather than decoding Y
    X, Y = featurize(test_data, train_data=train_data)
    # list[str] containing unique training labels in descending alphabetical order (same as in featurize());
    # offensive precedes non-offensive in the column order;
    # each label list position identifies its corresponding reference and prediction index
    classes = sorted({label for tokens, label in train_data}, reverse=True)
    # predict one class-column index per test document using the complete feature matrix;
    # convert the returned one-dimensional numpy array into list[int] without changing document order
    class_indices = classifier.predict(X).tolist()
    # list[str] containing one predicted class label per test document;
    # replace each predicted column index with its training-derived class label;
    # this supplies the label representation expected by the evaluation functions
    predictions = [classes[index] for index in class_indices]
    # evaluate the supplied predicted labels against the reference labels in the test data
    accuracy_score = accuracy(classifier, test_data, predictions=predictions)
    # dict[str, float] maps each reference class to its F1 value without averaging across classes
    f1_scores = f_1(classifier, test_data, predictions=predictions)
    # dictionary containing the feature variant and overall accuracy;
    # these entries form the first columns of one evaluation row, matching the NB table structure
    result = {"feature": "Surface-form unigrams", "accuracy": accuracy_score}
    # add one column entry per class-specific f1 value;
    # column names are derived from the returned labels;
    # each value remains associated with the class treated as positive during its calculation
    result.update({f"f1_{label}": score for label, score in f1_scores.items()})
    # construct a dataframe with one row containing a variants evaluation results
    results = pd.DataFrame([result])
    # save the evaluation table in the project working directory
    results.to_csv("logistic_regression_results.csv", index=False)
    # return the evaluation table for console output and comparison with Naive Bayes
    return results
    #####################################################################
