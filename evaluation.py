

def accuracy(classifier, data, predictions=None):
    """Computes the accuracy of a classifier on reference data.

    Args:
        classifier: A classifier.
        data: Reference data.
        predictions: Optional predicted labels in the same document order as data.

    Returns:
        The accuracy of the classifier on the test data, a float.
    """
    ######################### STUDENT SOLUTION #########################
    # data is a list of tuples (token list, reference label)
    if len(data) == 0:
        return float("nan")
    # prepare one prediction list before comparing predictions with reference labels;
    # predictions = None requires document-wise classifier calls / retains the existing document-wise classifier calls;
    if predictions is None:
        # list[str] containing one predicted class label per document in data order
        predicted_labels = [classifier.predict(tokens) for tokens, gold_label in data]
    else:
        # retain the supplied predicted labels as a list[str] in their existing document order;
        # no classifier calls are required when predictions have already been calculated
        predicted_labels = list(predictions)
    # require one supplied prediction per reference document
    if len(predicted_labels) != len(data):
        raise ValueError("Predictions and reference data must contain the same number of documents.")

    # counter for correct predictions
    correct = 0
    # retrieve each reference document together with its already prepared predicted label;
    # zip pairs of corresponding list positions, preserving document order
    for (tokens, gold_label), predicted_label in zip(data, predicted_labels):
        # increase count for matching predictions
        if predicted_label == gold_label:
            correct += 1
    # return the accuracy value as correct data over observed data
    return correct / len(data)
    ####################################################################


def f_1(classifier, data, predictions=None):
    """Computes the F_1-score of a classifier on reference data.

    Args:
        classifier: A classifier.
        data: Reference data.
        predictions: Optional predicted labels in the same document order as data.

    Returns:
        The F_1-scores of the classifier on the test data,
        a dictionary mapping reference labels to floats.
    """
    ######################### STUDENT SOLUTION #########################
    # data is a list of tuples (list[str], str)
    if len(data) == 0:
        return {}

    # retrieve unique reference labels in order of first occurrence
    labels = dict.fromkeys(gold_label for tokens, gold_label in data)
    # predictions = None retains the existing document-wise classifier calls;
    # require one supplied prediction per reference document
    if predictions is not None and len(predictions) != len(data):
        raise ValueError("Predictions and reference data must contain the same number of documents.")
    # calculate document-wise predictions only when no prediction list was supplied;
    # otherwise retain the supplied list[str] in its existing document order
    if predictions is None:
        # make and retain predictions for each document
        predictions = [classifier.predict(tokens) for tokens, gold_label in data]
    # dictionary mapping each reference label to its F1 value
    scores = {}
    # evaluate each reference class as positive against all remaining classes;
    # the existing counting logic is repeated independently for each class
    for positive_label in labels:
        # counter for true positives, false positives and false negatives
        TP = 0
        FP = 0
        FN = 0
        # retrieve each documents reference label and retained prediction
        for (tokens, gold_label), predicted_label in zip(data, predictions):
            # compare reference label against the current class label
            # a negative prediction misses a document of the positive class
            if predicted_label != positive_label:
                if gold_label == positive_label:
                    FN += 1
            # a positive prediction is either correct (true positive) or a false positive
            else:
                if gold_label == positive_label:
                    TP += 1
                else:
                    FP += 1

        # compute the denominator of F1
        denom = 2 * TP + FP + FN
        # store the current classes result
        if denom == 0:
            scores[positive_label] = float("nan")
        else:
            scores[positive_label] = 2 * TP / denom

    # return the F1 values for all reference classes
    return scores
    ####################################################################
