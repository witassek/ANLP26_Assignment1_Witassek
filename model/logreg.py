# basic python library for numerics
import numpy as np


class LogReg:
    def __init__(self, eta=0.01, num_iter=30):
        self.eta = eta
        self.num_iter = num_iter

    def softmax(self, inputs):
        """
        Calculate the softmax for the given inputs (array)
        :param inputs:
        :return:
        """
        ##################### STUDENT SOLUTION #######################
        # inputs is a numpy array with shape (number of documents, number of classes);
        # each row contains one documents logits calculated from feature weights and class biases;
        # extract a numpy array with shape (#number of documents, row / document max logit value)
        row_maximum = np.max(inputs, axis=1, keepdims=True)
        # subtract each documents maximum logit from every class logit in the corresponding row;
        # numpy repeats each rows maximum across its class columns;
        # shifted_inputs remains a matrix with shape (#number of documents, #number of classes);
        # the shift leaves softmax probabilities unchanged because its exponential factor
        # cancels between numerator and denominator during normalization;
        # all shifted logits are <= 0 preventing overflow during exponentiation
        shifted_inputs = inputs - row_maximum
        # numpy array with shape (#number of documents, #number of classes);
        # exponentiate each shifted logit to obtain non-negative, unnormalized class support
        exponentials = np.exp(shifted_inputs)
        # numpy array with shape (#number of documents, row / document exponential sum);
        # sum across class columns to obtain the softmax normalization denominator per document
        denominators = np.sum(exponentials, axis=1, keepdims=True)
        # divide every exponentiated class score by the exponential sum of its document row;
        # numpy applies each rows denominator to all corresponding class columns;
        # return a matrix with shape (#number of documents, #number of classes) containing P(class | document);
        # each row now sums to 1 and represents the predicted class distribution per document
        return exponentials / denominators
        ##############################################################

    def train(self, X, Y):
        #################### STUDENT SOLUTION ###################
        # X is a numpy array with shape (#number of documents, #number of features);
        # Y is a numpy array with shape (#number of documents, #number of classes);
        # corresponding rows contain one documents binary word features and one-hot reference label;
        # training adjusts feature weights and class biases to reduce regularized cross-entropy

        # require at least one document (gradients are averaged over training documents)
        if X.shape[0] == 0:
            raise ValueError("Cannot train on an empty dataset.")
        # require matching document counts (feature rows correspond to reference labels)
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and Y must contain the same number of documents.")
        # require at least one class column to calculate a predicted class distribution
        if Y.shape[1] == 0:
            raise ValueError("Y must contain at least one class.")

        # numpy array with shape (#number of features, #number of classes);
        # each entry is one features contribution to one class logit;
        # initialize all weights as 0 (no feature bias)
        self.weights = np.zeros((X.shape[1], Y.shape[1]), dtype=np.float32)
        # numpy array with shape (#number of classes, class-bias) -> vector;
        # each entry is a class bias added independently of the documents word features;
        # adding this vector to the logit matrix applies the same class biases to every document row;
        # initialize all biases as 0, giving equal initial logits and softmax probabilities
        self.bias = np.zeros(Y.shape[1], dtype=np.float32)
        # update parameters after each batch of 100 documents
        batch_size = 100
        # coefficient of the L2 penalty: C / 2 * sum(weights ** 2);
        # the sum of squared weights is the squared L2 norm of the weight matrix;
        # add this penalty to mean cross-entropy to discourage large weights and limit overfitting;
        # class biases are not penalized because they supply class scores independently of word features
        C = 0.1
        # repeat the complete training-data traversal for the defined number of iterations;
        # each traversal is one epoch, containing successive parameter updates over all document batches
        for i in range(self.num_iter):
            # numpy array with randomized document-row indices;
            # reshuffle each epoch so successive parameter updates do not always follow the same document order;
            # use the same indices for X and Y to preserve feature-label correspondence
            order = np.random.permutation(X.shape[0])
            # retrieve successive batch starting positions
            for start in range(0, X.shape[0], batch_size):
                # numpy array containing the document-row indices for the current batch
                indices = order[start:start + batch_size]
                # numpy array with shape (#current batch size, #number of features);
                # select the feature rows belonging to the current batch
                X_batch = X[indices]
                # numpy array with shape (#current batch size, #number of classes);
                # select the matching one-hot reference-label rows
                Y_batch = Y[indices]
                # numpy array with shape (#current batch size, #number of classes);
                # matrix multiplication sums active feature weights per document and class;
                # add the corresponding class bias to every document row
                logits = X_batch @ self.weights + self.bias
                # numpy array with shape (#current batch size, #number of classes);
                # normalize each documents logits into predicted probabilities across classes
                probabilities = self.softmax(logits)
                # numpy array with shape (#current batch size, #number of classes);
                # subtract the reference distribution from the predicted distribution;
                # positive entries indicate excessive probability, negative entries insufficient probability;
                # this represents the cross-entropy derivative with respect to each documents class logits
                errors = probabilities - Y_batch
                # numpy array with shape (#number of features, #number of classes);
                # multiplying by errors sums class errors over documents where each feature is active;
                # divide by the actual batch size to obtain the derivative of mean cross-entropy per weight;
                # add C * weights, the derivative of C / 2 * sum(weights ** 2) for L2 regularization
                weight_gradient = X_batch.T @ errors / len(indices) + C * self.weights
                # one-dimensional numpy array (vector) with one derivative per class bias;
                # average errors over document rows, retaining one value per class column;
                # each class bias enters every documents corresponding logit with derivative 1;
                # its mean cross-entropy derivative is therefore the mean class error without a word-presence factor
                bias_gradient = np.mean(errors, axis=0)
                # subtract the learning-rate-scaled derivative from each feature-class weight;
                # positive gradients decrease weights, negative gradients increase weights;
                # the L2 contribution additionally moves existing weights towards 0, discouraging large magnitudes;
                # these updates follow the direction of locally decreasing regularized cross-entropy
                self.weights -= self.eta * weight_gradient
                # subtract the learning-rate-scaled derivative from each class bias;
                # excessive mean class probability decreases class-bias, insufficient probability increases class-bias;
                # this changes class logits for every document independently of word presence
                self.bias -= self.eta * bias_gradient
        # learned parameters remain stored in self.weights and self.bias for p() and predict()
        return None
        #########################################################

    def p(self, X):
        ################## STUDENT SOLUTION ########################
        # X is a numpy array with shape (#number of documents, #number of features);
        # feature columns must represent the same training words in the same order as during training;
        # self.weights contains the learned feature-class weights, while self.bias contains one bias per class

        # each row of X is one documents feature vector;
        # self.weights has shape (#number of features, #number of classes);
        # each weight-matrix row corresponds to one feature column of X;
        # each weight-matrix column contains one classes weights over all features;
        # matrix multiplication takes the dot product of each document vector with each class-weight vector;
        # the resulting entry sums that documents active feature weights for the corresponding class;
        # self.bias is a one-dimensional vector with shape (#number of classes,);
        # add its corresponding class entry to every document rows class score;
        # logits is therefore a numpy array with shape (#number of documents, #number of classes)
        logits = X @ self.weights + self.bias
        # normalize each documents logits into P(class | document) using softmax;
        # return a matrix with shape (#number of documents, #number of classes);
        # each row sums to 1 (normalization), with class columns following the order established for Y;
        # prediction uses the learned parameters without modifying them or requiring reference labels
        return self.softmax(logits)
        ############################################################

    def predict(self, X):
        ####################### STUDENT SOLUTION ####################
        # X is a numpy array with shape (#number of documents, #number of features);
        # use the learned weights and biases to calculate class probabilities without changing model parameters;
        # probabilities has shape (#number of documents, #number of classes);
        # each row contains one documents predicted distribution over the class columns established for Y
        probabilities = self.p(X)
        # select the column index of the highest probability within each document row;
        # axis = 1 searches across the class columns of each row and returns one result per document;
        # return a one-dimensional numpy array (vector) over the document count;
        # each vector entry contains the selected class-column index for the corresponding document;
        # equal maximum probabilities select the first corresponding class column;
        # indices refer to the training-label order and must be mapped back to those labels
        return np.argmax(probabilities, axis=1)
        #############################################################


def buildw2i(vocab):
    """
    Create indexes for 'featurize()' function.

    Args:
        vocab: vocabulary constructed from the training set.

    Returns:
        Dictionaries with word as the key and index as its value.
    """
    #################### STUDENT SOLUTION ######################
    # set(str) containing the unique words observed in the training documents;
    # sort these words alphabetically (reproducible matrix-column order)
    words = sorted(vocab)
    # dict{str : int} maps each training word to its column index;
    # enumerate assigns consecutive indices from 0 through len(words)-1
    word_to_index = {word: index for index, word in enumerate(words)}
    # return the mapping used by featurize() to assign document words to matrix columns
    return word_to_index
    ############################################################


def featurize(data, train_data=None):
    """
    Convert data into X and Y where X is the input and
    Y is the label.

    Args:
        data: Training or test data.
        train_data: Reference data to build vocabulary from.

    Returns:
        Matrix X and Y.
    """
    ##################### STUDENT SOLUTION #######################
    # data is list[tuple(list[str], str)] containing tokenized documents and reference labels;
    # use data itself as the vocabulary source when preparing training data
    reference_data = data if train_data is None else train_data
    # set(str) containing unique words from reference training documents;
    # test-only words cannot introduce additional feature columns
    vocab = {word for tokens, label in reference_data for word in tokens}
    # dict{str : int} maps each training word to its matrix-column index;
    # rebuilding the mapping from the same training vocabulary preserves the same column assignments
    word_to_index = buildw2i(vocab)
    # derive class columns from reference training labels in descending alphabetical order;
    # offensive precedes non-offensive in column order;
    # list[str] containing the unique reference class labels
    classes = sorted({label for tokens, label in reference_data}, reverse=True)
    # dict{str : int} maps each class label to its column in Y;
    # enumerate assigns indices from 0 through the number of classes minus one
    label_to_index = {label: index for index, label in enumerate(classes)}
    # X is a numpy array with one row per input document and one column per training word;
    # initialize all entries as 0 (absent);
    # each entry later indicates whether its word contributes to the document class scores
    X = np.zeros((len(data), len(word_to_index)), dtype=np.float32)
    # Y is a numpy array with one row per input document and one column per training class;
    # initialize all entries as 0 before marking each document reference class with 1;
    # the resulting row identifies the class whose predicted probability training should increase
    Y = np.zeros((len(data), len(classes)), dtype=np.float32)
    # retrieve each documents row index, token list and reference label
    for row, (tokens, label) in enumerate(data):
        # require the reference label to belong to the classes represented by Y;
        # an unseen class has no output column and therefore cannot be encoded
        if label not in label_to_index:
            raise ValueError(f"Unknown reference label: {label}")
        # inspect unique words -> X represents presence rather than frequency;
        # repeated words therefore activate the same feature once per document
        for word in set(tokens):
            # retrieve the training-vocabulary column or None (unknown word);
            # this column identifies the feature weights used for the current word in all class scores
            column = word_to_index.get(word)
            # require an existing training-vocabulary column;
            # column 0 is a valid index, None means no learned feature is available
            if column is not None:
                # mark the training word as present in the current document;
                # this value multiplies the words weight for each class during prediction;
                # absent words remain 0 and therefore contribute no word-specific term to those scores
                X[row, column] = 1.0
        # set the document reference-class entry to 1 while all other class entries remain 0;
        # this row supplies the target distribution used to calculate the training error
        Y[row, label_to_index[label]] = 1.0
    # return aligned presence-based document-feature and reference-label arrays / matrices;
    # X encodes observed input features, Y encodes known labels
    return X, Y
    ##############################################################
