import keras.optimizers
import numpy as np
from keras.layers import Dense
from keras import models
import pandas as pd
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt


def deepLearningVote(dsname, lr):
    #Loads the dataset
    dataset = pd.read_csv(dsname)
    dataset = dataset.drop(columns=['id'])
    #One-hot encoding
    dataset = pd.get_dummies(dataset, columns=['handicapped-infants', 'water-project-cost-sharing',
                                               'adoption-of-the-budget-resolution', 'physician-fee-freeze',
                                               'el-salvador-aid', 'religious-groups-in-schools',
                                               'anti-satellite-test-ban', 'aid-to-nicaraguan-contras', 'mx-missile',
                                               'immigration', 'synfuels-corporation-cutback', 'education-spending',
                                               'superfund-right-to-sue', 'crime', 'duty-free-exports',
                                               'export-administration-act-south-africa', 'Class'])
    #Numpy array for keras
    dataset = np.asarray(dataset).astype('float32')

    X = dataset[:, 0:16]
    y = dataset[:, 16]

    #K-Fold cross validation
    kfold = KFold(n_splits=10)
    cvscores = []
    histories = []
    for train, test in kfold.split(X, y):
        model = models.Sequential()
        model.add(Dense(12, activation='relu'))
        model.add(Dense(8, activation='relu'))
        model.add(Dense(1, activation='sigmoid'))
        opt = keras.optimizers.Adam(learning_rate=lr)
        model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
        history = model.fit(X[train], y[train], epochs=150, batch_size=10, verbose=0)
        histories.append(history.history['accuracy'])
        scores = model.evaluate(X[test], y[test], verbose=0)
        cvscores.append(scores[1] * 100)
    print('Dataset: ', dsname, ' Optimizer: adam', 'learning rate', lr)
    print("%.2f%% (+/- %.2f%%)" % (np.mean(cvscores), np.std(cvscores)))
    mean_acc = np.mean(histories, axis=0)
    plt.plot(mean_acc)
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['train', 'test'], loc='upper left')
    plt.show()

def deepLearningZoo(dsname, lr):
    dataset = pd.read_csv(dsname)
    dataset = dataset.drop(columns=['animal'])
    dataset = pd.get_dummies(
        dataset, columns=['hair', 'feathers', 'eggs', 'milk', 'airborne', 'aquatic',
                          'predator', 'toothed', 'backbone', 'breathes', 'venomous',
                          'fins', 'legs', 'tail', 'domestic', 'catsize', 'type'])
    dataset = np.asarray(dataset).astype('float32')
    X = dataset[:, 0:17]
    y = dataset[:, 17]
    cv = KFold(n_splits=10)
    cvscores = []
    histories = []
    for train, test in cv.split(X, y):
        model = models.Sequential()
        model.add(Dense(12, activation='relu'))
        model.add(Dense(8, activation='relu'))
        model.add(Dense(1, activation='sigmoid'))
        opt = keras.optimizers.Adam(learning_rate=lr)
        model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
        history = model.fit(X[train], y[train], epochs=150, batch_size=10, verbose=0)
        histories.append(history.history['accuracy'])
        scores = model.evaluate(X[test], y[test], verbose=0)
        cvscores.append(scores[1]*100)

    print('Dataset: ', dsname, ' Optimizer: adam', 'learning rate:', lr)
    print("%.2f%% (+/- %.2f%%)" % (np.mean(cvscores), np.std(cvscores)))
    mean_acc = np.mean(histories, axis=0)
    plt.plot(mean_acc)
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['train', 'test'], loc='upper left')
    plt.show()

#I would advise doing one at a time
#deepLearningZoo('zoo.csv', .1)
#deepLearningZoo('zoo.csv', .01)
#deepLearningZoo('zoo.csv', .001)
deepLearningVote('vote.csv', .1)
#deepLearningVote('vote.csv', .01)
#deepLearningVote('vote.csv', .001)
