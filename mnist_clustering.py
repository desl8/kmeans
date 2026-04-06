"""
A program for n-dimensional clustering regression using the K-means algorithm

By: Kevin Pettibone
Fall 2023
Python 3.11.5, numpy 1.25.2
"""

# -----Import Section-----

import random as r
import numpy as np
from matplotlib import pyplot as plt
import sklearn.datasets as ds
import seaborn as sns
import tensorflow as tf
import time

# -----Constant Section-----

INFILE_NAME = "auto-mpg.data"
LIFESPAN = 5  # Force the model to run for this many generations
DELTA = 5  # What diff value to terminate the matching at
UPDATE_TIME = 1000
X_PARAMS = []  # List of indexes
K_MIN = 5
K_MAX = 15


# -----Main Section-----
def main() -> None:
    """The main function"""
    costs = {}
    cifar = tf.keras.datasets.cifar10
    (train_images, train_labels), _ = cifar.load_data()
    train_images = tf.keras.layers.MaxPool2D((8, 8))(train_images)
    train_images = np.array(tf.keras.layers.Flatten()(train_images))
    train_images = min_max_array(train_images)
    for k in range(K_MIN, K_MAX + 1):
        (costs[k], c_assignments, _) = fit(
            train_images, k=k, static_graphs=True, train_labels=train_labels
        )
        plt.close()
    plt.xlabel("Number of centroids (k)")
    plt.ylabel("Cost")
    plt.title("Cost with respect to centroids")
    x = list(costs.keys())
    heights = list(costs.values())
    plt.bar(x, heights, color="b", width=1)
    plt.ioff()
    plt.show()


def fit(
    x_vals: np.ndarray = None,
    infile_name: str = None,
    x_params: list = None,
    k: int = 1,
    static_graphs: bool = True,
    train_labels=None,
) -> None:
    """The function to fit the data with a specified amount of centroids

    Args:
        x_vals (np.ndarray, optional): The x values if not reading from a file
        infile_name (str, optional): The name of the data file to be processed.
        Defaults to None.
        x_params (list, optional): The parameters of the data to be fit. Defaults to None.
        k (int, optional): The number of centroids. Defaults to 1.
        static_graphs (bool, optional): Whether or not to show the static
        data graphs at the end of the regression
    """

    # Parse the infile
    try:
        with open(infile_name, "r", encoding="utf-8") as f:
            lines = f.readlines()
            for line in lines:
                if line.find("?") == -1:
                    line = line.split(" ")
                    while line.count("") != 0:
                        line.remove("")  # Remove all empty values
                    x = [float(line[i]) for i in x_params]
                    x_vals.append(x)
    except:
        x_vals = np.asarray(x_vals)  # Convert all to numpy arrays
        centroids = []
        for i in range(k):
            centroids.append(x_vals[r.randint(0, np.shape(x_vals)[0])])
        centroids = np.array(centroids)

    if np.shape(x_vals)[1] == 2 and static_graphs:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_title("")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        plt.plot(x_vals[:, 0], x_vals[:, 1], "bo", label="Data")
        plt.plot(centroids[:, 0], centroids[:, 1], "ks", label="Centroids")
        plt.legend()
        plt.show()

    # Process the regression

    epoch = 0
    c_assignments = [-1 for item in x_vals]  # So diff is defined in the first iteration
    diff = DELTA + 1
    plt.ion()
    costs = []
    while diff >= DELTA or epoch < LIFESPAN:
        old_c_assignments = c_assignments
        c_assignments = assign_centroids(x_vals, centroids)
        diff = np.sum(c_assignments != old_c_assignments)
        if static_graphs:
            print("Difference from last iteration:", diff)
        centroids = move_centroids(x_vals, c_assignments)
        if np.shape(x_vals)[1] == 2:
            split_x_vals = break_x_values(x_vals, c_assignments)
            k = np.shape(centroids)[0]
            plt.clf()
            for i in range(k):
                group = split_x_vals[i]
                plt.scatter(group[:, 0], group[:, 1])
            plt.plot(centroids[:, 0], centroids[:, 1], "ks", label="Centroids")
            plt.draw()
            plt.pause(0.3)
            time.sleep(0.01)
        costs.append(calc_cost_clustering(x_vals, centroids, c_assignments))
        epoch += 1
    if static_graphs:
        plt.ioff()
        confusion_mtx = tf.math.confusion_matrix(train_labels, c_assignments)
        hmap = sns.heatmap(
            confusion_mtx, annot=True, fmt="g"
        )  # Create the data visualization
        plt.show()
        print(calc_cost_clustering(x_vals, centroids, c_assignments))
        plt.title("Cost over time")
        plt.xlabel("Epoch")
        plt.ylabel("Cost")
        plt.plot(costs)
        plt.show()
    return (costs[-1], c_assignments, centroids)


def calc_cost_clustering(
    x_vals: np.ndarray,
    centroids: np.ndarray,
    c_assignments: np.ndarray,
) -> float:
    """Calculate the J (cost) value of the line

    Args:
        x_vals (np.ndarray): The array of x values
        y_vals (np.ndarray): The array of centroid coordinates
        c_assignments (np.ndarray): The centroid index that each x value index is assigned to

    Returns:
        float: The J (cost) value of the regression
    """
    j = 0
    d_array = np.linalg.norm(x_vals[:, np.newaxis] - centroids, axis=2)
    for i in range(np.shape(x_vals)[0]):
        j += np.sqrt(d_array[i][c_assignments[i]])
    return j


def break_x_values(x_vals: np.ndarray, c_assignments: np.ndarray) -> np.ndarray:
    k = int(np.max(c_assignments) + 1)
    seperated_x_vals = [x_vals[c_assignments == i, :] for i in range(k)]
    return seperated_x_vals


def assign_centroids(
    x_vals: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Assign a centroid to each x value

    Args:
        x_vals (np.ndarray): The list of x values in coordinate form
        centroids (np.ndarray): The list of centroid coordinates

    Returns:
        np.ndarray: A list of centroid list indexes for each x value index
    """
    d_array = np.linalg.norm(x_vals[:, np.newaxis] - centroids, axis=2)
    c_assignments = np.argmin(d_array, axis=1)
    return c_assignments.flatten()


def move_centroids(x_vals: np.ndarray, c_assignments: np.ndarray) -> np.ndarray:
    centroids = []
    for group in break_x_values(x_vals, c_assignments):
        M = np.shape(group)[0]
        new_coords = np.sum(group, axis=0) / M
        centroids.append(new_coords)
    centroids = np.array(centroids)
    return centroids


def min_max_column(a: np.ndarray, index: int = -1) -> np.ndarray:
    """Min-Maxes a certain column of a numpy array

    Args:
        a (np.ndarray): The input array
        index (int, optional): The column to normalize, set to -1 to normalize whole array. Defaults to -1.

    Returns:
        np.ndarray: The array with normalized data
    """
    column_mins = np.amin(a, axis=0)
    column_maxes = np.amax(a, axis=0)
    min_max_array = a
    for j in range(np.shape(a)[1]):
        if (column_maxes[j] - column_mins[j]) != 0:  # If the column can be min-maxed
            for i in range(np.shape(a)[0]):  # For every column in the array
                min_max_array[i, j] = (
                    (a - column_mins) / (column_maxes - column_mins)
                )[
                    i, j
                ]  # Replace array value with min-maxed value
    if index == -1:
        a = min_max_array  # Replace the whole array with the min-max array
    else:
        for i in range(np.shape(a)[0]):  # Replace indexed column with min-maxed values
            a[i][index] = min_max_array[i][index]
    return a


def min_max_array(a: np.ndarray) -> np.ndarray:
    """Min-Maxes a certain column of a numpy array

    Args:
        a (np.ndarray): The input array
        index (int, optional): The column to normalize, set to -1 to normalize whole array. Defaults to -1.

    Returns:
        np.ndarray: The array with normalized data
    """
    column_mins = np.amin(a, axis=0)
    column_maxes = np.amax(a, axis=0)
    a = (a - column_mins) / (column_maxes - column_mins)
    return a


if __name__ == "__main__":
    main()
