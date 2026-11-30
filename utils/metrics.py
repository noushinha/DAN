import numpy as np
import tensorflow as tf
from scipy.linalg import norm
from sklearn.metrics import r2_score, f1_score


# ********************* Custom Metrics *********************
class Custommetrics(object):
    def r2_metric(self, y_true, y_pred):
        if type(y_pred).__name__ == "EagerTensor":
            y_pred = y_pred.numpy()
        if type(y_true).__name__ == "EagerTensor":
            y_true = y_true.numpy()
        score = r2_score(y_true, y_pred)
        # score = r2_score(y_true.numpy(), y_pred.numpy())
        return score

    def gram_schmit(self, vec_6dof):
        """
            Implementation of a gramm-schmitt-like method
            [N(a1)  N(a2-(b1.a2)b1) b1*b2]
            N(a) = a / ||a||
            a1: first column of 6DOF
            a2: second column of 6DOF
            b1, b2, b3 : columns of rotation matrix
        """

        a1 = vec_6dof[0:3]
        a2 = vec_6dof[3:6]

        b1 = a1 / norm(a1)

        numerator2 = a2 - np.multiply(np.dot(b1, a2), b1)
        denominator2 = norm(numerator2)
        b2 = numerator2 / denominator2

        # b3 = np.multiply(b1, b2)
        e1 = [1., 0., 0.]
        e2 = [0., 1., 0.]
        e3 = [0., 0., 1.]

        b31 = np.linalg.det(np.transpose(np.vstack((b1, b2, e1))))
        b32 = np.linalg.det(np.transpose(np.vstack((b1, b2, e2))))
        b33 = np.linalg.det(np.transpose(np.vstack((b1, b2, e3))))

        b3 = [b31, b32, b33]
        rot_mtrx = np.transpose(np.vstack((b1, b2, b3)))
        return rot_mtrx

    def geodesic_metric(self, y_true, y_pred):
        """
        formula:
        theta = arccos(sum(A.B)/||A||*||B||) --> radian
        :param y_true: ground truth label
        :param y_pred: predicted labels
        :return: angular difference of two rotational matrix in degrees
        """
        if type(y_pred).__name__ == "EagerTensor":
            y_pred = y_pred.numpy()
        if type(y_true).__name__ == "EagerTensor":
            y_true = y_true.numpy()
        vec1 = y_true.flatten()
        vec2 = y_pred.flatten()
        rot_mtrx1 = self.gram_schmit(vec1)
        rot_mtrx2 = self.gram_schmit(vec2)

        geodesic_error = np.degrees(np.arccos(np.sum(np.multiply(rot_mtrx1, rot_mtrx2)) /
                                              (np.linalg.norm(rot_mtrx1) * np.linalg.norm(rot_mtrx2))))
        return geodesic_error

    def is_invertible(self, a):
        """
        check if a matrix is invertible
        :param a: the matrix
        :return: Boolean True/False
        """
        return a.shape[0] == a.shape[1] and np.linalg.matrix_rank(a) == a.shape[0]

    def f1_score_metric(self, y_true, y_pred, average="macro"):
        """
        F1 score calculation
        :param y_true: ground truth label
        :param y_pred: predicted label
        :param average: micro (per class), macro (over all)
        :return:
        """
        y_true = tf.argmax(y_true, axis=-1)
        y_true = tf.reshape(y_true, -1)

        y_pred = tf.argmax(y_pred, axis=-1)
        y_pred = tf.reshape(y_pred, -1)

        assert (len(y_true) == len(y_pred))
        return f1_score(y_true, y_pred, average=average)
