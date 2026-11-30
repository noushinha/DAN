import tensorflow as tf
from keras.losses import Huber, binary_crossentropy, MeanSquaredError
from keras import backend as bk
import numpy as np
from config import *
from sklearn.utils.extmath import cartesian
import math


class lossClass(object):
    def __init__(self):
        print("\n")

    def mse(self, y_true, y_pred):
        tfmse = MeanSquaredError(reduction="sum")
        return tfmse(y_true, y_pred)

    def huber(self, y_true, y_pred):
        tfhuber = Huber(delta=0.5)
        return tfhuber(y_true, y_pred)

    def bce(self, y_true, y_pred):
        tfbce = binary_crossentropy(y_true, y_pred)
        return tfbce(y_true, y_pred)

    def gaus_kernel(self, source, target, beta=1.0):
        return tf.exp(-tf.reduce_sum(tf.square(source - target), axis=1) / 2)
        # diff = source - target
        # diffT = tf.transpose(diff)
        # kernel = tf.matmul(diff, diffT)
        # return tf.reduce_sum(bbk.exp((-1/beta) * kernel), axis=-1)

    def mmd_gauss(self, x1, x2, beta=1.0):
        """
        maximum mean discrepancy (MMD) based on Gaussian kernel
        function for keras models (theano or tensorflow backend)

        - Gretton, Arthur, et al. "A kernel method for the two-sample-problem."
        Advances in neural information processing systems. 2007.
        """
        x1x1 = self.gaus_kernel(x1, x1, beta)
        x1x2 = self.gaus_kernel(x1, x2, beta)
        x2x2 = self.gaus_kernel(x2, x2, beta)

        diff = tf.reduce_mean(x1x1) - 2 * tf.reduce_mean(x1x2) + tf.reduce_mean(x2x2)
        return diff

    def compute_kernel(self, source, target):
        s_size = bk.shape(source)[0]  # source.shape[0]
        t_size = bk.shape(target)[0]  # target.shape[0]
        dim = bk.shape(source)[1]  # source.shape[1]
        tiled_s = bk.tile(bk.reshape(source, [s_size, 1, dim]), [1, t_size, 1])
        tiled_t = bk.tile(bk.reshape(target, [1, t_size, dim]), [s_size, 1, 1])
        return bk.exp(-bk.mean(bk.square(tiled_s - tiled_t), axis=2) / bk.cast(dim, 'float32'))

    def compute_mmd(self, source, target):
        s_kernel = self.compute_kernel(source, source)
        t_kernel = self.compute_kernel(target, target)
        st_kernel = self.compute_kernel(source, target)
        return bk.mean(s_kernel) + bk.mean(t_kernel) - 2 * bk.mean(st_kernel)

    def coral(self, source_scores, target_scores):
        source_scores = (source_scores - tf.math.reduce_mean(source_scores)) / tf.math.reduce_std(source_scores)
        target_scores = (target_scores - tf.math.reduce_mean(target_scores)) / tf.math.reduce_std(target_scores)

        source_batch_size = tf.cast(tf.shape(source_scores)[0], tf.float32)
        target_batch_size = tf.cast(tf.shape(target_scores)[0], tf.float32)
        d = tf.cast(tf.shape(source_scores)[1], tf.float32)

        # Source covariance
        xm = source_scores - tf.reduce_mean(source_scores, 0)
        covs = tf.matmul(tf.transpose(xm), xm)
        xc = covs / source_batch_size

        # Target covariance
        xmt = target_scores - tf.reduce_mean(target_scores, 0)
        covt = tf.matmul(tf.transpose(xmt), xmt)
        xct = covt / target_batch_size

        coral_loss = tf.reduce_sum(tf.multiply((xc - xct), (xc - xct)))
        coral_loss /= 4 * d * d

        return coral_loss

    def dare_gram(self, H1, H2):
        b, p = H1.shape
        H1 = (H1 - tf.math.reduce_mean(H1)) / tf.math.reduce_std(H1)
        H2 = (H2 - tf.math.reduce_mean(H2)) / tf.math.reduce_std(H2)
        e1 = tf.ones([b, 1], dtype=tf.float32)
        e2 = tf.ones([b, 1], dtype=tf.float32)
        A = tf.concat([e1, H1], axis=1)
        B = tf.concat([e2, H2], axis=1)
        cov_A = tf.matmul(tf.transpose(A), A)
        cov_B = tf.matmul(tf.transpose(B), B)
        L_A, _, _ = tf.linalg.svd(cov_A)
        L_B, _, _ = tf.linalg.svd(cov_B)

        eigen_A = tf.math.cumsum(tf.stop_gradient(L_A), axis=0) / (tf.reduce_sum(L_A)+0.000001)
        eigen_B = tf.math.cumsum(tf.stop_gradient(L_B), axis=0) / (tf.reduce_sum(L_B)+0.000001)

        if eigen_A[1] > 0.9:
            T = tf.stop_gradient(eigen_A[1])
        else:
            T = 0.9
        index_A = tf.where(tf.stop_gradient(eigen_A) <= T)[-1]
        if eigen_B[1] > 0.9:
            T = tf.stop_gradient(eigen_B[1])
        else:
            T = 0.9
        index_B = tf.where(tf.stop_gradient(eigen_B) <= T)[-1]
        if index_A[0] > index_B[0]:
            k = index_A[0]
        else:
            k = index_B[0]
        A = tf.linalg.pinv(cov_A, rcond=tf.stop_gradient((L_A[k] / (L_A[0]+0.000001))))
        B = tf.linalg.pinv(cov_B, rcond=tf.stop_gradient((L_B[k] / (L_B[0]+0.000001))))
        denominator = tf.maximum(tf.norm(A, ord=2, axis=(0)) * tf.norm(B, ord=2, axis=(0)), 1e-6)
        cosSim = tf.linalg.diag_part(tf.matmul(A, B) / denominator)
        identity = tf.ones([p + 1], dtype=tf.float32)
        pPlus1Constant = tf.constant(float(p + 1), dtype=tf.float32)
        cos = tf.math.divide(tf.norm(tf.subtract(identity, cosSim), ord=1, axis=(0)), pPlus1Constant)
        kConstant = tf.cast(k, dtype=tf.float32)
        distval = tf.math.divide(tf.norm(L_A[:k] - L_B[:k], ord=2), kConstant)
        return (1.0 * cos) + (0.01 * distval)

    def rsd(self, feature_s, feature_t):
        feature_s = (feature_s - tf.math.reduce_mean(feature_s)) / tf.math.reduce_std(feature_s)
        feature_t = (feature_t - tf.math.reduce_mean(feature_t)) / tf.math.reduce_std(feature_t)

        s_s, u_s, v_s = tf.linalg.svd(tf.transpose(feature_s))
        s_t, u_t, v_t = tf.linalg.svd(tf.transpose(feature_t))
        cospa, p_s, p_t = tf.linalg.svd(tf.matmul(tf.transpose(u_s), u_t))
        sinpa = 1 - tf.math.pow(cospa, 2)
        return tf.norm(sinpa, ord=1) + 0.01 * tf.norm(tf.math.abs(p_s) - tf.math.abs(p_t), ord='fro', axis=(0, 1))


def gram_schmit(vec_6dof):
    # [N(a1)  N(a2-(b1.a2)b1) b1*b2]
    # N(a) = a / ||a||
    # a1: first column of 6DOF
    # a2: second column of 6DOF
    # b1, b2, b3 : columns of rotation matrix

    # vec_6dof = tf.reshape(tf.convert_to_tensor(vec_6dof, dtype=tf.float32),
    #                       (config_dict['batch_size_train'], config_dict['output_dim']))
    vec_6dof = tf.convert_to_tensor(vec_6dof, dtype=tf.float32)

    a1 = tf.convert_to_tensor(vec_6dof[:, 0:3], dtype=tf.float32)
    a2 = tf.convert_to_tensor(vec_6dof[:, 3:6], dtype=tf.float32)

    b1 = tf.math.divide(a1, tf.norm(a1))

    numerator2 = tf.math.subtract(a2, tf.math.multiply(tf.reduce_sum(tf.multiply(b1, a2)), b1))
    b2 = tf.math.divide(numerator2, tf.norm(numerator2))
    assert b1.shape[0] == b2.shape[0], "First and second column shapes does not match"
    batch_size = 32  # b2.ndim  # shape[0]
    e1 = tf.convert_to_tensor(tf.repeat([[1., 0., 0.]], repeats=[batch_size], axis=0), dtype=tf.float32)
    e2 = tf.convert_to_tensor(tf.repeat([[0., 1., 0.]], repeats=[batch_size], axis=0), dtype=tf.float32)
    e3 = tf.convert_to_tensor(tf.repeat([[0., 0., 1.]], repeats=[batch_size], axis=0), dtype=tf.float32)

    b31 = tf.linalg.det(tf.transpose(tf.reshape(tf.concat([b1, b2, e1], axis=1), (batch_size, 3, 3)), perm=[0, 2, 1]))
    b32 = tf.linalg.det(tf.transpose(tf.reshape(tf.concat([b1, b2, e2], axis=1), (batch_size, 3, 3)), perm=[0, 2, 1]))
    b33 = tf.linalg.det(tf.transpose(tf.reshape(tf.concat([b1, b2, e3], axis=1), (batch_size, 3, 3)), perm=[0, 2, 1]))

    b3 = tf.convert_to_tensor(tf.transpose([b31, b32, b33]), dtype=tf.float32)

    rot_mtrx = tf.concat([b1, b2, b3], axis=1)
    rot_mtrx = tf.reshape(rot_mtrx, (32, 3, 3))

    return rot_mtrx


def point_wise_l2(y_true, y_pred):
    # tf.print(len(y_pred))
    # tf.print(len(y_true))

    # In the paper they use this for training
    # b1, b2, e1, rot_mtrx = self.gram_schmit(y_true)
    # tf.print(f"{b1.shape}")
    # tf.print(f"{b2.shape}")
    # tf.print(f"{e1.shape}")

    rot_mtrx_true = gram_schmit(y_true)
    rot_mtrx_pred = gram_schmit(y_pred)

    # tf.print(f"{rot_mtrx_pred.shape}")

    vec_true = tf.reshape(rot_mtrx_true, (1, tf.math.reduce_prod(rot_mtrx_true.shape)))
    vec_pred = tf.reshape(rot_mtrx_pred, (1, tf.math.reduce_prod(rot_mtrx_pred.shape)))

    mse = tf.keras.losses.MeanSquaredError()
    point_wise_l2_loss = mse(vec_true, vec_pred)
    # point_wise_l2_loss = self.mse(y_true, y_pred)
    return point_wise_l2_loss


@tf.function
def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5):
    # source: source domain data
    # target: target domain data
    # kernel_num: kernel number of MK_MMD; Eq.(2)
    n_s = tf.shape(source)[0]
    n_t = tf.shape(target)[0]
    # total number of samples
    n = n_s + n_t
    total = tf.concat([source, target], axis=0)
    # (1, n, m)
    row_expand = tf.expand_dims(total, axis=0)
    # (n, 1, m)
    column_expand = tf.expand_dims(total, axis=1)
    # (row_expand - column_expand) ** 2 is (n, n, m), broadcasting is applied
    # sum on feature dimension, viz., calculate L2_distance as (n, n)
    L2_distance = tf.reduce_sum((row_expand - column_expand) ** 2, axis=2)
    # evaluate the lengthscales
    length_scale = tf.reduce_sum(L2_distance) / tf.cast(n ** 2 - n, tf.float32)
    length_scale /= kernel_mul ** (kernel_num // 2)
    length_scale_list = [length_scale * (kernel_mul ** i) for i in range(kernel_num)]
    # define the multi-kernels
    M_kernel = [tf.exp(-L2_distance / i) for i in length_scale_list]
    # return n*n data correlation matrix
    return tf.reduce_sum(M_kernel, axis=0)


# define the function of MK_MMD
# solve MMD directlt, ref : TCA in my implementation : https://github.com/MaterialsInformaticsDemo/TCA
@tf.function
def MK_MMD(source, target, kernel_mul=2.0, kernel_num=5):
    kernels = guassian_kernel(source, target, kernel_mul=kernel_mul, kernel_num=kernel_num)
    n_s = tf.shape(source)[0]
    n_t = tf.shape(target)[0]

    xs_kernel = kernels[:n_s, :n_s]
    xt_kernel = kernels[-n_t:, -n_t:]
    xst_kernel = kernels[:n_s, -n_t:]
    XX = tf.reduce_sum(kernels[:n_s, :n_s]) / tf.cast(n_s ** 2, tf.float32)
    YY = tf.reduce_sum(kernels[-n_t:, -n_t:]) / tf.cast(n_t ** 2, tf.float32)
    XY = tf.reduce_sum(kernels[:n_s, -n_t:]) / tf.cast(n_s * n_t, tf.float32)
    # YX = tf.reduce_sum(kernels[-n_t:, :n_s]) / tf.cast(n_s * n_t, tf.float32)

    s_s, u_s, v_s = tf.linalg.svd(tf.multiply(tf.transpose(xs_kernel), xst_kernel))
    # # s_st, u_st, v_st = tf.linalg.svd(tf.multiply(tf.transpose(XX), XY))
    s_t, u_t, v_t = tf.linalg.svd(tf.multiply(tf.transpose(xt_kernel), xst_kernel))
    cospa, p_s, p_t = tf.linalg.svd(tf.matmul(tf.transpose(u_s), u_t))
    sinpa = 1 - tf.math.pow(cospa, 2)

    return tf.norm(sinpa, ord=1) + 0.01 * tf.norm(tf.math.abs(p_s) - tf.math.abs(p_t), ord='fro', axis=(0, 1))


@tf.function
def MK_MMD2(source, target, kernel_mul=2.0, kernel_num=5):
    source = (source - tf.math.reduce_mean(source)) / tf.math.reduce_std(source)
    target = (target - tf.math.reduce_mean(target)) / tf.math.reduce_std(target)

    kernels = guassian_kernel(source, target, kernel_mul=kernel_mul, kernel_num=kernel_num)
    n_s = tf.shape(source)[0]
    n_t = tf.shape(target)[0]

    XX = tf.reduce_sum(kernels[:n_s, :n_s]) / tf.cast(n_s ** 2, tf.float32)
    YY = tf.reduce_sum(kernels[-n_t:, -n_t:]) / tf.cast(n_t ** 2, tf.float32)
    XY = tf.reduce_sum(kernels[:n_s, -n_t:]) / tf.cast(n_s * n_t, tf.float32)

    return abs(XX + YY - 2 * XY)


def wasserstein_loss(y_label, y_pred):
    return -bk.mean(y_label * y_pred)


