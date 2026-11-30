import numpy as np
import mrcfile
from scipy.spatial.transform import Rotation
from scipy.linalg import norm

def write_mrc(tomo, fname, v_size=10.0, dtype=None, no_saxes=True):
    """
    Saves a tomo (3D dataset) as MRC file

    :param tomo: tomo to save as ndarray
    :param fname: output file path
    :param v_size: voxel size (default 1)
    :param dtype: data type (default None, then the dtype of tomo is considered)
    :param no_saxes: if True (default) then X and Y axes are swaped to cancel the swaping made by mrcfile package
    :return:
    """
    with mrcfile.new(fname, overwrite=True) as mrc:
        if dtype is None:
            if no_saxes:
                mrc.set_data(np.swapaxes(tomo, 0, 2))
            else:
                mrc.set_data(tomo)
        else:
            if no_saxes:
                mrc.set_data(np.swapaxes(tomo, 0, 2).astype(dtype))
            else:
                mrc.set_data(tomo.astype(dtype))
        mrc.voxel_size.flags.writeable = True
        mrc.voxel_size = (v_size, v_size, v_size)
        mrc.set_volume()


# reading MRC files
def read_mrc(filename, vox_size):
    """ reads an mrc file and returns the 3D array
        Args: filename: path to mrc file
        Returns: 3d array
    """
    if type(vox_size) is not tuple:
        vox_size = (vox_size, vox_size, vox_size)
    # mrcfile.validate(filename)
    # with mrcfile.open(filename, mode='r+', permissive=True) as mc:
    with mrcfile.mmap(filename, mode="r+", permissive=True) as mc:
        mc.voxel_size = (vox_size[0], vox_size[1], vox_size[2])
        mrc_tomo = mc.data
    return mrc_tomo


def get_patch_center(tomo_dim, p_in, coordinates, shiftr):
    """
    function to modify particle position w.r.t borders or the amount of requested shift
    """
    x = int(coordinates[0])  # int(obj['x'])
    y = int(coordinates[1])  # int(obj['y'])
    z = int(coordinates[2])  # int(obj['z'])

    # Add random shift to coordinates:
    x_shift = np.random.choice(range(-shiftr, shiftr + 1))
    y_shift = np.random.choice(range(-shiftr, shiftr + 1))
    z_shift = np.random.choice(range(-shiftr, shiftr + 1))

    x = x + x_shift
    y = y + y_shift
    z = z + z_shift

    # Shift position if passes the borders:
    if x < p_in:
        x = p_in
    if y < p_in:
        y = p_in
    if z < p_in:
        z = p_in

    if x > tomo_dim[2] - p_in:
        x = tomo_dim[2] - p_in
    if y > tomo_dim[1] - p_in:
        y = tomo_dim[1] - p_in
    if z > tomo_dim[0] - p_in:
        z = tomo_dim[0] - p_in

    return x, y, z


def rotation_matrix_to_euler(rot_mtrx, convention):
    euler = Rotation.from_matrix(rot_mtrx).as_euler(convention, degrees=True)  # small letters means extrinsic
    return euler


def quaternion_to_rotation_matrix(q_vec):
    rotation_matrix = Rotation.from_quat(q_vec).as_matrix()
    return np.asarray(rotation_matrix)


def rotation_matrix_to_quaternion(rot_mtrx, scalar=False):
    quaternions = Rotation.from_matrix(rot_mtrx).as_quat()
    q1, q2, q3, q4 = quaternions
    if scalar:
        quaternions = np.asarray([q4, q1, q2, q3])
    return quaternions


def gram_schmit(vec_6dof):
    # [N(a1)  N(a2-(b1.a2)b1) b1*b2]
    # N(a) = a / ||a||
    # a1: first column of 6DOF
    # a2: second column of 6DOF
    # b1, b2, b3 : columns of rotation matrix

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


def geodesic(vec1, vec2):
    # This is used at the test time
    rot_mtrx1 = gram_schmit(vec1)
    rot_mtrx2 = gram_schmit(vec2)

    geodesic_error = np.degrees(np.arccos(np.sum(np.multiply(rot_mtrx1, rot_mtrx2)) /
                                          (np.linalg.norm(rot_mtrx1) * np.linalg.norm(rot_mtrx2))))
    # rot_mtrx = np.multiply(rot_mtrx1, np.linalg.inv(rot_mtrx2))
    # geodesic_error = 1 / np.cos((np.trace(rot_mtrx) - 1) / 2)

    return geodesic_error