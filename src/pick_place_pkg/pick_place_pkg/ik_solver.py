#!/usr/bin/env python3
import numpy as np
from scipy.linalg import expm, logm

def skew(w):
    return np.array([
        [0, -w[2], w[1]],
        [w[2], 0, -w[0]],
        [-w[1], w[0], 0]
    ])

def adjoint(T):
    R = T[0:3, 0:3]
    p = T[0:3, 3]
    Ad = np.zeros((6, 6))
    Ad[0:3, 0:3] = R
    Ad[3:6, 3:6] = R
    Ad[3:6, 0:3] = skew(p) @ R
    return Ad

def twist_hat(S):
    w = S[0:3]
    v = S[3:6]
    xi = np.zeros((4, 4))
    xi[0:3, 0:3] = skew(w)
    xi[0:3, 3] = v
    return xi

def screw_axis(omega, q):
    v = -np.cross(omega, q)
    return np.concatenate((omega, v))

def se3_to_vec(se3):
    return np.array([
        se3[2, 1], se3[0, 2], se3[1, 0],
        se3[0, 3], se3[1, 3], se3[2, 3]
    ])

omega_list = [
    np.array([0, 0, 1]),
    np.array([1, 0, 0]),
    np.array([-1, 0, 0]),
    np.array([0, 1, 0]),
    np.array([-0.5, 0.866, 0]),
    np.array([0, 0, -1])
]

q_list = [
    np.array([0, 0, 0.13925]),
    np.array([0.086, 0, 0.3258]),
    np.array([0.086, 0, 0.6258]),
    np.array([0, 0.1535, 0.6258]),
    np.array([0.030953, 0.3161, 0.6258]),
    np.array([0.000953, 0.3682, 0.5286])
]

S_list = np.array([
    screw_axis(omega_list[i], q_list[i]) for i in range(6)
]).T


M = np.array([
    [-1, 0, 0, 0.000953],
    [0, 1, 0, 0.368217],
    [0, 0, -1, 0.52864],
    [0, 0, 0, 1]
])


def fk_poe(theta):
    T = np.eye(4)
    for i in range(6):
        T = T @ expm(twist_hat(S_list[:, i]) * theta[i])
    return T @ M

def space_jacobian(theta):
    J = np.zeros((6, 6))
    T = np.eye(4)
    J[:, 0] = S_list[:, 0]
    for i in range(1, 6):
        T = T @ expm(twist_hat(S_list[:, i - 1]) * theta[i - 1])
        J[:, i] = adjoint(T) @ S_list[:, i]
    return J

def ik_poe(Td, theta_init, eps=1e-4, max_iter=200, lam=0.01):
    theta = theta_init.copy()
    for i in range(max_iter):
        T = fk_poe(theta)
        Terr = Td @ np.linalg.inv(T)
        se3_err = logm(Terr)
        V = se3_to_vec(np.real(se3_err))

        if np.linalg.norm(V) < eps:
            return theta, True

        J = space_jacobian(theta)
        JT = J.T
        delta = JT @ np.linalg.inv(J @ JT + lam**2 * np.eye(6)) @ V
        theta = theta + delta
        theta = (theta + np.pi) % (2 * np.pi) - np.pi

    return theta, False