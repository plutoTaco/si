"""
09_conv_numpy.py: convolutions from scratch in NumPy, with checks.

    direct conv2d (loops) · im2col conv2d (one matmul) · output-size formula · max pooling
    backward pass (weight and input gradients) checked against finite differences
    receptive-field calculator · parameter/FLOP counts · depthwise-separable savings
    an edge detector applied to a synthetic image

Read alongside: 01-ml-foundations/05-convolutional-networks.md

Run:  python 09_conv_numpy.py      (needs numpy)
"""

from __future__ import annotations

import numpy as np

rng = np.random.default_rng(0)


def out_size(n: int, k: int, s: int = 1, p: int = 0) -> int:
    return (n + 2 * p - k) // s + 1


def conv2d_direct(x, w, b, stride=1, pad=0):
    """x: (C_in, H, W)  w: (C_out, C_in, K, K)  b: (C_out,)  ->  (C_out, H_out, W_out). Cross-correlation."""
    c_out, c_in, k, _ = w.shape
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    h_out, w_out = out_size(x.shape[1], k, stride), out_size(x.shape[2], k, stride)
    y = np.zeros((c_out, h_out, w_out))
    for o in range(c_out):
        for i in range(h_out):
            for j in range(w_out):
                patch = x[:, i * stride:i * stride + k, j * stride:j * stride + k]
                y[o, i, j] = np.sum(patch * w[o]) + b[o]
    return y


def im2col(x, k, stride=1, pad=0):
    """Unroll every K x K x C_in patch into a row: (H_out * W_out, C_in * K * K)."""
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    c, h, w = x.shape
    h_out, w_out = out_size(h, k, stride), out_size(w, k, stride)
    cols = np.empty((h_out * w_out, c * k * k))
    for i in range(h_out):
        for j in range(w_out):
            cols[i * w_out + j] = x[:, i * stride:i * stride + k, j * stride:j * stride + k].ravel()
    return cols, h_out, w_out


def conv2d_im2col(x, w, b, stride=1, pad=0):
    c_out, _, k, _ = w.shape
    cols, h_out, w_out = im2col(x, k, stride, pad)
    y = cols @ w.reshape(c_out, -1).T + b          # ONE big matmul: this is why GPUs love convolutions
    return y.T.reshape(c_out, h_out, w_out)


def conv2d_backward(x, w, grad_y, stride=1, pad=0):
    """Gradients of a conv layer, using im2col: dW = dY @ cols, dX = fold(dY^T @ W)."""
    c_out, c_in, k, _ = w.shape
    cols, h_out, w_out = im2col(x, k, stride, pad)
    gy = grad_y.reshape(c_out, -1)                 # (C_out, H_out*W_out)
    grad_w = (gy @ cols).reshape(w.shape)
    grad_b = gy.sum(axis=1)
    grad_cols = gy.T @ w.reshape(c_out, -1)        # (H_out*W_out, C_in*K*K)
    xp_shape = (c_in, x.shape[1] + 2 * pad, x.shape[2] + 2 * pad)
    grad_xp = np.zeros(xp_shape)
    for i in range(h_out):                         # "fold": scatter-add each patch gradient back
        for j in range(w_out):
            grad_xp[:, i * stride:i * stride + k, j * stride:j * stride + k] += \
                grad_cols[i * w_out + j].reshape(c_in, k, k)
    grad_x = grad_xp[:, pad:xp_shape[1] - pad, pad:xp_shape[2] - pad]
    return grad_x, grad_w, grad_b


def maxpool2d(x, k=2, stride=2):
    c, h, w = x.shape
    h_out, w_out = out_size(h, k, stride), out_size(w, k, stride)
    y = np.empty((c, h_out, w_out))
    for i in range(h_out):
        for j in range(w_out):
            y[:, i, j] = x[:, i * stride:i * stride + k, j * stride:j * stride + k].max(axis=(1, 2))
    return y


def receptive_field(layers):
    """layers: list of (kernel, stride). Returns the receptive field after each layer."""
    r, jump, out = 1, 1, []
    for k, s in layers:
        r += (k - 1) * jump
        jump *= s
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_forward():
    x = rng.normal(size=(3, 9, 9))
    w = rng.normal(size=(4, 3, 3, 3))
    b = rng.normal(size=4)
    for stride, pad in [(1, 0), (1, 1), (2, 1)]:
        y1 = conv2d_direct(x, w, b, stride, pad)
        y2 = conv2d_im2col(x, w, b, stride, pad)
        assert y1.shape == (4, out_size(9, 3, stride, pad), out_size(9, 3, stride, pad))
        assert np.allclose(y1, y2)
    print("  direct loops == im2col matmul for stride/padding (1,0), (1,1), (2,1);"
          f" output sizes follow floor((H+2P-K)/S)+1  OK")


def check_backward():
    x = rng.normal(size=(2, 6, 6))
    w = rng.normal(size=(3, 2, 3, 3))
    b = rng.normal(size=3)
    stride, pad = 2, 1
    upstream = rng.normal(size=conv2d_im2col(x, w, b, stride, pad).shape)

    def loss(x_, w_, b_):
        return float(np.sum(conv2d_im2col(x_, w_, b_, stride, pad) * upstream))

    gx, gw, gb = conv2d_backward(x, w, upstream, stride, pad)
    h = 1e-6
    for name, arr, grad in [("W", w, gw), ("X", x, gx), ("b", b, gb)]:
        idx = tuple(rng.integers(0, s) for s in arr.shape)
        orig = arr[idx]
        arr[idx] = orig + h
        up = loss(x, w, b)
        arr[idx] = orig - h
        down = loss(x, w, b)
        arr[idx] = orig
        numeric = (up - down) / (2 * h)
        assert abs(numeric - grad[idx]) < 1e-5, (name, numeric, grad[idx])
    print("  backward pass (dW, dX, db) matches finite differences  OK")


def check_costs():
    k, c_in, c_out, h = 3, 64, 128, 56
    params = k * k * c_in * c_out + c_out
    macs = k * k * c_in * c_out * h * h
    sep = k * k * c_in + c_in * c_out
    print(f"  3x3 conv 64->128 at 56x56: {params:,} params, {macs / 1e6:.0f}M multiply-adds")
    print(f"  depthwise separable version: {sep:,} weights ({k * k * c_in * c_out / sep:.1f}x fewer;"
          f" formula 1/C_out + 1/K^2 = {1 / c_out + 1 / k ** 2:.3f})")
    vgg = receptive_field([(3, 1)] * 3)
    mixed = receptive_field([(3, 1), (3, 2), (3, 1), (3, 1)])
    assert vgg[-1] == 7
    print(f"  receptive field: three 3x3 convs -> {vgg};  with a stride-2 layer second -> {mixed}")


def demo_edges():
    img = np.zeros((1, 12, 12))
    img[0, 3:9, 3:9] = 1.0                                    # a bright square on a dark background
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
    w = np.stack([sobel_x, sobel_x.T])[:, None]               # (2 filters, 1 channel, 3, 3)
    edges = conv2d_im2col(img, w, np.zeros(2), pad=1)
    mag = np.sqrt(edges[0] ** 2 + edges[1] ** 2)
    pooled = maxpool2d(mag[None])[0]
    chars = " .:*#"
    print("  input square      edge magnitude    after 2x2 max-pool")
    for r in range(12):
        row_in = "".join("#" if v else "." for v in img[0, r])
        row_edge = "".join(chars[min(4, int(v))] for v in mag[r])
        row_pool = "".join(chars[min(4, int(v))] for v in pooled[r // 2]) if r % 2 == 0 else ""
        print(f"  {row_in}      {row_edge}      {row_pool}")


if __name__ == "__main__":
    print("1) convolution forward: loops vs im2col")
    check_forward()
    print("2) convolution backward")
    check_backward()
    print("3) parameters, compute, receptive field")
    check_costs()
    print("4) a hand-made edge detector (what first-layer CNN filters learn on their own)")
    demo_edges()
    print("done.")
