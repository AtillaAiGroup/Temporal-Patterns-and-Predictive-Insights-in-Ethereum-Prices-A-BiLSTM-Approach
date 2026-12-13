# LSTM and BiLSTM theory

## Why recurrent networks for prices?

A price series is ordered: what happened yesterday conditions what is
plausible today. A recurrent network processes the series step by step,
carrying a hidden state that summarises the past. Vanilla RNNs struggle
to learn dependencies spanning many steps because gradients through time
vanish or explode. The Long Short-Term Memory network (Hochreiter &
Schmidhuber, 1997) fixes this with a separate **cell state** whose
updates are additive and gated, giving gradients a near-identity path
through time.

## The LSTM cell

At each step the cell receives input `x_t`, previous hidden state
`h_{t-1}` and previous cell state `c_{t-1}`, and computes four gates:

```
i_t = sigmoid(W_i [x_t; h_{t-1}] + b_i)    input gate:  how much to write
f_t = sigmoid(W_f [x_t; h_{t-1}] + b_f)    forget gate: how much to keep
g_t = tanh   (W_g [x_t; h_{t-1}] + b_g)    candidate content
o_t = sigmoid(W_o [x_t; h_{t-1}] + b_o)    output gate: how much to read
c_t = f_t * c_{t-1} + i_t * g_t
h_t = o_t * tanh(c_t)
```

(`*` is elementwise.) The forget-gate bias is initialised to 1.0
(Jozefowicz et al., 2015) so the cell starts out remembering.

## Bidirectionality

A BiLSTM runs one LSTM left-to-right and another right-to-left over the
same input window and combines their representations (Schuster & Paliwal,
1997). For forecasting this needs care: bidirectionality is legitimate
only over the **observed past window**. Here both directions see exactly
the window ending at time `t`, and the target is the return from `t` to
`t+1`, which neither direction ever sees. See `leakage.md`.

This implementation concatenates the forward layer's final hidden state
(most recently informed by the end of the window) with the backward
layer's final hidden state (most recently informed by its start) and
feeds the `2H` vector to a linear head.

## Training: BPTT and Adam

Gradients are computed by backpropagation through time: the network is
unrolled over the window and the chain rule applied step by step in
reverse. The hand-written backward pass in `src/eth_bilstm/lstm.py` is
verified against central-difference numerical gradients for **every**
parameter in `tests/test_gradient_check.py` (worst relative error
< 1e-5). Parameters are updated with Adam (Kingma & Ba, 2015), with
global-norm gradient clipping as a guard against exploding gradients.

## References

- Hochreiter, S. & Schmidhuber, J. (1997). Long short-term memory.
  *Neural Computation*, 9(8), 1735-1780.
- Schuster, M. & Paliwal, K. K. (1997). Bidirectional recurrent neural
  networks. *IEEE Transactions on Signal Processing*, 45(11), 2673-2681.
- Jozefowicz, R., Zaremba, W. & Sutskever, I. (2015). An empirical
  exploration of LSTM network architectures. *ICML*.
- Kingma, D. P. & Ba, J. (2015). Adam: a method for stochastic
  optimization. *ICLR*.
