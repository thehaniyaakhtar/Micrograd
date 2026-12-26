# Micrograd, from scratch

A small automatic differentiation engine, written to understand what PyTorch does when you
call `.backward()`. It follows Andrej Karpathy's
[micrograd](https://github.com/karpathy/micrograd) lecture, with my own notes on each step.

**Built with:** Python, NumPy, Graphviz, Matplotlib

## What's in the notebook

`Micrograd_draft.ipynb` builds up in stages:

1. **What a derivative is**, measured by nudging an input and watching the output.
2. **A `Value` class** that remembers which operation and inputs produced it.
3. **Graph drawings** that show every value and gradient in a calculation.
4. **The chain rule by hand**, worked backwards through a single neuron with `tanh`.
5. **Automatic backpropagation**, by visiting the graph in the right order and letting each
   operation pass its gradient back.
6. **Values that are used twice**, where gradients have to add up instead of replacing each
   other.

## Run it

```bash
pip install notebook numpy matplotlib graphviz
jupyter notebook Micrograd_draft.ipynb
```

The drawings also need the [Graphviz program](https://graphviz.org/download/).
