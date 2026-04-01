### Move performance critical functions from numba to C++
Currently we have 16 functions that use numba's `njit` functionality to compile those just-in-time.
This works reasonably well but we have had problems with numba recently, namely on our MacOS CI jobs and the delay
in supporting new python versions quickly. Therefore we want to move those functions to C++ via [nanobind](https://nanobind.readthedocs.io/en/latest/) and make sure that we match the speed of numba to get rid of the `numba/llvmlite` dependency for SHAP.
Furthermore, we have one `Cython` function, which should be moved to C++ as well. Optionally, we could move the code in [`_cext`](https://github.com/shap/shap/tree/master/shap/cext) to `nanobind` as well to provide a more modern approach for C++ extensions. 

**Expected Time**: 200-250 hours<br>
**Difficulty Rating**: Medium-Hard<br>
**Potential Mentors**: Tobias Pitters

### Increase test coverage of SHAP
SHAP currently sits at around ~65% test coverage which is quite low. There is some dead code in the repository, which should be identified, flagged and excluded from test coverage reports. Furthermore we want to increase the test coverage as far as possible. 
This project involves to dive into the complete code base, understand what is used for which use cases.

**Expected Time**: 100-200 hours<br>
**Difficulty Rating**: Easy<br>
**Potential Mentors**: Tobias Pitters

### Unify SHAP value calculation from Tree-based Models

SHAP currently supports lots of small tree libraries explicitly. In
future releases we want to have this done implicitly, for more
information please read: https://github.com/shap/shap/issues/4212. Therefore the
initial plan is to prototype a TreeEnsemble.from_trees classmethod, that
generates the object necessary for SHAP to explain the model. Once this
works, we want to have an exhaustive test suite for all currently
supported models with this new behaviour. We'll target scikit-learns
tree structure, see here:
https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html.
Finally adding DeprecationWarnings to a list of models (to be defined)
will round up the feature.

**Expected Time**: 200 hours<br>
**Difficulty Rating**: Medium<br>
**Potential Mentors**: Tobias Pitters

### Restructure Plotting Behaviour
We want to restructure the plotting behaviour in SHAP, see
https://github.com/shap/shap/issues/3411 for a detailed breakdown. First
actions include getting familiar with the plotting interface, getting to
know the code and then tackling the open issues one by one.

**Expected Time**: 200 hours<br>
**Difficulty Rating**: Medium<br>
**Potential Mentors**: Tobias Pitters