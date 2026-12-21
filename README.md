# NLExpression

**Portable, Safe, Numba-Accelerated Non-Linear Computer Algebra System (CAS)**

`NLExpression` is an exact symbolic arithmetic engine designed for high-performance reduction, canonicalization, and algebraic simplification of nested powers, radicals, rationals, and complex numbers. It combines the raw execution speed of **Numba (`@njit`)** with the rich presentation capabilities of **SymPy**, making it ideal for interactive scientific computing in **Jupyter Notebook** and **IPython**.

---

## Key Features

- **Blazing-Fast Numba Kernels (`@njit`)**: Graph reduction passes are executed in compiled machine code via iterative flat DAG traversal ($O(1)$ memory overhead, zero Python recursion limits).
- **Exact Rational & Complex Reduction**:
  - Incremental $O(1)$ rational power tracking via Euclidean GCD normalization.
  - Base $-1$ phase wrapping across the $[0, 1)$ fractional window (e.g., automatically resolving $(-1)^{-1/2} \to -i$).
  - Power-of-product vertical flattening: $(A \cdot B)^x \to A^x \cdot B^x$.
  - Expansion & term collection: Distributivity of multiplication over addition with automated like-term cancellation.
- **Rich Jupyter & IPython Integration**: Seamless conversion to `sympy` expressions with native LaTeX math rendering and Unicode pretty-printing.
- **Operator Overloading**: Intuitive Python syntax (`+`, `-`, `*`, `/`, `**`) to dynamically compose and reduce algebraic expressions.
- **Zero Hard Dependencies on Numba**: Includes transparent fallback to pure Python if Numba is not installed.

---

## Prerequisites & Installation

### Requirements
- Python 3.8+
- `numpy`
- `sympy`
- *(Recommended)* `numba` for JIT compilation
- *(Optional)* `jupyter` or `ipython` for interactive notebook display

### Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/your-username/nl-expression.git
cd nl-expression
pip install numpy sympy numba
```

For interactive notebook environments:
```bash
pip install jupyterlab
```

---

## Interactive Usage (Jupyter Notebook / IPython)

We strongly recommend using `NLExpression` inside **Jupyter Notebook** or **IPython** to leverage interactive LaTeX rendering.

### 1. Basic Algebraic Simplification

```python
import sympy as sp
from nl_expression import NLExpression

# Initialize with a nested power expression
expr = NLExpression("(((7^(1/93))^46)^(1/23))^93")

# Common simplified string representation
print("Common output:", expr.common)          # Output: 49

# Evaluate to exact float/complex
print("Numeric value :", expr.eval_numeric())  # Output: 49.0

# Display as LaTeX in Jupyter Notebook
expr.sympy
```

### 2. Complex & Radical Simplifications

`NLExpression` handles higher-order roots, negative bases, and imaginary units $i$ with exact canonical reduction:

```python
# Nested radicals of negative units
z1 = NLExpression("root(sqrt(-1), 17)^51")
print(z1.common)        # Output: -i
print(z1.eval_numeric()) # Output: (-0-1j)

# Radical and power combinations
z2 = NLExpression("((3*i)^5 * root(i, 3)^6) / (i^2)")
print(z2.common)        # Output: 243 * i
```

### 3. Operator Overloading

You can build and combine expressions dynamically in Python:

```python
a = NLExpression("root(13^5, 7)")
b = NLExpression("root(13^23, 7)")
c = NLExpression("root(13^7, 7)")

# Compose using standard arithmetic operators
combined = (a * b) / c

print("Result :", combined.common)        # Output: 2197
print("Numeric:", combined.eval_numeric()) # Output: 2197.0
```

### 4. Advanced Symbolic & Hairy Equation Reduction

```python
hairy = NLExpression(
    "(((2 + 3*i)^(1/7))^28 / ((2 + 3*i)^(1/7))^14) "
    "+ ((5^(1/19))^(38/3)) * (root(i, 9)^15) "
    "+ ((x^(3/11))^22) / (x^4)"
)

# Common human-readable output
print("Common:", hairy.common)
# Output: (2 + 3 * i)^2 + (5)^(2/3) * (-1)^(5/6) + (x)^2

# LaTeX representation
print("LaTeX :", sp.latex(hairy.sympy))

# Display directly in Jupyter
display(hairy.sympy)
```

**Pretty Printed Output:**
```text
 2       5/6  2/3            2
x  + (-1)   ⋅5    + (2 + 3⋅ⅈ) 
```

---

## Output Representations

Every `NLExpression` instance exposes multiple inspection levels:

| Property | Description | Example |
| :--- | :--- | :--- |
| `expr.nl_encrypted` | The exact parsed Directed Acyclic Graph (DAG) before reduction. | `((((7)^(1 * (93)^(-1)))^(46))^(1 * (23)^(-1)))^(93)` |
| `expr.nl_fixed_point` | Canonical internal state reached after iterative reduction passes. | `(7)^(2)` |
| `expr.nl_irreducible` | Compacted structural DAG with dead nodes eliminated. | `49` |
| `expr.common` | Human-readable string with normalized roots and exponents. | `49` |
| `expr.sympy` | Unevaluated / simplified SymPy object for LaTeX export. | `sp.Integer(49)` |
| `expr.stats` | Execution metrics (allocated nodes, memory footprint, passes). | `{'dag_nodes': 22, 'memory_bytes': 528, 'reduction_passes': 2}` |

---

## Execution Verification Benchmark

Running `python nl_expression.py` executes the built-in test suite:

```text
NLExpression Portable Class | Numba @njit active: True
==============================================================================

Input Equation   : (((7^(1/93))^46)^(1/23))^93
NL Encrypted DAG : ((((7)^(1 * (93)^(-1)))^(46))^(1 * (23)^(-1)))^(93)
NL Fixed Point   : (7)^(2)
Common Output    : 49  (Nodes: 22, Bytes: 528, Passes: 2)
Numeric Result   : 49.0
SymPy Display    : 49  |  LaTeX: 49

Input Equation   : (root(13^5, 7) * root(13^23, 7)) / root(13^7, 7)
NL Encrypted DAG : ((13)^(5))^((7)^(-1)) * ((13)^(23))^((7)^(-1)) * (((13)^(7))^((7)^(-1)))^(-1)
NL Fixed Point   : 2197
Common Output    : 2197  (Nodes: 33, Bytes: 792, Passes: 2)
Numeric Result   : 2197.0
SymPy Display    : 2197  |  LaTeX: 2197

Input Equation   : root(sqrt(-1), 17)^51
NL Encrypted DAG : (((-1)^((2)^(-1)))^((17)^(-1)))^(51)
NL Fixed Point   : -1 * (-1)^((2)^(-1))
Common Output    : -i  (Nodes: 17, Bytes: 408, Passes: 3)
Numeric Result   : (-0-1j)
SymPy Display    : -I  |  LaTeX: - i

Input Equation   : ((3*i)^5 * root(i, 3)^6) / (i^3)
NL Encrypted DAG : (3 * (-1)^((2)^(-1)))^(5) * (((-1)^((2)^(-1)))^((3)^(-1)))^(6) * (((-1)^((2)^(-1)))^(3))^(-1)
NL Fixed Point   : 243
Common Output    : 243  (Nodes: 35, Bytes: 840, Passes: 2)
Numeric Result   : 243.0
SymPy Display    : 243  |  LaTeX: 243

Input Equation   : ((3*i)^5 * root(i, 3)^6) / (i^2)
NL Encrypted DAG : (3 * (-1)^((2)^(-1)))^(5) * (((-1)^((2)^(-1)))^((3)^(-1)))^(6) * (((-1)^((2)^(-1)))^(2))^(-1)
NL Fixed Point   : 243 * (-1)^((2)^(-1))
Common Output    : 243 * i  (Nodes: 30, Bytes: 720, Passes: 2)
Numeric Result   : 243j
SymPy Display    : 243*I  |  LaTeX: 243 i

Input Equation   : ((5^(1/19))^(19/37))^(74/3)
NL Encrypted DAG : (((5)^(1 * (19)^(-1)))^(19 * (37)^(-1)))^(74 * (3)^(-1))
NL Fixed Point   : (5)^(2 * (3)^(-1))
Common Output    : (5)^(2/3)  (Nodes: 21, Bytes: 504, Passes: 2)
Numeric Result   : 2.924017738212866
SymPy Display    : 5**(2/3)  |  LaTeX: 5^{\frac{2}{3}}

Operator Overloading Test ((a * b) / c) -> 2197 | Passed!
==============================================================================
ALL VERIFICATION TESTS PASSED!

==============================================================================
HAIRY EQUATION DISPLAY TEST
==============================================================================
Input Equation   : (((2 + 3*i)^(1/7))^28 / ((2 + 3*i)^(1/7))^14) + ((5^(1/19))^(38/3)) * (root(i, 9)^15) + ((x^(3/11))^22) / (x^4)
NL Encrypted DAG : (((((2 + 3 * (-1)^((2)^(-1))))^(1 * (7)^(-1)))^(28) * ((((2 + 3 * (-1)^((2)^(-1))))^(1 * (7)^(-1)))^(14))^(-1) + ((5)^(1 * (19)^(-1)))^(38 * (3)^(-1)) * (((-1)^((2)^(-1)))^((9)^(-1)))^(15)) + ((x)^(3 * (11)^(-1)))^(22) * ((x)^(4))^(-1))
NL Fixed Point   : ((((2 + 3 * (-1)^((2)^(-1))))^(2) + (5)^(2 * (3)^(-1)) * (-1)^(5 * (6)^(-1))) + (x)^(2))
Common Output    : (2 + 3 * i)^2 + (5)^(2/3) * (-1)^(5/6) + (x)^2
SymPy Display    : x**2 + ((-1)**(5/6)*5**(2/3) + (2 + 3*I)**2)
SymPy Pretty     :
 2       5/6  2/3            2
x  + (-1)   ⋅5    + (2 + 3⋅ⅈ) 
SymPy LaTeX      : x^{2} + \left(\left(-1\right)^{\frac{5}{6}} \cdot 5^{\frac{2}{3}} + \left(2 + 3 i\right)^{2}\right)
```

---


## Release Notes

**v3.3 — 2026-12-21**
- Ported the ExponentialReducer heuristics as a deep reduction phase: coprime base reduction (`84^x*126^y` → `2^(y+2x)·3^(x+2y)·7^(x+y)`), cross-base exponent merging (`2^x*3^x` → `6^x`), perfect-power cancellation (`64^(x*2^(-1))` → `8^x`), and recursive in-exponent distribution (Grand Finale → `2`); hidden large-integer common factors now cancel exactly.
- Added `positive=(...)` symbol declarations and unambiguous compound-exponent rendering (`2^(x+y)` → `(2)^(x + y)`).
- Benchmark: **26/26** ideal forms (v3.2: 13/26), 24/24 identities, 15/15 value checks, zero regressions — 100% backwards compatible. Ships `nl_benchmark.py` (Kaggle/Colab-ready, `--compare` mode).


## Technical Architecture

1. **DAG Allocation & Closure Binding**:
   Numba's typing engine can fail when inspecting custom Python classes. `NLExpression` compiles `@njit` kernels via closures over primitive NumPy `int64` 2D arrays (`[op, arg1, arg2]`), isolating compiled routines from Python object dispatch.
2. **Topological Order Guarantee**:
   All node allocations strictly ensure `child_index < parent_index`, allowing bottom-up transformations to be 100% iterative without recursion.
3. **Canonical Normalization Window**:
   Fractional powers of $-1$ are normalized into:
   $$(-1)^{p/q} = (-1)^{\lfloor p/q \rfloor} \cdot (-1)^{(p \pmod q)/q}$$
   preventing phase accumulation or branch ambiguity across complex reductions.

---

## License

MIT License. Free for academic, personal, and commercial use.

MIT License. Free for academic, personal, and commercial use.
