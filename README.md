
# NumPy – Complete Guide to Numerical Computing with Python

A comprehensive, hands-on guide to **NumPy (Numerical Python)** covering everything from basic array creation to advanced array manipulation, mathematical computations, and linear algebra.

This repository is designed as a self-contained learning resource. Anyone can use it to understand NumPy concepts, explore practical examples, and build a strong foundation for Data Science, Machine Learning, and Artificial Intelligence.

---

## Table of Contents

1. [Introduction to NumPy](#1-introduction-to-numpy)
2. [Installation and Setup](#2-installation-and-setup)
3. [Understanding NumPy Arrays](#3-understanding-numpy-arrays)
4. [Array Creation Functions](#4-array-creation-functions)
5. [Random Number Generation](#5-random-number-generation)
6. [Array Attributes](#6-array-attributes)
7. [Array Methods](#7-array-methods)
8. [Indexing and Slicing](#8-indexing-and-slicing)
9. [Array Operations](#9-array-operations)
10. [Broadcasting](#10-broadcasting)
11. [Reshaping and Resizing](#11-reshaping-and-resizing)
12. [Copying Arrays](#12-copying-arrays)
13. [Mathematical Operations](#13-mathematical-operations)
14. [Statistical Operations](#14-statistical-operations)
15. [Matrix Operations](#15-matrix-operations)
16. [Stacking Arrays](#16-stacking-arrays)
17. [Splitting Arrays](#17-splitting-arrays)
18. [Sorting and Searching](#18-sorting-and-searching)
19. [Filtering Arrays](#19-filtering-arrays)
20. [Handling Missing Values](#20-handling-missing-values)
21. [Linear Algebra](#21-linear-algebra)
22. [Practical Examples](#22-practical-examples)
23. [NumPy vs Python Lists](#23-numpy-vs-python-lists)
24. [Common Mistakes](#24-common-mistakes)
25. [Practice Exercises](#25-practice-exercises)
26. [Useful NumPy Functions](#26-useful-numpy-functions)

---

# 1. Introduction to NumPy

## What is NumPy?

NumPy stands for **Numerical Python**. It is a fundamental Python library used for numerical computing, scientific calculations, and efficient manipulation of multidimensional arrays.

It provides a powerful data structure called `ndarray` (N-dimensional array), which allows us to perform mathematical operations on large datasets efficiently.

## Why NumPy?

- Faster numerical computations compared to traditional Python lists.
- Efficient memory management.
- Supports multidimensional arrays.
- Provides mathematical and statistical functions.
- Supports broadcasting and vectorized operations.
- Provides tools for linear algebra and scientific computing.
- Forms the foundation of libraries such as Pandas, SciPy, and Scikit-learn.

## Importing NumPy

```python
import numpy as np
```

`np` is the standard alias used for importing NumPy.

---

# 2. Installation and Setup

Install NumPy using pip:

```bash
pip install numpy
```

Verify the installation:

```python
import numpy as np

print(np.__version__)
```

---

# 3. Understanding NumPy Arrays

An array is a collection of elements stored in a structured format.

NumPy arrays can have multiple dimensions.

### 1. Zero-Dimensional Array (Scalar)

An array containing a single element.

```python
arr = np.array(10)

print(arr)
print(arr.ndim)
```

Output:

```text
10
0
```

### 2. One-Dimensional Array (1D)

A simple collection of elements.

```python
arr = np.array([10, 20, 30, 40])

print(arr)
print(arr.ndim)
```

Output:

```text
[10 20 30 40]
1
```

### 3. Two-Dimensional Array (2D)

An array containing rows and columns.

```python
arr = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print(arr)
print(arr.ndim)
```

Output:

```text
[[1 2 3]
 [4 5 6]]
2
```

### 4. Three-Dimensional Array (3D)

An array containing multiple 2D arrays.

```python
arr = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

print(arr)
print(arr.ndim)
```

Output:

```text
[[[1 2]
  [3 4]]

 [[5 6]
  [7 8]]]
3
```

**Important:** NumPy supports arrays with any number of dimensions.

---

# 4. Array Creation Functions

NumPy provides multiple functions to create arrays.

## 4.1 np.array()

Creates an array from Python lists or tuples.

```python
arr = np.array([10, 20, 30, 40])

print(arr)
```

## 4.2 np.zeros()

Creates an array filled with zeros.

```python
arr = np.zeros((2, 3))

print(arr)
```

Output:

```text
[[0. 0. 0.]
 [0. 0. 0.]]
```

## 4.3 np.ones()

Creates an array filled with ones.

```python
arr = np.ones((2, 3))

print(arr)
```

## 4.4 np.full()

Creates an array filled with a specified value.

```python
arr = np.full((2, 3), 7)

print(arr)
```

Output:

```text
[[7 7 7]
 [7 7 7]]
```

## 4.5 np.empty()

Creates an array without initializing its elements to a specific value.

```python
arr = np.empty((2, 3))

print(arr)
```

**Note:** The initial values are not guaranteed to be zero.

## 4.6 np.arange()

Creates an array containing values within a specified range.

Syntax:

```python
np.arange(start, stop, step)
```

Example:

```python
arr = np.arange(1, 10, 2)

print(arr)
```

Output:

```text
[1 3 5 7 9]
```

The stop value is excluded.

## 4.7 np.linspace()

Creates evenly spaced values between two endpoints.

```python
arr = np.linspace(1, 10, 5)

print(arr)
```

Output:

```text
[ 1.    3.25  5.5   7.75 10.  ]
```

Unlike `arange()`, the endpoint is included by default.

## 4.8 np.eye()

Creates an identity matrix.

```python
arr = np.eye(3)

print(arr)
```

Output:

```text
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
```

## 4.9 np.identity()

Creates a square identity matrix.

```python
arr = np.identity(3)

print(arr)
```

---

# 5. Random Number Generation

NumPy provides a random module for generating random numbers and arrays.

Modern NumPy code can use `default_rng()`.

```python
rng = np.random.default_rng(42)
```

## 5.1 Random Integer

```python
arr = rng.integers(1, 100, size=5)

print(arr)
```

Generates five random integers from 1 to 99.

## 5.2 Random Decimal Values

```python
arr = rng.random(5)

print(arr)
```

Generates random floating-point values between 0 and 1.

## 5.3 Random Normal Distribution

```python
arr = rng.normal(0, 1, size=5)

print(arr)
```

Generates values from a normal distribution with mean 0 and standard deviation 1.

## 5.4 Random Choice

```python
arr = rng.choice([10, 20, 30, 40], size=3)

print(arr)
```

Selects random elements from a given collection.

## 5.5 Shuffle an Array

```python
arr = np.array([1, 2, 3, 4, 5])

rng.shuffle(arr)

print(arr)
```

Shuffles the array in place.

---

# 6. Array Attributes

Attributes provide information about an array.

```python
arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])
```

| Attribute | Description |
|---|---|
| `arr.ndim` | Number of dimensions |
| `arr.shape` | Shape of the array |
| `arr.size` | Total number of elements |
| `arr.dtype` | Data type of elements |
| `arr.itemsize` | Memory occupied by each element in bytes |
| `arr.nbytes` | Total memory occupied by array elements |
| `arr.T` | Transpose of the array |

Examples:

```python
print(arr.ndim)      # 2
print(arr.shape)     # (2, 3)
print(arr.size)      # 6
print(arr.dtype)     # int64 (platform dependent)
print(arr.itemsize)  # Bytes per element
print(arr.nbytes)    # Total element memory
print(arr.T)         # Transposed array
```

---

# 7. Array Methods

Array methods help manipulate and analyze existing arrays.

## 7.1 astype()

Changes the data type of an array.

```python
arr = np.array([1, 2, 3, 4])

new_arr = arr.astype(float)

print(new_arr)
print(new_arr.dtype)
```

## 7.2 copy()

Creates an independent copy of an array.

```python
arr = np.array([10, 20, 30])

new_arr = arr.copy()

new_arr[0] = 100

print(arr)
print(new_arr)
```

## 7.3 flatten()

Returns a flattened copy of the array.

```python
arr = np.array([[1, 2], [3, 4]])

print(arr.flatten())
```

Output:

```text
[1 2 3 4]
```

## 7.4 ravel()

Returns a flattened view whenever possible.

```python
print(arr.ravel())
```

## 7.5 tolist()

Converts a NumPy array into a Python list.

```python
print(arr.tolist())
```

## 7.6 fill()

Fills an existing array with a specified value.

```python
arr = np.array([1, 2, 3])

arr.fill(9)

print(arr)
```

Output:

```text
[9 9 9]
```

---

# 8. Indexing and Slicing

Indexing and slicing allow us to access specific elements or portions of an array.

## 8.1 One-Dimensional Indexing

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr[0])   # First element
print(arr[2])   # Third element
print(arr[-1])  # Last element
```

## 8.2 One-Dimensional Slicing

Syntax:

```python
array[start:stop:step]
```

Example:

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr[1:4])
print(arr[:3])
print(arr[2:])
print(arr[::2])
print(arr[::-1])
```

Output:

```text
[20 30 40]
[10 20 30]
[30 40 50]
[10 30 50]
[50 40 30 20 10]
```

## 8.3 Two-Dimensional Indexing

```python
arr = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print(arr[0, 1])  # Row 0, Column 1
print(arr[2, 2])  # Row 2, Column 2
```

Output:

```text
20
90
```

## 8.4 Two-Dimensional Slicing

```python
print(arr[0:2, 1:3])
```

Output:

```text
[[20 30]
 [50 60]]
```

## 8.5 Boolean Indexing

Select elements based on a condition.

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr[arr > 25])
```

Output:

```text
[30 40 50]
```

## 8.6 Fancy Indexing

Access multiple elements using index positions.

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr[[0, 2, 4]])
```

Output:

```text
[10 30 50]
```

**Important:** Basic slicing generally returns a view, whereas advanced indexing generally returns a copy.

---

# 9. Array Operations

NumPy supports vectorized operations, allowing calculations directly on arrays without writing explicit loops.

```python
a = np.array([10, 20, 30])
b = np.array([1, 2, 3])
```

## 9.1 Arithmetic Operations

| Operation | Operator |
|---|---|
| Addition | `+` |
| Subtraction | `-` |
| Multiplication | `*` |
| Division | `/` |
| Floor Division | `//` |
| Modulus | `%` |
| Power | `**` |

Examples:

```python
print(a + b)
print(a - b)
print(a * b)
print(a / b)
print(a // b)
print(a % b)
print(a ** 2)
```

## 9.2 Comparison Operations

```python
print(a > 15)
print(a < 25)
print(a == 20)
print(a != 20)
```

Returns Boolean arrays.

## 9.3 Logical Operations

```python
print(np.logical_and(a > 10, a < 30))
print(np.logical_or(a < 20, a > 25))
print(np.logical_not(a > 20))
```

## 9.4 Aggregate Operations

```python
arr = np.array([10, 20, 30, 40])

print(np.sum(arr))   # 100
print(np.prod(arr))  # 240000
print(np.min(arr))   # 10
print(np.max(arr))   # 40
print(np.mean(arr))  # 25.0
```

---

# 10. Broadcasting

Broadcasting allows NumPy to perform operations between arrays of different shapes without explicitly creating copies of the smaller array.

Example:

```python
arr = np.array([10, 20, 30])

print(arr + 5)
```

Output:

```text
[15 25 35]
```

Here, the scalar `5` is effectively applied to every element.

## Broadcasting Between Arrays

```python
a = np.array([[1], [2], [3]])
b = np.array([10, 20, 30])

print(a + b)
```

Output:

```text
[[11 21 31]
 [12 22 32]
 [13 23 33]]
```

## Broadcasting Rules

Two dimensions are compatible when:

1. Their sizes are equal.
2. One of their sizes is 1.
3. Missing dimensions are treated as having size 1.

If these conditions are not satisfied, NumPy raises a broadcasting error.

---

# 11. Reshaping and Resizing

Reshaping changes the dimensions of an array without changing its data.

## 11.1 reshape()

```python
arr = np.arange(1, 13)

new_arr = arr.reshape(3, 4)

print(new_arr)
```

Output:

```text
[[ 1  2  3  4]
 [ 5  6  7  8]
 [ 9 10 11 12]]
```

The total number of elements must remain the same.

## 11.2 Using -1

NumPy automatically calculates the missing dimension.

```python
arr = np.arange(1, 13)

print(arr.reshape(3, -1))
```

## 11.3 resize()

Changes the shape of an array in place.

```python
arr = np.array([1, 2, 3, 4])

arr.resize(2, 3)

print(arr)
```

If additional elements are required, NumPy fills them with zeros by default.

## 11.4 transpose()

Changes rows into columns and columns into rows.

```python
arr = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print(arr.T)
```

Output:

```text
[[1 4]
 [2 5]
 [3 6]]
```

## 11.5 expand_dims()

Adds a new dimension.

```python
arr = np.array([1, 2, 3])

new_arr = np.expand_dims(arr, axis=0)

print(new_arr.shape)
```

Output:

```text
(1, 3)
```

## 11.6 squeeze()

Removes dimensions of size 1.

```python
arr = np.array([[1, 2, 3]])

print(np.squeeze(arr).shape)
```

Output:

```text
(3,)
```

---

# 12. Copying Arrays

Understanding copying is important when working with NumPy arrays.

## 12.1 Shallow Copy / View

A view shares the underlying data with the original array.

```python
arr = np.array([10, 20, 30, 40])

new_arr = arr.view()

new_arr[0] = 100

print(arr)
print(new_arr)
```

Output:

```text
[100  20  30  40]
[100  20  30  40]
```

Changes to shared elements are visible in both arrays.

## 12.2 Deep Copy

A deep copy creates an independent array with its own data.

```python
arr = np.array([10, 20, 30, 40])

new_arr = arr.copy()

new_arr[0] = 100

print(arr)
print(new_arr)
```

Output:

```text
[10 20 30 40]
[100  20  30  40]
```

Changes in the copied array do not affect the original.

**Remember:**
- `view()` → Shares data.
- `copy()` → Independent data.

---

# 13. Mathematical Operations

NumPy provides built-in mathematical functions.

```python
arr = np.array([1, 4, 9, 16, 25])
```

| Function | Purpose |
|---|---|
| `np.sqrt()` | Square root |
| `np.square()` | Square of elements |
| `np.power()` | Power calculation |
| `np.exp()` | Exponential |
| `np.log()` | Natural logarithm |
| `np.log10()` | Base-10 logarithm |
| `np.sin()` | Sine |
| `np.cos()` | Cosine |
| `np.tan()` | Tangent |
| `np.abs()` | Absolute values |
| `np.round()` | Rounding |
| `np.floor()` | Rounds down |
| `np.ceil()` | Rounds up |

Examples:

```python
print(np.sqrt(arr))
print(np.square(arr))
print(np.exp(arr))
print(np.log(arr))
print(np.abs([-10, 20, -30]))
print(np.round([1.234, 2.567], 2))
```

**Note:** Trigonometric functions use radians, not degrees.

---

# 14. Statistical Operations

NumPy can calculate statistical values from arrays.

```python
arr = np.array([10, 20, 30, 40, 50])
```

| Function | Description |
|---|---|
| `np.mean()` | Average |
| `np.median()` | Middle value |
| `np.std()` | Standard deviation |
| `np.var()` | Variance |
| `np.min()` | Minimum |
| `np.max()` | Maximum |
| `np.sum()` | Sum |
| `np.percentile()` | Percentile |
| `np.argmax()` | Index of maximum |
| `np.argmin()` | Index of minimum |

Examples:

```python
print(np.mean(arr))       # 30.0
print(np.median(arr))     # 30.0
print(np.std(arr))
print(np.var(arr))
print(np.argmax(arr))     # 4
print(np.argmin(arr))     # 0
print(np.percentile(arr, 50))
```

## Axis Parameter

The `axis` parameter controls the direction of an operation.

```python
arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print(np.sum(arr, axis=0))
print(np.sum(arr, axis=1))
```

Output:

```text
[50 70 90]
[ 60 150]
```

- `axis=0` → Performs the operation vertically, across rows.
- `axis=1` → Performs the operation horizontally, across columns.

---

# 15. Matrix Operations

NumPy provides multiple operations for working with matrices.

```python
a = np.array([
    [1, 2],
    [3, 4]
])

b = np.array([
    [5, 6],
    [7, 8]
])
```

## 15.1 Matrix Addition

```python
print(a + b)
```

## 15.2 Matrix Subtraction

```python
print(a - b)
```

## 15.3 Element-wise Multiplication

```python
print(a * b)
```

## 15.4 Matrix Multiplication

```python
print(a @ b)
```

Alternatively:

```python
print(np.matmul(a, b))
```

## 15.5 Transpose

```python
print(a.T)
```

## 15.6 Determinant

```python
print(np.linalg.det(a))
```

## 15.7 Inverse

```python
print(np.linalg.inv(a))
```

**Important:** Element-wise multiplication (`*`) and matrix multiplication (`@`) are different operations.

---

# 16. Stacking Arrays

Stacking combines multiple arrays into a single array.

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
```

## 16.1 concatenate()

Joins arrays along an existing axis.

```python
print(np.concatenate((a, b)))
```

Output:

```text
[1 2 3 4 5 6]
```

## 16.2 vstack()

Stacks arrays vertically.

```python
print(np.vstack((a, b)))
```

Output:

```text
[[1 2 3]
 [4 5 6]]
```

## 16.3 hstack()

Stacks arrays horizontally.

```python
print(np.hstack((a, b)))
```

Output:

```text
[1 2 3 4 5 6]
```

## 16.4 dstack()

Stacks arrays along the third axis.

```python
print(np.dstack((a, b)))
```

## 16.5 column_stack()

Stacks 1D arrays as columns.

```python
print(np.column_stack((a, b)))
```

Output:

```text
[[1 4]
 [2 5]
 [3 6]]
```

---

# 17. Splitting Arrays

Splitting divides one array into multiple smaller arrays.

```python
arr = np.array([10, 20, 30, 40, 50, 60])
```

## 17.1 split()

Divides an array into equal-sized parts.

```python
result = np.split(arr, 3)

print(result)
```

Output:

```text
[array([10, 20]), array([30, 40]), array([50, 60])]
```

## 17.2 array_split()

Allows unequal-sized splits.

```python
result = np.array_split(arr, 4)

print(result)
```

## 17.3 hsplit()

Splits an array horizontally.

```python
arr = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])

print(np.hsplit(arr, 2))
```

## 17.4 vsplit()

Splits an array vertically.

```python
print(np.vsplit(arr, 2))
```

---

# 18. Sorting and Searching

## 18.1 sort()

Sorts an array.

```python
arr = np.array([50, 10, 40, 20, 30])

print(np.sort(arr))
```

Output:

```text
[10 20 30 40 50]
```

## 18.2 argsort()

Returns the indices that would sort an array.

```python
print(np.argsort(arr))
```

## 18.3 where()

Returns indices where a condition is true.

```python
arr = np.array([10, 20, 30, 40])

print(np.where(arr > 20))
```

## 18.4 searchsorted()

Finds the insertion position for a value in a sorted array.

```python
arr = np.array([10, 20, 30, 40])

print(np.searchsorted(arr, 25))
```

Output:

```text
2
```

## 18.5 unique()

Returns unique elements.

```python
arr = np.array([10, 20, 20, 30, 30, 40])

print(np.unique(arr))
```

Output:

```text
[10 20 30 40]
```

---

# 19. Filtering Arrays

Filtering allows us to extract elements based on specific conditions.

## 19.1 Boolean Filtering

```python
arr = np.array([10, 20, 30, 40, 50])

filtered = arr[arr > 25]

print(filtered)
```

Output:

```text
[30 40 50]
```

## 19.2 Multiple Conditions

Use `&` for AND and `|` for OR.

```python
arr = np.array([10, 20, 30, 40, 50])

result = arr[(arr > 20) & (arr < 50)]

print(result)
```

Output:

```text
[30 40]
```

## 19.3 Using np.where()

```python
arr = np.array([10, 20, 30, 40])

result = np.where(arr > 20, "High", "Low")

print(result)
```

Output:

```text
['Low' 'Low' 'High' 'High']
```

---

# 20. Handling Missing Values

NumPy provides functions to identify and handle missing numerical values represented by `NaN`.

```python
arr = np.array([10, 20, np.nan, 40, np.nan])
```

## 20.1 Detect Missing Values

```python
print(np.isnan(arr))
```

## 20.2 Count Missing Values

```python
print(np.isnan(arr).sum())
```

## 20.3 Remove Missing Values

```python
cleaned = arr[~np.isnan(arr)]

print(cleaned)
```

Output:

```text
[10. 20. 40.]
```

## 20.4 Calculate Mean Ignoring NaN

```python
print(np.nanmean(arr))
```

Other useful functions:

- `np.nansum()`
- `np.nanmin()`
- `np.nanmax()`
- `np.nanmedian()`
- `np.nanstd()`

---

# 21. Linear Algebra

NumPy provides the `linalg` module for mathematical and scientific computations involving matrices.

```python
import numpy as np

a = np.array([
    [1, 2],
    [3, 4]
])
```

| Function | Description |
|---|---|
| `np.linalg.det()` | Determinant |
| `np.linalg.inv()` | Matrix inverse |
| `np.linalg.matrix_rank()` | Matrix rank |
| `np.linalg.eig()` | Eigenvalues and eigenvectors |
| `np.linalg.svd()` | Singular Value Decomposition |
| `np.linalg.solve()` | Solves linear equations |
| `np.linalg.norm()` | Calculates matrix/vector norm |

Examples:

```python
print(np.linalg.det(a))
print(np.linalg.inv(a))
print(np.linalg.matrix_rank(a))
```

## Solving Linear Equations

For equations represented by:

`Ax = b`

```python
A = np.array([
    [2, 1],
    [1, 3]
])

b = np.array([5, 6])

solution = np.linalg.solve(A, b)

print(solution)
```

---

# 22. Practical Examples

## Example 1: Student Marks Analysis

```python
import numpy as np

marks = np.array([85, 90, 78, 92, 88])

print("Total:", np.sum(marks))
print("Average:", np.mean(marks))
print("Highest:", np.max(marks))
print("Lowest:", np.min(marks))
print("Standard Deviation:", np.std(marks))
```

## Example 2: Extracting Even Numbers

```python
arr = np.arange(1, 21)

even_numbers = arr[arr % 2 == 0]

print(even_numbers)
```

## Example 3: Normalizing Data

Normalization using Min-Max scaling:

```python
data = np.array([10, 20, 30, 40, 50])

normalized = (data - np.min(data)) / (np.max(data) - np.min(data))

print(normalized)
```

Output:

```text
[0.   0.25 0.5  0.75 1.  ]
```

## Example 4: Working with a Dataset

```python
data = np.array([
    [80, 85, 90],
    [70, 75, 80],
    [90, 95, 85]
])

print("Student A Average:", np.mean(data[0]))
print("Subject-wise Average:", np.mean(data, axis=0))
print("Highest Marks:", np.max(data))
```

---

# 23. NumPy vs Python Lists

| Feature | Python Lists | NumPy Arrays |
|---|---|---|
| Data Types | Can store mixed types | Usually homogeneous |
| Performance | Slower for numerical operations | Generally faster |
| Memory | More overhead | More memory-efficient for numerical data |
| Mathematical Operations | Often require loops | Vectorized operations |
| Multidimensional Data | Nested lists | Native multidimensional arrays |
| Broadcasting | Not supported natively | Supported |

Example:

```python
# Python List
a = [1, 2, 3]
b = [4, 5, 6]

# List concatenation
print(a + b)

# NumPy Array
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# Element-wise addition
print(a + b)
```

Output:

```text
[1, 2, 3, 4, 5, 6]
[5 7 9]
```

---

# 24. Common Mistakes

| Mistake | Explanation |
|---|---|
| Incorrect shape | Reshaping requires a compatible number of elements |
| Broadcasting errors | Array dimensions must be compatible |
| Confusing `*` and `@` | Element-wise multiplication is different from matrix multiplication |
| Forgetting axis | Aggregation results depend on the selected axis |
| Modifying a view | Changes may affect the original array |
| Integer division assumptions | `/` generally returns floating-point results |
| Comparing with NaN | Use `np.isnan()` instead of `== np.nan` |
| Mixed data types | NumPy may convert elements to a common data type |

---

# 25. Practice Exercises

Test your understanding by solving these exercises independently.

### Beginner Level

1. Create a NumPy array containing numbers from 1 to 20.
2. Create a 3×3 matrix filled with zeros.
3. Generate an array of 10 random integers.
4. Find the shape, size, and dimensions of an array.
5. Extract the first five elements from an array.
6. Extract all even numbers from an array.

### Intermediate Level

7. Reshape a 1D array into a 3×3 matrix.
8. Calculate the mean, median, and standard deviation.
9. Perform addition and multiplication on two arrays.
10. Demonstrate broadcasting using two different-shaped arrays.
11. Create a deep copy and modify it without changing the original.
12. Stack two arrays vertically and horizontally.
13. Split an array into three equal parts.
14. Find unique elements and sort an array.

### Advanced Level

15. Perform matrix multiplication on two matrices.
16. Calculate the determinant and inverse of a matrix.
17. Normalize a numerical dataset using Min-Max scaling.
18. Solve a system of linear equations using NumPy.
19. Calculate column-wise and row-wise statistics.
20. Build a small student marks analysis program using NumPy.

---

# 26. Useful NumPy Functions

A quick reference of commonly used NumPy functions.

| Category | Functions |
|---|---|
| Array Creation | `array()`, `zeros()`, `ones()`, `full()`, `empty()` |
| Range Generation | `arange()`, `linspace()` |
| Random | `random()`, `integers()`, `choice()`, `shuffle()` |
| Attributes | `ndim`, `shape`, `size`, `dtype`, `itemsize` |
| Manipulation | `reshape()`, `resize()`, `transpose()`, `flatten()`, `ravel()` |
| Indexing | `where()`, `take()`, `nonzero()` |
| Mathematical | `sqrt()`, `exp()`, `log()`, `power()`, `abs()` |
| Statistical | `mean()`, `median()`, `std()`, `var()`, `percentile()` |
| Joining | `concatenate()`, `stack()`, `vstack()`, `hstack()` |
| Splitting | `split()`, `array_split()`, `hsplit()`, `vsplit()` |
| Sorting | `sort()`, `argsort()`, `unique()` |
| Linear Algebra | `det()`, `inv()`, `solve()`, `eig()`, `svd()` |
| Missing Values | `isnan()`, `nanmean()`, `nansum()` |

---

## Learning Progress

This repository contains practical implementations of NumPy concepts, organized through individual learning topics and code examples.

The focus is on understanding concepts through implementation rather than simply memorizing functions.

## Tech Stack

- **Language:** Python
- **Library:** NumPy
- **Environment:** VS Code

## Author

**Lakshya Gaur**

[GitHub](https://github.com/gaurlakshya795262008)

---

If you find this repository useful, consider giving it a ⭐.

**Keep Learning. Keep Building.**
