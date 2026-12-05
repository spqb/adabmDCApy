<!-- markdownlint-disable -->

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `adabmDCA.steering.support`
Compiled Hamming costs, hard support, and an exactly sampled profile.



---

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L14"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `HammingWindow`
Inclusive substitution-distance bounds on an aligned reference.



**Args:**

 - <b>`reference`</b>:  Model-length sequence in the model alphabet.
 - <b>`minimum`</b>:  Smallest allowed number of substitutions.
 - <b>`maximum`</b>:  Largest allowed number of substitutions.

<a href="https://github.com/spqb/adabmDCApy/blob/main/<string>"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `__init__`

```python
__init__(reference: 'str', minimum: 'int', maximum: 'int') → None
```









---

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L29"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `HammingBias`
Reduced energy equal to weight times the distance from reference.



**Args:**

 - <b>`reference`</b>:  Model-length sequence in the model alphabet.
 - <b>`weight`</b>:  Cost per substitution. Positive values favor proximity.

<a href="https://github.com/spqb/adabmDCApy/blob/main/<string>"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `__init__`

```python
__init__(reference: 'str', weight: 'float') → None
```









---

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L42"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Support`
The hard constraints of steered sampling: an allowed alphabet and Hamming windows.

Every rung of a steered ladder is restricted to the sequences that use only allowed letters and whose substitution distance from each window's reference lies inside that window.



**Args:**

 - <b>`tokens`</b>:  Model alphabet, one character per state.
 - <b>`length`</b>:  Number of positions of the model.
 - <b>`allowed_tokens`</b>:  Letters allowed at every site, or `None` for the whole alphabet.
 - <b>`windows`</b>:  Hamming windows, applied jointly.



**Raises:**

 - <b>`InputValidationError`</b>:  If `allowed_tokens` is empty or not a subset of  `tokens`, a reference does not match the model, or a window is out of range.

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L60"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `__init__`

```python
__init__(
    tokens: 'str',
    length: 'int',
    allowed_tokens: 'str | None',
    windows: 'Sequence[HammingWindow]'
) → None
```








---

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L96"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `contains`

```python
contains(states: 'ndarray') → ndarray
```

Boolean mask `(N,)` of the integer `states` that satisfy every constraint.

---

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L92"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `distances`

```python
distances(states: 'ndarray') → ndarray
```

Substitution distances of integer `states` `(N, L)` from every reference, `(N, n_windows)`.

---

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L80"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `encode_references`

```python
encode_references(
    tokens: 'str',
    length: 'int',
    references: 'Sequence[str]'
) → ndarray
```

Integer states of the reference sequences, `(len(references), length)`.



**Raises:**

 - <b>`InputValidationError`</b>:  If a reference has the wrong length or a letter outside `tokens`.


---

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L104"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `ExactProfile`
Suffix log partitions and independent samples from a constrained profile.

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L107"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `__init__`

```python
__init__(fields: 'ndarray', support: 'Support') → None
```

Tabulate the suffix log partitions of the profile restricted to `support`.



**Args:**

 - <b>`fields`</b>:  Profile fields `(L, q)`.
 - <b>`support`</b>:  Constraints the samples must satisfy.



**Raises:**

 - <b>`InputValidationError`</b>:  If the table of joint Hamming counts is too large,  or the constraints leave no allowed sequence.




---

<a href="https://github.com/spqb/adabmDCApy/blob/main/adabmDCA/steering/support.py#L139"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `draw`

```python
draw(size: 'int', rng: 'Generator') → ndarray
```

Draw `size` independent exact samples, as integer states `(size, L)`.




---

_This file was automatically generated via [lazydocs](https://github.com/ml-tooling/lazydocs)._
