"""
YCgCo-R Colour Encoding
=======================

Define the *YCgCo-R* reversible colour encoding related transformations:

-   :func:`colour.RGB_to_YCgCo_R`
-   :func:`colour.YCgCo_R_to_RGB`

*YCgCo-R* is the reversible, integer-to-integer variant of the *YCgCo* colour
encoding. Contrary to :func:`colour.RGB_to_YCoCg`, which is defined by a
floating-point matrix, it is implemented with a lifting scheme (*S-transform*)
using only additions and arithmetic right-shifts. This makes the transformation
*bit-exact* invertible, i.e. the original integer *RGB* code values are
recovered exactly from the *YCgCo-R* code values.

The following methods are supported:

-   *YCgCo-R* and *YCgCo-Ro* : *odd* variant, adding 1 bit to the chroma
    channels (:cite:`Malvar2003`, ``MatrixCoefficients`` 17 of
    :cite:`InternationalTelecommunicationUnion2024`).
-   *YCgCo-Re* : *even* variant, adding 2 bits to the chroma channels
    (``MatrixCoefficients`` 16 of
    :cite:`InternationalTelecommunicationUnion2024`).

References
----------
-   :cite:`InternationalTelecommunicationUnion2024` : International
    Telecommunication Union. (2024). Recommendation ITU-T H.273 -
    Coding-independent code points for video signal type identification.
    https://www.itu.int/rec/T-REC-H.273
-   :cite:`Malvar2003` : Malvar, H., & Sullivan, G. (2003). YCoCg-R: A Color
    Space with RGB Reversibility and Low Dynamic Range.
    https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/\
Malvar_Sullivan_YCoCg-R_JVT-I014r3-2.pdf
"""

from __future__ import annotations

import typing

from colour.constants import DTYPE_INT_DEFAULT
from colour.utilities import (
    CanonicalMapping,
    as_int_array,
    tsplit,
    tstack,
    validate_method,
)

if typing.TYPE_CHECKING:
    from colour.hints import ArrayLike, Literal, NDArrayInt

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Development"

__all__ = [
    "YCGCO_R_METHODS",
    "RGB_to_YCgCo_R",
    "YCgCo_R_to_RGB",
]

YCGCO_R_METHODS: CanonicalMapping = CanonicalMapping(
    {
        "YCgCo-R": 1,
        "YCgCo-Re": 2,
        "YCgCo-Ro": 1,
    }
)
"""
Supported *YCgCo-R* methods, i.e. the number of bits added to the chroma
channels: the *odd* variants *YCgCo-R* and *YCgCo-Ro* add 1 bit while the
*even* variant *YCgCo-Re* adds 2 bits.

References
----------
:cite:`InternationalTelecommunicationUnion2024`, :cite:`Malvar2003`
"""


def RGB_to_YCgCo_R(
    RGB: ArrayLike,
    bit_depth: int = 8,
    method: Literal["YCgCo-R", "YCgCo-Re", "YCgCo-Ro"] | str = "YCgCo-Ro",
) -> NDArrayInt:
    """
    Convert an array of integer *RGB* code values to the corresponding
    *YCgCo-R* reversible colour encoding code values array.

    The transformation is a lifting scheme (*S-transform*) and is *bit-exact*
    invertible with :func:`colour.YCgCo_R_to_RGB`. The *Y* channel is returned
    at ``bit_depth`` bits while the *Cg* and *Co* channels are centred, unsigned
    and returned at ``bit_depth`` plus 1 bit (*YCgCo-R*, *YCgCo-Ro*) or 2 bits
    (*YCgCo-Re*).

    Parameters
    ----------
    RGB
        Input integer *RGB* code values array in domain
        [0, 2 ** ``bit_depth`` - 1].
    bit_depth
        Bit-depth of the input *RGB* code values.
    method
        Reversible transformation method.

    Returns
    -------
    :class:`numpy.ndarray`
        Integer *YCgCo-R* colour encoding code values array.

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2024`, :cite:`Malvar2003`

    Examples
    --------
    >>> import numpy as np
    >>> RGB_to_YCgCo_R(np.array([200, 100, 50]))
    array([112, 231, 406])
    >>> RGB_to_YCgCo_R(np.array([200, 100, 50]), method="YCgCo-Re")
    array([112, 487, 662])
    """

    method = validate_method(method, tuple(YCGCO_R_METHODS))
    offset = 1 << (bit_depth + YCGCO_R_METHODS[method] - 1)

    RGB = as_int_array(RGB)
    R, G, B = tsplit(RGB, dtype=DTYPE_INT_DEFAULT)

    Co = R - B
    t = B + (Co >> 1)
    Cg = G - t
    Y = t + (Cg >> 1)

    return tstack([Y, Cg + offset, Co + offset], dtype=DTYPE_INT_DEFAULT)


def YCgCo_R_to_RGB(
    YCgCo_R: ArrayLike,
    bit_depth: int = 8,
    method: Literal["YCgCo-R", "YCgCo-Re", "YCgCo-Ro"] | str = "YCgCo-Ro",
) -> NDArrayInt:
    """
    Convert an array of integer *YCgCo-R* reversible colour encoding code values
    to the corresponding *RGB* code values array.

    The transformation is the *bit-exact* inverse of
    :func:`colour.RGB_to_YCgCo_R`.

    Parameters
    ----------
    YCgCo_R
        Input integer *YCgCo-R* colour encoding code values array.
    bit_depth
        Bit-depth of the output *RGB* code values.
    method
        Reversible transformation method.

    Returns
    -------
    :class:`numpy.ndarray`
        Output integer *RGB* code values array in range
        [0, 2 ** ``bit_depth`` - 1].

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2024`, :cite:`Malvar2003`

    Examples
    --------
    >>> import numpy as np
    >>> YCgCo_R_to_RGB(np.array([112, 231, 406]))
    array([200, 100,  50])
    >>> YCgCo_R_to_RGB(np.array([112, 487, 662]), method="YCgCo-Re")
    array([200, 100,  50])
    """

    method = validate_method(method, tuple(YCGCO_R_METHODS))
    offset = 1 << (bit_depth + YCGCO_R_METHODS[method] - 1)

    YCgCo_R = as_int_array(YCgCo_R)
    Y, Cg, Co = tsplit(YCgCo_R, dtype=DTYPE_INT_DEFAULT)
    Cg = Cg - offset
    Co = Co - offset

    t = Y - (Cg >> 1)
    G = t + Cg
    B = t - (Co >> 1)
    R = B + Co

    return tstack([R, G, B], dtype=DTYPE_INT_DEFAULT)
