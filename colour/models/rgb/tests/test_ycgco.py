"""Define the unit tests for the :mod:`colour.models.rgb.ycgco` module."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from colour.models.rgb import (
    YCGCO_R_METHODS,
    RGB_to_YCgCo_R,
    YCgCo_R_to_RGB,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Development"

__all__ = [
    "TestRGB_to_YCgCo_R",
    "TestYCgCo_R_to_RGB",
    "TestYCgCo_RReversibility",
]


class TestRGB_to_YCgCo_R:
    """
    Define :func:`colour.models.rgb.ycgco.RGB_to_YCgCo_R` definition unit tests
    methods.
    """

    def test_RGB_to_YCgCo_R(self) -> None:
        """Test :func:`colour.models.rgb.ycgco.RGB_to_YCgCo_R` definition."""

        np.testing.assert_array_equal(
            RGB_to_YCgCo_R(np.array([200, 100, 50])),
            np.array([112, 231, 406]),
        )

        np.testing.assert_array_equal(
            RGB_to_YCgCo_R(np.array([255, 0, 0])),
            np.array([63, 129, 511]),
        )

        np.testing.assert_array_equal(
            RGB_to_YCgCo_R(np.array([0, 255, 0])),
            np.array([127, 511, 256]),
        )

    def test_RGB_to_YCgCo_R_methods(self) -> None:
        """
        Test :func:`colour.models.rgb.ycgco.RGB_to_YCgCo_R` definition
        ``method`` argument.
        """

        # The *odd* variants only differ from the *even* variant by the number
        # of bits added to the chroma channels, i.e. the centring offset.
        np.testing.assert_array_equal(
            RGB_to_YCgCo_R(np.array([200, 100, 50]), method="YCgCo-R"),
            np.array([112, 231, 406]),
        )

        np.testing.assert_array_equal(
            RGB_to_YCgCo_R(np.array([200, 100, 50]), method="YCgCo-Ro"),
            np.array([112, 231, 406]),
        )

        np.testing.assert_array_equal(
            RGB_to_YCgCo_R(np.array([200, 100, 50]), method="YCgCo-Re"),
            np.array([112, 487, 662]),
        )

    def test_RGB_to_YCgCo_R_bit_depth(self) -> None:
        """
        Test :func:`colour.models.rgb.ycgco.RGB_to_YCgCo_R` definition
        ``bit_depth`` argument.
        """

        np.testing.assert_array_equal(
            RGB_to_YCgCo_R(np.array([800, 400, 200]), 10, "YCgCo-Ro"),
            np.array([450, 924, 1624]),
        )

        np.testing.assert_array_equal(
            RGB_to_YCgCo_R(np.array([800, 400, 200]), 10, "YCgCo-Re"),
            np.array([450, 1948, 2648]),
        )

    def test_n_dimensional_RGB_to_YCgCo_R(self) -> None:
        """
        Test :func:`colour.models.rgb.ycgco.RGB_to_YCgCo_R` definition
        n-dimensional arrays support.
        """

        RGB = np.array([200, 100, 50])
        YCgCo_R = RGB_to_YCgCo_R(RGB)

        RGB = np.tile(RGB, 4)
        RGB = np.reshape(RGB, (4, 3))
        YCgCo_R = np.tile(YCgCo_R, 4)
        YCgCo_R = np.reshape(YCgCo_R, (4, 3))
        np.testing.assert_array_equal(RGB_to_YCgCo_R(RGB), YCgCo_R)

        RGB = np.tile(RGB, 4)
        RGB = np.reshape(RGB, (4, 4, 3))
        YCgCo_R = np.tile(YCgCo_R, 4)
        YCgCo_R = np.reshape(YCgCo_R, (4, 4, 3))
        np.testing.assert_array_equal(RGB_to_YCgCo_R(RGB), YCgCo_R)

        RGB = np.tile(RGB, 4)
        RGB = np.reshape(RGB, (4, 4, 4, 3))
        YCgCo_R = np.tile(YCgCo_R, 4)
        YCgCo_R = np.reshape(YCgCo_R, (4, 4, 4, 3))
        np.testing.assert_array_equal(RGB_to_YCgCo_R(RGB), YCgCo_R)

    def test_raise_exception_RGB_to_YCgCo_R(self) -> None:
        """
        Test :func:`colour.models.rgb.ycgco.RGB_to_YCgCo_R` definition raised
        exception.
        """

        pytest.raises(
            ValueError, RGB_to_YCgCo_R, np.array([200, 100, 50]), method="Undefined"
        )


class TestYCgCo_R_to_RGB:
    """
    Define :func:`colour.models.rgb.ycgco.YCgCo_R_to_RGB` definition unit tests
    methods.
    """

    def test_YCgCo_R_to_RGB(self) -> None:
        """Test :func:`colour.models.rgb.ycgco.YCgCo_R_to_RGB` definition."""

        np.testing.assert_array_equal(
            YCgCo_R_to_RGB(np.array([112, 231, 406])),
            np.array([200, 100, 50]),
        )

        np.testing.assert_array_equal(
            YCgCo_R_to_RGB(np.array([63, 129, 511])),
            np.array([255, 0, 0]),
        )

        np.testing.assert_array_equal(
            YCgCo_R_to_RGB(np.array([127, 511, 256])),
            np.array([0, 255, 0]),
        )

    def test_YCgCo_R_to_RGB_methods(self) -> None:
        """
        Test :func:`colour.models.rgb.ycgco.YCgCo_R_to_RGB` definition
        ``method`` argument.
        """

        np.testing.assert_array_equal(
            YCgCo_R_to_RGB(np.array([112, 487, 662]), method="YCgCo-Re"),
            np.array([200, 100, 50]),
        )

        np.testing.assert_array_equal(
            YCgCo_R_to_RGB(np.array([450, 1948, 2648]), 10, "YCgCo-Re"),
            np.array([800, 400, 200]),
        )

    def test_n_dimensional_YCgCo_R_to_RGB(self) -> None:
        """
        Test :func:`colour.models.rgb.ycgco.YCgCo_R_to_RGB` definition
        n-dimensional arrays support.
        """

        YCgCo_R = np.array([112, 231, 406])
        RGB = YCgCo_R_to_RGB(YCgCo_R)

        RGB = np.tile(RGB, 4)
        RGB = np.reshape(RGB, (4, 3))
        YCgCo_R = np.tile(YCgCo_R, 4)
        YCgCo_R = np.reshape(YCgCo_R, (4, 3))
        np.testing.assert_array_equal(YCgCo_R_to_RGB(YCgCo_R), RGB)

        RGB = np.tile(RGB, 4)
        RGB = np.reshape(RGB, (4, 4, 3))
        YCgCo_R = np.tile(YCgCo_R, 4)
        YCgCo_R = np.reshape(YCgCo_R, (4, 4, 3))
        np.testing.assert_array_equal(YCgCo_R_to_RGB(YCgCo_R), RGB)

        RGB = np.tile(RGB, 4)
        RGB = np.reshape(RGB, (4, 4, 4, 3))
        YCgCo_R = np.tile(YCgCo_R, 4)
        YCgCo_R = np.reshape(YCgCo_R, (4, 4, 4, 3))
        np.testing.assert_array_equal(YCgCo_R_to_RGB(YCgCo_R), RGB)

    def test_raise_exception_YCgCo_R_to_RGB(self) -> None:
        """
        Test :func:`colour.models.rgb.ycgco.YCgCo_R_to_RGB` definition raised
        exception.
        """

        pytest.raises(
            ValueError, YCgCo_R_to_RGB, np.array([112, 231, 406]), method="Undefined"
        )


class TestYCgCo_RReversibility:
    """
    Define the *bit-exact* reversibility unit tests for the
    :mod:`colour.models.rgb.ycgco` module, i.e. the defining property of the
    *YCgCo-R* colour encoding acting as a self-consistent oracle.
    """

    def test_reversibility_exhaustive_low_bit_depth(self) -> None:
        """
        Test the *bit-exact* reversibility of the *YCgCo-R* colour encoding
        exhaustively over the whole gamut at a low bit-depth.
        """

        bit_depth = 4
        domain = np.arange(2**bit_depth)
        RGB = np.array(list(product(domain, repeat=3)))

        for method in YCGCO_R_METHODS:
            YCgCo_R = RGB_to_YCgCo_R(RGB, bit_depth, method)
            np.testing.assert_array_equal(
                YCgCo_R_to_RGB(YCgCo_R, bit_depth, method), RGB
            )

    def test_reversibility_high_bit_depths(self) -> None:
        """
        Test the *bit-exact* reversibility of the *YCgCo-R* colour encoding on
        a large random sample at higher bit-depths.
        """

        generator = np.random.default_rng(4)

        for bit_depth in (8, 10, 12, 16):
            RGB = generator.integers(0, 2**bit_depth, size=(50000, 3), dtype=np.int64)
            for method in YCGCO_R_METHODS:
                YCgCo_R = RGB_to_YCgCo_R(RGB, bit_depth, method)
                np.testing.assert_array_equal(
                    YCgCo_R_to_RGB(YCgCo_R, bit_depth, method), RGB
                )

    def test_chroma_range(self) -> None:
        """
        Test that the *Cg* and *Co* chroma channels remain unsigned and within
        the expanded container range.
        """

        generator = np.random.default_rng(8)

        for bit_depth in (8, 10, 16):
            RGB = generator.integers(0, 2**bit_depth, size=(50000, 3), dtype=np.int64)
            for method, extra_bits in YCGCO_R_METHODS.items():
                YCgCo_R = RGB_to_YCgCo_R(RGB, bit_depth, method)

                # *Y* remains at the source bit-depth.
                assert np.all(YCgCo_R[..., 0] >= 0)
                assert np.all(YCgCo_R[..., 0] <= 2**bit_depth - 1)

                # *Cg* and *Co* are stored at ``bit_depth`` plus ``extra_bits``.
                container_max = 2 ** (bit_depth + extra_bits) - 1
                assert np.all(YCgCo_R[..., 1:] >= 0)
                assert np.all(YCgCo_R[..., 1:] <= container_max)
