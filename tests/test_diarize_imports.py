"""The resemblyzer -> webrtcvad -> pkg_resources import chain must be silent."""

import importlib
import unittest
import warnings

import diarize

DEPRECATION = "pkg_resources is deprecated"


class PkgResourcesWarningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=DEPRECATION)
            cls.pkg_resources = importlib.import_module("pkg_resources")

    def _reload(self, quiet: bool) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if quiet:
                with diarize.quiet_pkg_resources():
                    importlib.reload(self.pkg_resources)
            else:
                importlib.reload(self.pkg_resources)
        return [str(item.message) for item in caught]

    def test_pkg_resources_does_warn_when_not_suppressed(self) -> None:
        self.assertTrue(any(DEPRECATION in message
                            for message in self._reload(quiet=False)))

    def test_quiet_import_suppresses_only_the_deprecation(self) -> None:
        self.assertFalse(any("pkg_resources" in message
                             for message in self._reload(quiet=True)))

    def test_other_warnings_still_surface_inside_the_context(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with diarize.quiet_pkg_resources():
                warnings.warn("unrelated warning")
        self.assertEqual([str(item.message) for item in caught],
                         ["unrelated warning"])


if __name__ == "__main__":
    unittest.main()
